use serde_json::{Map, Value};

const TOOL_CALLS_OPEN: &str = "<｜GCML｜tool_calls>";
const TOOL_CALLS_CLOSE: &str = "</｜GCML｜tool_calls>";
const INVOKE_OPEN: &str = "<｜GCML｜invoke";
const INVOKE_CLOSE: &str = "</｜GCML｜invoke>";
const PARAMETER_OPEN: &str = "<｜GCML｜parameter";
const PARAMETER_CLOSE: &str = "</｜GCML｜parameter>";

#[derive(Debug, Clone, PartialEq)]
pub(super) enum ParsedDelta {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, PartialEq)]
pub(super) struct ParsedToolCall {
    pub(super) name: String,
    pub(super) arguments: String,
}

pub(super) struct OutputParser {
    in_think: bool,
    pending: String,
    tool_buffer: Option<String>,
}

impl OutputParser {
    pub(super) fn new(reasoning: bool) -> Self {
        Self {
            in_think: reasoning,
            pending: String::new(),
            tool_buffer: None,
        }
    }

    pub(super) fn push(&mut self, text: &str) -> Vec<ParsedDelta> {
        self.pending.push_str(text);
        let mut output = Vec::new();
        loop {
            if let Some(buffer) = &mut self.tool_buffer {
                buffer.push_str(&self.pending);
                self.pending.clear();
                if let Some(end) = buffer.find(TOOL_CALLS_CLOSE) {
                    let end = end + TOOL_CALLS_CLOSE.len();
                    let remainder = buffer[end..].to_owned();
                    let raw = buffer[..end].to_owned();
                    match parse_gcml_block(&raw) {
                        Ok(calls) if !calls.is_empty() => {
                            output.extend(calls.into_iter().map(ParsedDelta::ToolCall));
                        }
                        _ => push_nonempty(&mut output, ParsedDelta::Content(raw)),
                    }
                    self.tool_buffer = None;
                    self.pending = remainder;
                    continue;
                }
                return output;
            }
            if self.in_think {
                if let Some(end) = self.pending.find("</think>") {
                    let reasoning = self.pending[..end].to_owned();
                    self.pending.drain(..end + "</think>".len());
                    self.in_think = false;
                    push_nonempty(&mut output, ParsedDelta::Reasoning(reasoning));
                    continue;
                }
                let safe = safe_text_len(&self.pending, &["</think>"]);
                let reasoning = self.pending.drain(..safe).collect::<String>();
                push_nonempty(&mut output, ParsedDelta::Reasoning(reasoning));
                return output;
            }

            let think = self.pending.find("<think>");
            let tools = self.pending.find(TOOL_CALLS_OPEN);
            let marker = match (think, tools) {
                (Some(think), Some(tools)) if think < tools => Some((think, "<think>")),
                (Some(_), Some(tools)) => Some((tools, TOOL_CALLS_OPEN)),
                (Some(think), None) => Some((think, "<think>")),
                (None, Some(tools)) => Some((tools, TOOL_CALLS_OPEN)),
                (None, None) => None,
            };
            if let Some((start, marker)) = marker {
                let content = self.pending.drain(..start).collect::<String>();
                self.pending.drain(..marker.len());
                push_nonempty(&mut output, ParsedDelta::Content(content));
                if marker == "<think>" {
                    self.in_think = true;
                } else {
                    self.tool_buffer = Some(TOOL_CALLS_OPEN.to_owned());
                }
                continue;
            }
            let safe = safe_text_len(&self.pending, &["<think>", TOOL_CALLS_OPEN]);
            let content = self.pending.drain(..safe).collect::<String>();
            push_nonempty(&mut output, ParsedDelta::Content(content));
            return output;
        }
    }

    pub(super) fn finish(&mut self) -> Vec<ParsedDelta> {
        let mut output = Vec::new();
        if let Some(mut buffer) = self.tool_buffer.take() {
            buffer.push_str(&self.pending);
            push_nonempty(&mut output, ParsedDelta::Content(buffer));
        } else if self.in_think {
            push_nonempty(
                &mut output,
                ParsedDelta::Reasoning(std::mem::take(&mut self.pending)),
            );
        } else {
            push_nonempty(
                &mut output,
                ParsedDelta::Content(std::mem::take(&mut self.pending)),
            );
        }
        output
    }
}

fn push_nonempty(output: &mut Vec<ParsedDelta>, delta: ParsedDelta) {
    let empty = match &delta {
        ParsedDelta::Reasoning(text) | ParsedDelta::Content(text) => text.is_empty(),
        ParsedDelta::ToolCall(_) => false,
    };
    if !empty {
        output.push(delta);
    }
}

fn safe_text_len(text: &str, markers: &[&str]) -> usize {
    let mut safe = text.len();
    for marker in markers {
        for length in 1..marker.len() {
            if length <= text.len()
                && text.is_char_boundary(text.len() - length)
                && marker.is_char_boundary(length)
                && text.ends_with(&marker[..length])
            {
                safe = safe.min(text.len() - length);
            }
        }
    }
    safe
}

fn parse_gcml_block(block: &str) -> std::result::Result<Vec<ParsedToolCall>, String> {
    let inner = block
        .strip_prefix(TOOL_CALLS_OPEN)
        .and_then(|block| block.strip_suffix(TOOL_CALLS_CLOSE))
        .ok_or_else(|| "missing GCML tool_calls wrapper".to_owned())?;
    let mut cursor = 0;
    let mut calls = Vec::new();
    while cursor < inner.len() {
        skip_whitespace(inner, &mut cursor);
        if cursor == inner.len() {
            break;
        }
        if !inner[cursor..].starts_with(INVOKE_OPEN) {
            return Err("unexpected text between GCML invocations".to_owned());
        }
        let header_end = inner[cursor..]
            .find('>')
            .map(|index| cursor + index)
            .ok_or_else(|| "unterminated GCML invoke header".to_owned())?;
        let header = &inner[cursor + INVOKE_OPEN.len()..header_end];
        let name = gcml_attribute(header, "name")?;
        let close = inner[header_end + 1..]
            .find(INVOKE_CLOSE)
            .map(|index| header_end + 1 + index)
            .ok_or_else(|| "unterminated GCML invocation".to_owned())?;
        let arguments = parse_gcml_arguments(&inner[header_end + 1..close])?;
        calls.push(ParsedToolCall {
            name,
            arguments: serde_json::to_string(&arguments).map_err(|error| error.to_string())?,
        });
        cursor = close + INVOKE_CLOSE.len();
    }
    Ok(calls)
}

pub(super) fn parse_gcml_arguments(input: &str) -> std::result::Result<Map<String, Value>, String> {
    let mut arguments = Map::new();
    let mut cursor = 0;
    while cursor < input.len() {
        skip_whitespace(input, &mut cursor);
        if cursor == input.len() {
            break;
        }
        if !input[cursor..].starts_with(PARAMETER_OPEN) {
            return Err("unexpected text in GCML invocation".to_owned());
        }
        let header_end = input[cursor..]
            .find('>')
            .map(|index| cursor + index)
            .ok_or_else(|| "unterminated GCML parameter header".to_owned())?;
        let header = &input[cursor + PARAMETER_OPEN.len()..header_end];
        let name = gcml_attribute(header, "name")?;
        let string = match gcml_attribute(header, "string")?.as_str() {
            "true" => true,
            "false" => false,
            _ => return Err("GCML parameter string must be true or false".to_owned()),
        };
        let close = input[header_end + 1..]
            .find(PARAMETER_CLOSE)
            .map(|index| header_end + 1 + index)
            .ok_or_else(|| "unterminated GCML parameter".to_owned())?;
        let raw = &input[header_end + 1..close];
        let value = if string {
            Value::String(raw.to_owned())
        } else {
            serde_json::from_str(raw)
                .map_err(|error| format!("invalid non-string GCML parameter: {error}"))?
        };
        arguments.insert(name, value);
        cursor = close + PARAMETER_CLOSE.len();
    }
    Ok(arguments)
}

fn gcml_attribute(header: &str, name: &str) -> std::result::Result<String, String> {
    let needle = format!("{name}=\"");
    let start = header
        .find(&needle)
        .map(|index| index + needle.len())
        .ok_or_else(|| format!("GCML attribute {name} is missing"))?;
    let end = header[start..]
        .find('"')
        .map(|index| start + index)
        .ok_or_else(|| format!("GCML attribute {name} is unterminated"))?;
    let value = &header[start..end];
    if value.is_empty() {
        return Err(format!("GCML attribute {name} must not be empty"));
    }
    Ok(value.to_owned())
}

fn skip_whitespace(text: &str, cursor: &mut usize) {
    while let Some(character) = text[*cursor..].chars().next() {
        if !character.is_whitespace() {
            break;
        }
        *cursor += character.len_utf8();
    }
}
