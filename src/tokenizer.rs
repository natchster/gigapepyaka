use std::{
    fmt::Write as _,
    fs, io,
    path::{Path, PathBuf},
};

use indexmap::IndexMap;
use minijinja::{Environment, Error as MiniJinjaError, ErrorKind, Value, context, value::Kwargs};
use serde::Deserialize;
use serde_json::Value as JsonValue;
use thiserror::Error;
use tokenizers::Tokenizer;

pub const DEFAULT_REASONING: bool = true;
const TEMPLATE_NAME: &str = "chat_template.jinja";

pub struct LocalTokenizer {
    tokenizer: Tokenizer,
    environment: Environment<'static>,
    bos_token: String,
}

impl LocalTokenizer {
    pub fn load(package: &crate::model::ModelPackage) -> Result<Self, TokenizerError> {
        Self::from_root(package.root())
    }

    pub fn from_root(root: &Path) -> Result<Self, TokenizerError> {
        let tokenizer_path = root.join("tokenizer.json");
        let tokenizer = Tokenizer::from_file(&tokenizer_path).map_err(|source| {
            TokenizerError::ParseTokenizer {
                path: tokenizer_path,
                message: source.to_string(),
            }
        })?;

        let config_path = root.join("tokenizer_config.json");
        let config: TokenizerConfig = read_json(&config_path)?;
        let template_path = root.join(TEMPLATE_NAME);
        let template =
            fs::read_to_string(&template_path).map_err(|source| TokenizerError::ReadFile {
                path: template_path,
                source,
            })?;

        let mut environment = Environment::new();
        environment
            .set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
        environment.add_filter("tojson", tojson);
        environment.add_function("dict", dict);
        environment.add_function("raise_exception", raise_exception);
        environment
            .add_template_owned(TEMPLATE_NAME.to_owned(), template)
            .map_err(TokenizerError::Template)?;

        Ok(Self {
            tokenizer,
            environment,
            bos_token: config.bos_token,
        })
    }

    pub fn render_user(&self, prompt: &str, reasoning: bool) -> Result<String, TokenizerError> {
        self.render_messages(
            &[serde_json::json!({"role": "user", "content": prompt})],
            &[],
            reasoning,
        )
    }

    pub fn render_messages(
        &self,
        messages: &[JsonValue],
        tools: &[JsonValue],
        reasoning: bool,
    ) -> Result<String, TokenizerError> {
        self.environment
            .get_template(TEMPLATE_NAME)?
            .render(context! {
                messages,
                tools,
                reasoning,
                bos_token => self.bos_token,
                add_generation_prompt => true,
                drop_history_thinking => false,
            })
            .map_err(TokenizerError::Template)
    }

    pub fn encode_user(&self, prompt: &str, reasoning: bool) -> Result<Vec<u32>, TokenizerError> {
        let rendered = self.render_user(prompt, reasoning)?;
        self.encode(&rendered)
    }

    pub fn encode_messages(
        &self,
        messages: &[JsonValue],
        tools: &[JsonValue],
        reasoning: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        let rendered = self.render_messages(messages, tools, reasoning)?;
        self.encode(&rendered)
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>, TokenizerError> {
        self.tokenizer
            .encode(text, false)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|source| TokenizerError::Encode(source.to_string()))
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        self.tokenizer
            .decode(ids, false)
            .map_err(|source| TokenizerError::Decode(source.to_string()))
    }
}

#[derive(Deserialize)]
struct TokenizerConfig {
    bos_token: String,
}

fn read_json<T: for<'de> Deserialize<'de>>(path: &Path) -> Result<T, TokenizerError> {
    let data = fs::read(path).map_err(|source| TokenizerError::ReadFile {
        path: path.to_owned(),
        source,
    })?;
    serde_json::from_slice(&data).map_err(|source| TokenizerError::ParseJson {
        path: path.to_owned(),
        source,
    })
}

fn dict(value: Option<Value>, kwargs: Kwargs) -> Result<Value, MiniJinjaError> {
    let mut result = IndexMap::new();
    if let Some(value) = value.filter(|value| !value.is_undefined()) {
        if value.kind() == minijinja::value::ValueKind::Map {
            for key in value.try_iter()? {
                result.insert(key.clone(), value.get_item(&key)?);
            }
        } else {
            for pair in value.try_iter()? {
                let mut pair = pair.try_iter()?;
                let key = pair.next().ok_or_else(|| {
                    MiniJinjaError::new(ErrorKind::InvalidOperation, "dict pair is missing a key")
                })?;
                let value = pair.next().ok_or_else(|| {
                    MiniJinjaError::new(ErrorKind::InvalidOperation, "dict pair is missing a value")
                })?;
                if pair.next().is_some() {
                    return Err(MiniJinjaError::new(
                        ErrorKind::InvalidOperation,
                        "dict pairs must contain exactly two items",
                    ));
                }
                result.insert(key, value);
            }
        }
    }
    let keys = kwargs.args().map(str::to_owned).collect::<Vec<_>>();
    for key in keys {
        result.insert(Value::from(&key), kwargs.get::<Value>(&key)?);
    }
    Ok(Value::from_object(result))
}

fn json_value(value: &Value) -> Result<JsonValue, MiniJinjaError> {
    serde_json::to_value(value)
        .map_err(|source| MiniJinjaError::new(ErrorKind::InvalidOperation, source.to_string()))
}

fn raise_exception(message: String) -> Result<Value, MiniJinjaError> {
    Err(MiniJinjaError::new(ErrorKind::InvalidOperation, message))
}

fn tojson(value: &Value, kwargs: Kwargs) -> Result<Value, MiniJinjaError> {
    let ensure_ascii = kwargs.get::<Option<bool>>("ensure_ascii")?.unwrap_or(true);
    kwargs.assert_all_used()?;
    let value = json_value(value)?;
    let mut json = serde_json::to_string(&value)
        .map_err(|source| MiniJinjaError::new(ErrorKind::InvalidOperation, source.to_string()))?;
    if ensure_ascii {
        let mut ascii = String::with_capacity(json.len());
        for character in json.drain(..) {
            if character.is_ascii() {
                ascii.push(character);
            } else {
                let mut utf16 = [0_u16; 2];
                for unit in character.encode_utf16(&mut utf16) {
                    write!(ascii, "\\u{unit:04x}").expect("writing to a string cannot fail");
                }
            }
        }
        json = ascii;
    }
    Ok(Value::from_safe_string(json))
}

#[derive(Debug, Error)]
pub enum TokenizerError {
    #[error("could not read {path}: {source}")]
    ReadFile {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("could not parse {path}: {source}")]
    ParseJson {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("could not load tokenizer from {path}: {message}")]
    ParseTokenizer { path: PathBuf, message: String },
    #[error("chat template rendering failed: {0}")]
    Template(#[source] MiniJinjaError),
    #[error("tokenization failed: {0}")]
    Encode(String),
    #[error("token decoding failed: {0}")]
    Decode(String),
}

impl From<MiniJinjaError> for TokenizerError {
    fn from(source: MiniJinjaError) -> Self {
        Self::Template(source)
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn fixture_root() -> PathBuf {
        std::env::var_os("GIGACHAT_MODEL_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("HOME")).join(".lmstudio/models/lesa80/GigaChat4-37B-A4B-MLX-Q8")
            })
    }

    fn fixture() -> LocalTokenizer {
        let root = fixture_root();
        LocalTokenizer::from_root(&root).unwrap_or_else(|error| {
            panic!(
                "local tokenizer fixture at {} is required: {error}",
                root.display()
            )
        })
    }

    #[test]
    fn dict_compatibility_accepts_pairs_and_keyword_updates() {
        let mut environment = Environment::new();
        environment.add_function("dict", dict);

        let rendered = environment
            .render_str(
                "{% set d = dict([(1, 'one')], two='two') %}{{ d[1] }} {{ d.two }}",
                context! {},
            )
            .unwrap();

        assert_eq!(rendered, "one two");
    }

    #[test]
    fn instant_fixture_matches_known_rendering_and_token_ids() {
        let tokenizer = fixture();
        let rendered = tokenizer
            .render_user("Назови столицу России.", false)
            .unwrap();

        assert_eq!(
            rendered,
            "<s>system<|role_sep|>\n<|message_sep|>\n\nuser<|role_sep|>\nНазови столицу России.<|message_sep|>\n\nassistant<|role_sep|>\n<think></think>\n\n"
        );
        assert_eq!(
            tokenizer.encode(&rendered).unwrap(),
            [
                1, 12319, 128000, 128001, 895, 128000, 37612, 342, 262, 80938, 3712, 16, 128001,
                558, 24039, 128000, 128014, 128015, 127825,
            ]
        );
    }

    #[test]
    fn reasoning_fixture_matches_known_rendering_and_token_ids() {
        let tokenizer = fixture();
        let rendered = tokenizer.render_user("Why?", DEFAULT_REASONING).unwrap();

        assert_eq!(
            rendered,
            "<s>system<|role_sep|>\n<|message_sep|>\n\nuser<|role_sep|>\nWhy?<|message_sep|>\n\nassistant<|role_sep|>\n<think>"
        );
        assert_eq!(
            tokenizer.encode(&rendered).unwrap(),
            [
                1, 12319, 128000, 128001, 895, 128000, 18808, 33, 128001, 558, 24039, 128000,
                128014
            ]
        );
    }

    #[test]
    fn unicode_text_tokenizes_and_decodes_without_network() {
        let tokenizer = fixture();
        let text = "Привет, 世界 👋🏽 — Я́ндекс";

        let ids = tokenizer.encode(text).unwrap();

        assert_eq!(tokenizer.decode(&ids).unwrap(), text);
        let rendered = tokenizer.render_user(text, false).unwrap();
        assert!(rendered.contains(text));
        assert_eq!(
            tokenizer.encode_user(text, false).unwrap(),
            tokenizer.encode(&rendered).unwrap()
        );
    }

    #[test]
    fn renders_multi_turn_history_with_assistant_reasoning() {
        let tokenizer = fixture();
        let messages = vec![
            json!({"role": "user", "content": "Hi"}),
            json!({
                "role": "assistant",
                "content": "Hello!",
                "reasoning_content": "A greeting."
            }),
            json!({"role": "user", "content": "How are you?"}),
        ];

        let rendered = tokenizer.render_messages(&messages, &[], true).unwrap();

        assert_eq!(
            rendered,
            "<s>system<|role_sep|>\n<|message_sep|>\n\nuser<|role_sep|>\nHi<|message_sep|>\n\nassistant<|role_sep|>\n<think>A greeting.</think>\n\nHello!<|message_sep|>\n\nuser<|role_sep|>\nHow are you?<|message_sep|>\n\nassistant<|role_sep|>\n<think>"
        );
        assert_eq!(
            tokenizer.encode_messages(&messages, &[], true).unwrap(),
            tokenizer.encode(&rendered).unwrap()
        );
    }

    #[test]
    fn multi_turn_unicode_text_round_trips_and_preserves_history_order() {
        let tokenizer = fixture();
        let turns = [
            "Первый вопрос: что такое 🦀?",
            "Ответ с Unicode: 螃蟹 и рак.",
            "Последний вопрос: Я́ндекс — 世界?",
        ];
        for text in turns {
            let ids = tokenizer.encode(text).unwrap();
            assert_eq!(tokenizer.decode(&ids).unwrap(), text);
        }
        let messages = vec![
            json!({"role": "user", "content": turns[0]}),
            json!({"role": "assistant", "content": turns[1]}),
            json!({"role": "user", "content": turns[2]}),
        ];

        let rendered = tokenizer.render_messages(&messages, &[], false).unwrap();

        let first = rendered.find(turns[0]).unwrap();
        let second = rendered.find(turns[1]).unwrap();
        let third = rendered.find(turns[2]).unwrap();
        assert!(first < second && second < third);
        assert_eq!(
            tokenizer.encode_messages(&messages, &[], false).unwrap(),
            tokenizer.encode(&rendered).unwrap()
        );
    }

    #[test]
    fn renders_tool_definitions_calls_and_results() {
        let tokenizer = fixture();
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather.",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        })];
        let messages = vec![
            json!({"role": "user", "content": "Weather in Moscow?"}),
            json!({
                "role": "assistant",
                "content": "I'll check.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": {"city": "Москва"}
                    }
                }]
            }),
            json!({
                "role": "tool",
                "tool_call_id": "call_1",
                "content": "{\"temperature\":20}"
            }),
        ];

        let rendered = tokenizer.render_messages(&messages, &tools, false).unwrap();

        assert!(rendered.contains(
            "function descriptions<|role_sep|>\nnamespace functions {\n// Get weather.\ntype get_weather = (_: {\n  city: string,\n}) => any;"
        ));
        assert!(rendered.contains(
            "<｜GCML｜invoke name=\"get_weather\">\n<｜GCML｜parameter name=\"city\" string=\"true\">Москва</｜GCML｜parameter>\n</｜GCML｜invoke>"
        ));
        assert!(rendered.contains(
            "<function_response name=\"get_weather\">{\"temperature\":20}</function_response>"
        ));
        assert!(rendered.ends_with("assistant<|role_sep|>\n<think></think>\n\n"));
        assert_eq!(
            tokenizer.encode_messages(&messages, &tools, false).unwrap(),
            tokenizer.encode(&rendered).unwrap()
        );
    }
}
