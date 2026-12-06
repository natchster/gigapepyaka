use std::{
    io::{Read, Write},
    net::{TcpStream, ToSocketAddrs},
    time::Duration,
};

use anyhow::{Context, Result, anyhow, bail};

#[derive(Debug)]
pub(super) struct HttpEndpoint {
    pub(super) host: String,
    pub(super) port: u16,
    pub(super) path: String,
}

impl HttpEndpoint {
    pub(super) fn parse(url: &str) -> Result<Self> {
        let remainder = url
            .strip_prefix("http://")
            .ok_or_else(|| anyhow!("only plain http:// benchmark URLs are supported"))?;
        let (authority, path) = remainder
            .split_once('/')
            .map_or((remainder, "/"), |(authority, _path)| {
                (authority, &remainder[authority.len()..])
            });
        if authority.is_empty() || authority.contains('@') {
            bail!("HTTP URL must contain a host and no user information");
        }
        let (host, port) = match authority.rsplit_once(':') {
            Some((host, port)) if !host.contains(':') => {
                let port = port.parse::<u16>().context("invalid HTTP URL port")?;
                (host.to_owned(), port)
            }
            _ => (authority.to_owned(), 80),
        };
        if host.is_empty() || port == 0 {
            bail!("HTTP URL host and nonzero port are required");
        }
        Ok(Self {
            host,
            port,
            path: path.to_owned(),
        })
    }
}

pub(super) struct HttpResponse {
    pub(super) status: u16,
    pub(super) body: Vec<u8>,
}

pub(super) fn post_json(endpoint: &HttpEndpoint, body: &[u8]) -> Result<HttpResponse> {
    let address = (endpoint.host.as_str(), endpoint.port)
        .to_socket_addrs()
        .context("could not resolve HTTP benchmark host")?
        .next()
        .ok_or_else(|| anyhow!("HTTP benchmark host resolved to no addresses"))?;
    let mut stream = TcpStream::connect(address).context("could not connect to HTTP server")?;
    stream
        .set_read_timeout(Some(Duration::from_secs(3600)))
        .context("could not set HTTP read timeout")?;
    stream
        .set_write_timeout(Some(Duration::from_secs(30)))
        .context("could not set HTTP write timeout")?;
    write!(
        stream,
        "POST {} HTTP/1.1\r\nHost: {}:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        endpoint.path,
        endpoint.host,
        endpoint.port,
        body.len()
    )?;
    stream.write_all(body)?;
    stream.flush()?;
    let mut response = Vec::new();
    stream.read_to_end(&mut response)?;
    parse_http_response(&response)
}

pub(super) fn parse_http_response(response: &[u8]) -> Result<HttpResponse> {
    let header_end = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|position| position + 4)
        .ok_or_else(|| anyhow!("incomplete HTTP response headers"))?;
    let headers = std::str::from_utf8(&response[..header_end])?;
    let mut lines = headers.split("\r\n");
    let status_line = lines.next().ok_or_else(|| anyhow!("missing HTTP status"))?;
    let status = status_line
        .split_whitespace()
        .nth(1)
        .ok_or_else(|| anyhow!("missing HTTP status code"))?
        .parse::<u16>()
        .context("invalid HTTP status code")?;
    let mut content_length = None;
    let mut chunked = false;
    for line in lines {
        let Some((name, value)) = line.split_once(':') else {
            continue;
        };
        if name.eq_ignore_ascii_case("content-length") {
            content_length = Some(value.trim().parse::<usize>()?);
        } else if name.eq_ignore_ascii_case("transfer-encoding")
            && value.trim().eq_ignore_ascii_case("chunked")
        {
            chunked = true;
        }
    }
    let raw_body = &response[header_end..];
    let body = if chunked {
        decode_chunked_body(raw_body)?
    } else if let Some(length) = content_length {
        if raw_body.len() != length {
            bail!(
                "HTTP body length {} does not match Content-Length {length}",
                raw_body.len()
            );
        }
        raw_body.to_vec()
    } else {
        raw_body.to_vec()
    };
    Ok(HttpResponse { status, body })
}

fn decode_chunked_body(mut input: &[u8]) -> Result<Vec<u8>> {
    let mut output = Vec::new();
    loop {
        let line_end = input
            .windows(2)
            .position(|window| window == b"\r\n")
            .ok_or_else(|| anyhow!("incomplete HTTP chunk size"))?;
        let size_text = std::str::from_utf8(&input[..line_end])?;
        let size =
            usize::from_str_radix(size_text.split(';').next().unwrap_or_default().trim(), 16)
                .context("invalid HTTP chunk size")?;
        input = &input[line_end + 2..];
        if size == 0 {
            return Ok(output);
        }
        if input.len() < size + 2 || &input[size..size + 2] != b"\r\n" {
            bail!("incomplete HTTP chunk data");
        }
        output.extend_from_slice(&input[..size]);
        input = &input[size + 2..];
    }
}
