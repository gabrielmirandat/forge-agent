//! Cliente mínimo do llama-server (endpoint OpenAI-compatível + extensões do llama.cpp).
//!
//! Pontos de performance:
//!  - `cache_prompt` + `id_slot`: cada agente fica preso a um slot, então a cada
//!    turno o servidor só processa os tokens NOVOS (o prefixo já está no KV cache).
//!  - O histórico é só-append e o `reasoning_content` volta no histórico, para o
//!    template renderizar exatamente o mesmo prefixo (cache hit de ~100%).

use anyhow::{bail, Context, Result};
use futures_util::StreamExt;
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::sync::OnceLock;
use std::time::Instant;

use crate::config::Sampling;

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Msg {
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Msg {
    pub fn system(s: impl Into<String>) -> Self {
        Msg { role: "system".into(), content: Some(s.into()), ..Default::default() }
    }
    pub fn user(s: impl Into<String>) -> Self {
        Msg { role: "user".into(), content: Some(s.into()), ..Default::default() }
    }
    pub fn tool(id: &str, s: impl Into<String>) -> Self {
        Msg {
            role: "tool".into(),
            content: Some(s.into()),
            tool_call_id: Some(id.into()),
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type", default = "fn_type")]
    pub kind: String,
    pub function: FnCall,
}
fn fn_type() -> String {
    "function".into()
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct FnCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct Timings {
    pub prompt_n: u64,
    pub prompt_ms: f64,
    pub cache_n: u64,
    pub predicted_n: u64,
    pub predicted_ms: f64,
}

impl Timings {
    pub fn gen_tps(&self) -> f64 {
        if self.predicted_ms > 0.0 { self.predicted_n as f64 * 1000.0 / self.predicted_ms } else { 0.0 }
    }
    pub fn prompt_tps(&self) -> f64 {
        if self.prompt_ms > 0.0 { self.prompt_n as f64 * 1000.0 / self.prompt_ms } else { 0.0 }
    }
    /// Tokens ocupados no contexto do slot após esta resposta.
    pub fn ctx_used(&self) -> u64 {
        self.cache_n + self.prompt_n + self.predicted_n
    }
    pub fn add(&mut self, o: &Timings) {
        self.prompt_n += o.prompt_n;
        self.prompt_ms += o.prompt_ms;
        self.cache_n += o.cache_n;
        self.predicted_n += o.predicted_n;
        self.predicted_ms += o.predicted_ms;
    }
}

pub enum Delta<'a> {
    Reasoning(&'a str),
    Content(&'a str),
}

pub struct Reply {
    pub msg: Msg,
    pub timings: Timings,
}

#[derive(Clone)]
pub struct Llm {
    http: reqwest::Client,
    pub url: String,
}

pub struct ChatOpts<'a> {
    pub tools: &'a [Value],
    pub sampling: Sampling,
    pub thinking: bool,
    pub slot: Option<u32>,
    pub max_tokens: Option<u32>,
}

impl Llm {
    pub fn new(url: &str) -> Self {
        let http = reqwest::Client::builder()
            .tcp_nodelay(true)
            .pool_max_idle_per_host(16)
            .build()
            .expect("http client");
        Llm { http, url: url.trim_end_matches('/').to_string() }
    }

    pub async fn health(&self) -> bool {
        matches!(self.http.get(format!("{}/health", self.url)).send().await, Ok(r) if r.status().is_success())
    }

    pub async fn get_json(&self, path: &str) -> Result<Value> {
        Ok(self.http.get(format!("{}{}", self.url, path)).send().await?.error_for_status()?.json().await?)
    }

    pub async fn chat(
        &self,
        messages: &[Msg],
        opts: &ChatOpts<'_>,
        on_delta: &mut (dyn FnMut(Delta) + Send),
    ) -> Result<Reply> {
        let s = opts.sampling;
        let mut body = json!({
            "messages": messages,
            "stream": true,
            "cache_prompt": true,
            "temperature": s.temperature,
            "top_p": s.top_p,
            "top_k": s.top_k,
            "min_p": s.min_p,
            "presence_penalty": s.presence_penalty,
            "chat_template_kwargs": { "enable_thinking": opts.thinking },
        });
        if !opts.tools.is_empty() {
            body["tools"] = Value::Array(opts.tools.to_vec());
            body["parallel_tool_calls"] = json!(true);
        }
        if let Some(slot) = opts.slot {
            body["id_slot"] = json!(slot);
        }
        if let Some(m) = opts.max_tokens {
            body["max_tokens"] = json!(m);
        }

        let t0 = Instant::now();
        let resp = self
            .http
            .post(format!("{}/v1/chat/completions", self.url))
            .json(&body)
            .send()
            .await
            .with_context(|| format!("engine fora do ar em {} (rode: forge engine up)", self.url))?;
        if !resp.status().is_success() {
            let st = resp.status();
            let txt = resp.text().await.unwrap_or_default();
            bail!("engine respondeu {st}: {}", truncate(&txt, 600));
        }

        let mut content = String::new();
        let mut reasoning = String::new();
        let mut calls: Vec<ToolCall> = Vec::new();
        let mut timings = Timings::default();
        let mut buf: Vec<u8> = Vec::with_capacity(8192);
        let mut stream = resp.bytes_stream();

        'outer: while let Some(chunk) = stream.next().await {
            buf.extend_from_slice(&chunk?);
            while let Some(nl) = buf.iter().position(|&b| b == b'\n') {
                let line: Vec<u8> = buf.drain(..=nl).collect();
                let line = std::str::from_utf8(&line).unwrap_or("").trim();
                let Some(data) = line.strip_prefix("data:") else { continue };
                let data = data.trim();
                if data == "[DONE]" {
                    break 'outer;
                }
                let v: Value = match serde_json::from_str(data) {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                if let Some(err) = v.get("error") {
                    bail!("engine: {}", err);
                }
                if let Some(t) = v.get("timings") {
                    timings = Timings {
                        prompt_n: t["prompt_n"].as_u64().unwrap_or(0),
                        prompt_ms: t["prompt_ms"].as_f64().unwrap_or(0.0),
                        cache_n: t["cache_n"].as_u64().unwrap_or(0),
                        predicted_n: t["predicted_n"].as_u64().unwrap_or(0),
                        predicted_ms: t["predicted_ms"].as_f64().unwrap_or(0.0),
                    };
                }
                let Some(delta) = v.pointer("/choices/0/delta") else { continue };
                if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                    reasoning.push_str(r);
                    on_delta(Delta::Reasoning(r));
                }
                if let Some(c) = delta.get("content").and_then(Value::as_str) {
                    content.push_str(c);
                    on_delta(Delta::Content(c));
                }
                if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
                    for tc in tcs {
                        let idx = tc["index"].as_u64().unwrap_or(calls.len() as u64) as usize;
                        while calls.len() <= idx {
                            calls.push(ToolCall { id: String::new(), kind: fn_type(), function: FnCall::default() });
                        }
                        let c = &mut calls[idx];
                        if let Some(id) = tc["id"].as_str() {
                            c.id.push_str(id);
                        }
                        if let Some(n) = tc.pointer("/function/name").and_then(Value::as_str) {
                            c.function.name.push_str(n);
                        }
                        if let Some(a) = tc.pointer("/function/arguments").and_then(Value::as_str) {
                            c.function.arguments.push_str(a);
                        }
                    }
                }
            }
        }

        // Fallback: alguns templates deixam a tool call no texto.
        if calls.is_empty() && content.contains("<tool_call>") {
            let (rest, parsed) = parse_text_tool_calls(&content);
            if !parsed.is_empty() {
                calls = parsed;
                content = rest;
            }
        }
        for (i, c) in calls.iter_mut().enumerate() {
            if c.id.is_empty() {
                c.id = format!("call_{i}_{}", t0.elapsed().as_nanos() % 1_000_000);
            }
            if c.function.arguments.trim().is_empty() {
                c.function.arguments = "{}".into();
            }
        }

        let msg = Msg {
            role: "assistant".into(),
            content: Some(content),
            reasoning_content: if reasoning.is_empty() { None } else { Some(reasoning) },
            tool_calls: calls,
            tool_call_id: None,
        };
        Ok(Reply { msg, timings })
    }
}

pub fn truncate(s: &str, max: usize) -> String {
    if s.len() <= max {
        return s.to_string();
    }
    let mut end = max;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", &s[..end])
}

/// Entende os dois formatos de tool call em texto que os Qwen usam:
///   <tool_call>{"name": "...", "arguments": {...}}</tool_call>
///   <tool_call><function=nome><parameter=k>v</parameter></function></tool_call>
pub fn parse_text_tool_calls(text: &str) -> (String, Vec<ToolCall>) {
    static BLOCK: OnceLock<Regex> = OnceLock::new();
    static FUNC: OnceLock<Regex> = OnceLock::new();
    static PARAM: OnceLock<Regex> = OnceLock::new();
    let block = BLOCK.get_or_init(|| Regex::new(r"(?s)<tool_call>(.*?)(?:</tool_call>|$)").unwrap());
    let func = FUNC.get_or_init(|| Regex::new(r"(?s)<function=([^>\s]+)>(.*?)(?:</function>|$)").unwrap());
    let param =
        PARAM.get_or_init(|| Regex::new(r"(?s)<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>").unwrap());

    let mut calls = Vec::new();
    for (i, cap) in block.captures_iter(text).enumerate() {
        let inner = cap[1].trim();
        let id = format!("txt_{i}");
        if let Ok(v) = serde_json::from_str::<Value>(inner) {
            if let Some(name) = v["name"].as_str() {
                let args = match &v["arguments"] {
                    Value::String(s) => s.clone(),
                    Value::Null => "{}".into(),
                    a => a.to_string(),
                };
                calls.push(ToolCall { id, kind: fn_type(), function: FnCall { name: name.into(), arguments: args } });
            }
        } else if let Some(f) = func.captures(inner) {
            let mut obj = serde_json::Map::new();
            for p in param.captures_iter(&f[2]) {
                let raw = p[2].to_string();
                // Números/booleanos/objetos viram JSON; o resto fica string.
                let val = match serde_json::from_str::<Value>(&raw) {
                    Ok(v @ (Value::Number(_) | Value::Bool(_) | Value::Array(_) | Value::Object(_))) => v,
                    _ => Value::String(raw),
                };
                obj.insert(p[1].to_string(), val);
            }
            calls.push(ToolCall {
                id,
                kind: fn_type(),
                function: FnCall { name: f[1].to_string(), arguments: Value::Object(obj).to_string() },
            });
        }
    }
    let rest = block.replace_all(text, "").trim().to_string();
    (rest, calls)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_json_tool_call() {
        let (rest, c) = parse_text_tool_calls(
            "ok\n<tool_call>\n{\"name\": \"read\", \"arguments\": {\"path\": \"a.rs\"}}\n</tool_call>",
        );
        assert_eq!(rest, "ok");
        assert_eq!(c[0].function.name, "read");
        assert_eq!(c[0].function.arguments, r#"{"path":"a.rs"}"#);
    }

    #[test]
    fn parses_xml_tool_call() {
        let (_, c) = parse_text_tool_calls(
            "<tool_call>\n<function=bash>\n<parameter=command>\nls -la\n</parameter>\n<parameter=timeout>\n30\n</parameter>\n</function>\n</tool_call>",
        );
        assert_eq!(c[0].function.name, "bash");
        let v: Value = serde_json::from_str(&c[0].function.arguments).unwrap();
        assert_eq!(v["command"], "ls -la");
        assert_eq!(v["timeout"], 30);
    }
}
