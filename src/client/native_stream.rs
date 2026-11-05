//! Bounded native Chat Completions SSE, without hidden retries.
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use serde_json::{Value, json};

use super::{ChatAttemptError, LlmError, WireClient};
use crate::wire::{common::Provider, openai::ChatResponse};

impl WireClient {
    /// Retains native request fields, HTTP Retry-After, and the final envelope.
    /// `on_text` receives content only (never reasoning), before completion.
    /// A valid terminal choice and [DONE] are required; EOF is not success.
    /// Servers returning ordinary JSON are accepted without preview callbacks.
    pub async fn chat_openai_stream_attempt(
        &self,
        request: &Value,
        mut on_text: impl FnMut(&str),
    ) -> Result<ChatResponse, ChatAttemptError> {
        if self.config.provider != Provider::OpenAiCompatible
            || request
                .get("model")
                .and_then(Value::as_str)
                .is_none_or(str::is_empty)
            || request
                .get("messages")
                .and_then(Value::as_array)
                .is_none_or(Vec::is_empty)
        {
            return Err(
                LlmError::Config("native stream requires model and messages".into()).into(),
            );
        }
        let mut body = request.clone();
        body["stream"] = json!(true);
        let mut response = self
            .request(&self.endpoint("chat/completions"))?
            .json(&body)
            .send()
            .await
            .map_err(LlmError::from)?;
        let status = response.status();
        let retry_after = response
            .headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok())
            .and_then(|value| {
                value
                    .trim()
                    .parse::<u64>()
                    .ok()
                    .map(std::time::Duration::from_secs)
                    .or_else(|| {
                        httpdate::parse_http_date(value).ok().map(|date| {
                            date.duration_since(std::time::SystemTime::now())
                                .unwrap_or_default()
                        })
                    })
            });
        let json_response = response
            .headers()
            .get("content-type")
            .and_then(|v| v.to_str().ok())
            .is_some_and(|v| v.starts_with("application/json"));
        let limit = self.config.max_response_bytes;
        if !status.is_success() || json_response {
            let mut bytes = Vec::new();
            while let Some(chunk) = response.chunk().await.map_err(LlmError::from)? {
                if bytes.len().saturating_add(chunk.len()) > limit {
                    return Err(ChatAttemptError {
                        error: LlmError::ResponseTooLarge {
                            limit,
                            actual: bytes.len().saturating_add(chunk.len()),
                        },
                        retry_after,
                    });
                }
                bytes.extend_from_slice(&chunk);
            }
            if !status.is_success() {
                return Err(ChatAttemptError {
                    error: LlmError::ApiError {
                        status: status.as_u16(),
                        body: String::from_utf8_lossy(&bytes).into_owned(),
                    },
                    retry_after,
                });
            }
            return serde_json::from_slice(&bytes)
                .map_err(|e| LlmError::ParseResponse(e.to_string()).into());
        }
        // Limit bytes BEFORE the SSE parser: an unterminated event cannot grow
        // its internal buffer indefinitely. Include reasoning and keepalives.
        let bounded = response
            .bytes_stream()
            .scan((0usize, false), move |state, chunk| {
                let next = if state.1 {
                    None
                } else {
                    Some(match chunk {
                        Ok(chunk) => {
                            state.0 = state.0.saturating_add(chunk.len());
                            if state.0 > limit {
                                state.1 = true;
                                Err(LlmError::ResponseTooLarge {
                                    limit,
                                    actual: state.0,
                                })
                            } else {
                                Ok(chunk)
                            }
                        }
                        Err(e) => {
                            state.1 = true;
                            Err(LlmError::from(e))
                        }
                    })
                };
                std::future::ready(next)
            });
        let mut events = Box::pin(bounded.eventsource());
        let mut text = String::new();
        let mut finish: Option<String> = None;
        let mut usage = Value::Null;
        while let Some(event) = events.next().await {
            let event = event.map_err(|e| LlmError::Stream(e.to_string()))?;
            if event.data.trim() == "[DONE]" {
                if finish.is_none() {
                    return Err(LlmError::Stream("missing finish_reason".into()).into());
                }
                return serde_json::from_value(json!({"choices":[{"index":0,
                    "message":{"role":"assistant","content":text},"finish_reason":finish}],"usage":usage}))
                    .map_err(|e| LlmError::ParseResponse(e.to_string()).into());
            }
            let value: Value =
                serde_json::from_str(&event.data).map_err(|e| LlmError::Stream(e.to_string()))?;
            if value.get("error").is_some() || event.event == "error" {
                return Err(LlmError::Stream("provider stream error".into()).into());
            }
            if let Some(v) = value.get("usage").filter(|v| !v.is_null()) {
                usage = v.clone();
            }
            for choice in value
                .get("choices")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                if choice.get("index").and_then(Value::as_u64).unwrap_or(0) != 0 {
                    continue;
                }
                if choice
                    .pointer("/delta/refusal")
                    .and_then(Value::as_str)
                    .is_some_and(|v| !v.is_empty())
                    || choice.pointer("/delta/tool_calls").is_some()
                {
                    return Err(LlmError::Stream("unexpected refusal or tool call".into()).into());
                }
                if let Some(delta) = choice
                    .pointer("/delta/content")
                    .and_then(Value::as_str)
                    .filter(|v| !v.is_empty())
                {
                    if finish.is_some() {
                        return Err(LlmError::Stream("content after finish".into()).into());
                    }
                    text.push_str(delta);
                    on_text(delta);
                }
                if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                    if finish.is_some() {
                        return Err(LlmError::Stream("duplicate finish".into()).into());
                    }
                    finish = Some(reason.into());
                }
            }
        }
        Err(LlmError::Stream("stream ended before [DONE]".into()).into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ClientConfig;
    use std::{sync::Arc, time::Duration};
    use tokio::{
        io::{AsyncReadExt, AsyncWriteExt},
        net::TcpListener,
        sync::Notify,
    };

    async fn server(
        status: u16,
        body: String,
        split: usize,
        release: Option<Arc<Notify>>,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut data = vec![];
            let mut buf = [0; 4096];
            loop {
                let n = socket.read(&mut buf).await.unwrap();
                if n == 0 {
                    return;
                }
                data.extend_from_slice(&buf[..n]);
                if let Some(offset) = data.windows(4).position(|w| w == b"\r\n\r\n") {
                    let headers = String::from_utf8_lossy(&data[..offset]);
                    let len = headers
                        .lines()
                        .find_map(|line| {
                            line.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .and_then(|v| v.trim().parse::<usize>().ok())
                        })
                        .unwrap();
                    if data.len() >= offset + 4 + len {
                        let request: Value =
                            serde_json::from_slice(&data[offset + 4..offset + 4 + len]).unwrap();
                        assert_eq!(request["stream"], true);
                        assert_eq!(request["reasoning_effort"], "low");
                        assert_eq!(request["response_format"]["type"], "json_schema");
                        break;
                    }
                }
            }
            let header = format!(
                "HTTP/1.1 {status} Test\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nRetry-After: 37\r\nConnection: close\r\n\r\n",
                body.len()
            );
            socket.write_all(header.as_bytes()).await.unwrap();
            let bytes = body.as_bytes();
            // Exercise UTF-8 and SSE delimiters split across network writes.
            for byte in &bytes[..split] {
                if socket.write_all(&[*byte]).await.is_err() {
                    return;
                }
            }
            if let Some(release) = release {
                release.notified().await;
            }
            let _ = socket.write_all(&bytes[split..]).await;
        });
        url
    }
    fn request() -> Value {
        json!({"model":"fixture","messages":[{"role":"user","content":"synthetic"}],"reasoning_effort":"low","response_format":{"type":"json_schema"}})
    }
    fn client(url: &str, limit: usize) -> WireClient {
        WireClient::new(
            ClientConfig::openai_compatible(url, "local-test", "fixture")
                .timeout(Duration::from_secs(2))
                .max_response_bytes(limit),
        )
        .unwrap()
    }
    #[tokio::test]
    async fn content_is_delivered_before_terminal_event_and_reasoning_is_excluded() {
        let prefix = format!(
            "data: {}\r\n\r\ndata: {}\r\n\r\n",
            json!({"choices":[{"index":0,"delta":{"reasoning_content":"hidden"}}]}),
            json!({"choices":[{"index":0,"delta":{"content":"Тезис 🦀"}}]})
        );
        let body = format!(
            "{prefix}data: {}\n\ndata: [DONE]\n\n",
            json!({"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]})
        );
        let release = Arc::new(Notify::new());
        let url = server(200, body, prefix.len(), Some(release.clone())).await;
        let mut deltas = vec![];
        let response = client(&url, 4096)
            .chat_openai_stream_attempt(&request(), |text| {
                deltas.push(text.to_owned());
                release.notify_one();
            })
            .await
            .unwrap();
        assert_eq!(deltas, ["Тезис 🦀"]);
        assert_eq!(response.text(), Some("Тезис 🦀"));
        assert_eq!(response.choices[0].finish_reason.as_deref(), Some("stop"));
    }
    #[tokio::test]
    async fn rejects_eof_provider_error_refusal_and_oversize_unterminated_events() {
        for body in [
            "data: [DONE]\n\n".to_owned(),
            format!(
                "data: {}\n\n",
                json!({"choices":[{"delta":{"content":"partial"},"finish_reason":"stop"}]})
            ),
            "data: {\"error\":{\"message\":\"failed\"}}\n\n".to_owned(),
            "data: {\"choices\":[{\"delta\":{\"refusal\":\"no\"}}]}\n\n".to_owned(),
            format!("data: {}", "x".repeat(8192)),
        ] {
            let url = server(200, body, 0, None).await;
            assert!(
                client(&url, 1024)
                    .chat_openai_stream_attempt(&request(), |_| {})
                    .await
                    .is_err()
            );
        }
    }
    #[tokio::test]
    async fn preserves_http_rate_limit_metadata() {
        let url = server(429, "{}".into(), 0, None).await;
        let error = client(&url, 1024)
            .chat_openai_stream_attempt(&request(), |_| panic!("no preview on error"))
            .await
            .unwrap_err();
        assert_eq!(error.retry_after, Some(Duration::from_secs(37)));
        assert!(matches!(
            error.error,
            LlmError::ApiError { status: 429, .. }
        ));
    }
}
