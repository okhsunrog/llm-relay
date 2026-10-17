//! Adapters that let applications keep Rig's agent/tool orchestration while
//! using `llm-relay` as the provider configuration boundary.

use rig::providers::{anthropic, openai};

use super::{AuthScheme, ClientConfig, error::LlmError, normalized_api_base};

#[derive(Clone)]
pub enum RigClient {
    OpenAi(Box<openai::OpenAI>),
    Anthropic(Box<anthropic::Anthropic>),
}

impl ClientConfig {
    /// Build the matching native Rig client with the same base URL, API key,
    /// and custom headers. OpenAI-compatible providers use Chat Completions,
    /// which has the broadest compatibility across local and hosted servers.
    pub fn rig_client(&self) -> Result<RigClient, LlmError> {
        match self.provider {
            crate::wire::common::Provider::OpenAiCompatible => {
                Ok(RigClient::OpenAi(Box::new(self.rig_openai_client()?)))
            }
            crate::wire::common::Provider::Anthropic => {
                Ok(RigClient::Anthropic(Box::new(self.rig_anthropic_client()?)))
            }
        }
    }

    pub fn rig_openai_client(&self) -> Result<openai::OpenAI, LlmError> {
        if self.provider != crate::wire::common::Provider::OpenAiCompatible {
            return Err(LlmError::Config(
                "an OpenAI-compatible Rig client requires the OpenAI protocol".into(),
            ));
        }
        if !matches!(self.auth_scheme, AuthScheme::Bearer | AuthScheme::None) {
            return Err(LlmError::Config(
                "Rig's OpenAI adapter supports bearer or no-auth-compatible endpoints".into(),
            ));
        }
        // Rig's typed client requires a bearer credential. A harmless sentinel
        // keeps no-auth local servers compatible; such servers ignore the header.
        let api_key = if self.api_key.is_empty() {
            "llm-relay-local"
        } else {
            &self.api_key
        };
        Ok(openai::OpenAIConfig::new(api_key)
            .with_base_url(normalized_api_base(self))
            .with_route(openai::Route::Chat)
            .connect(build_transport(&self.headers)?))
    }

    pub fn rig_anthropic_client(&self) -> Result<anthropic::Anthropic, LlmError> {
        if self.provider != crate::wire::common::Provider::Anthropic {
            return Err(LlmError::Config(
                "an Anthropic Rig client requires the Anthropic protocol".into(),
            ));
        }
        if !matches!(
            &self.auth_scheme,
            AuthScheme::Header(name) if name.eq_ignore_ascii_case("x-api-key")
        ) {
            return Err(LlmError::Config(
                "Rig's Anthropic adapter requires x-api-key authentication".into(),
            ));
        }
        Ok(anthropic::AnthropicConfig::new(self.api_key.clone())
            .with_base_url(normalized_api_base(self))
            .connect(build_transport(&self.headers)?))
    }
}

fn build_transport(
    headers: &std::collections::BTreeMap<String, String>,
) -> Result<rig_reqwest::ReqwestClient, LlmError> {
    reqwest::Client::builder()
        .default_headers(build_headers(headers)?)
        .build()
        .map(rig_reqwest::ReqwestClient::from)
        .map_err(|error| LlmError::Client(error.to_string()))
}

fn build_headers(
    headers: &std::collections::BTreeMap<String, String>,
) -> Result<rig::http_client::HeaderMap, LlmError> {
    let mut destination = rig::http_client::HeaderMap::new();
    for (name, value) in headers {
        let name = name
            .parse::<http::HeaderName>()
            .map_err(|error| LlmError::Config(error.to_string()))?;
        let value = value
            .parse::<rig::http_client::HeaderValue>()
            .map_err(|error| LlmError::Config(error.to_string()))?;
        destination.insert(name, value);
    }
    Ok(destination)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rig::completion::CompletionRequest;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[tokio::test]
    async fn rig_clients_send_custom_headers_and_protocol_routes() {
        for anthropic in [false, true] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let base = format!("http://{}/proxy", listener.local_addr().unwrap());
            let server = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                loop {
                    let mut buffer = [0; 4096];
                    let count = socket.read(&mut buffer).await.unwrap();
                    assert_ne!(count, 0, "request ended before headers");
                    request.extend_from_slice(&buffer[..count]);
                    if request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                        break;
                    }
                }
                socket.write_all(b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").await.unwrap();
                String::from_utf8(request).unwrap().to_lowercase()
            });
            let mut config = if anthropic {
                ClientConfig::anthropic("test-key", "test-model").base_url(&base)
            } else {
                ClientConfig::openai_compatible(format!("{base}/v1"), "test-key", "test-model")
            };
            config
                .headers
                .insert("x-proxy-token".into(), "custom-token".into());
            let call = async {
                match config.rig_client().unwrap() {
                    RigClient::OpenAi(client) => {
                        let result = client
                            .completion("test-model")
                            .call(CompletionRequest::new("hello").max_tokens(32))
                            .await;
                        assert!(result.is_err());
                    }
                    RigClient::Anthropic(client) => {
                        let result = client
                            .completion("test-model")
                            .call(CompletionRequest::new("hello").max_tokens(32))
                            .await;
                        assert!(result.is_err());
                    }
                }
                server.await.unwrap()
            };
            let request = tokio::time::timeout(std::time::Duration::from_secs(5), call)
                .await
                .expect("mock request completed");
            assert!(
                request.starts_with(if anthropic {
                    "post /proxy/v1/messages "
                } else {
                    "post /proxy/v1/chat/completions "
                }),
                "{request}"
            );
            assert!(request.contains("\r\nx-proxy-token: custom-token\r\n"));
            assert!(request.contains(if anthropic {
                "\r\nx-api-key: test-key\r\n"
            } else {
                "\r\nauthorization: bearer test-key\r\n"
            }));
        }
    }

    #[test]
    fn rig_clients_reject_invalid_custom_headers() {
        let mut config = ClientConfig::openai_compatible("http://localhost/v1", "", "model");
        config.headers.insert("bad header".into(), "value".into());
        assert!(matches!(config.rig_client(), Err(LlmError::Config(_))));
    }

    #[test]
    fn rig_clients_keep_custom_api_bases() {
        let openai =
            ClientConfig::openai_compatible("http://localhost:11434/custom/v1", "", "qwen3")
                .rig_openai_client()
                .expect("OpenAI client");
        assert_eq!(openai.config().base_url, "http://localhost:11434/custom/v1");
        assert_eq!(openai.config().completion_route(), openai::Route::Chat);

        let anthropic = ClientConfig::anthropic("key", "claude")
            .base_url("https://proxy.example/anthropic/v1/messages")
            .rig_anthropic_client()
            .expect("Anthropic client");
        assert_eq!(
            anthropic.config().base_url,
            "https://proxy.example/anthropic"
        );
    }
}
