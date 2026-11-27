//! File transcription, with explicit provider options and a shared result.
//!
//! This is a request/response API, not a realtime audio session. Dropping the
//! future cancels the request. Requests are not retried automatically because a
//! lost response may still represent a successfully billed transcription.

use base64::{Engine, engine::general_purpose::STANDARD};
use reqwest::multipart::{Form, Part};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::time::Duration;

use super::{AuthScheme, ClientConfig, LlmError, WireClient};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechProvider {
    ElevenLabs,
    OpenRouter,
    ChatGptProxy,
}

/// Credentials are deliberately excluded from Debug output.
#[derive(Clone)]
pub struct SpeechConfig {
    provider: SpeechProvider,
    transport: ClientConfig,
    max_audio_bytes: usize,
}

impl SpeechConfig {
    /// Internal subscription STT exposed by claude-proxy-rs. The upstream model
    /// is undisclosed; this is not the public OpenAI transcription API.
    pub fn chatgpt_proxy(base_url: impl Into<String>, key: impl Into<String>) -> Self {
        Self {
            provider: SpeechProvider::ChatGptProxy,
            transport: ClientConfig::openai_compatible(base_url, key, "chatgpt-transcribe")
                .timeout(Duration::from_secs(75)),
            max_audio_bytes: 25 * 1024 * 1024,
        }
    }
    pub fn elevenlabs(key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            provider: SpeechProvider::ElevenLabs,
            transport: ClientConfig::openai_compatible("https://api.elevenlabs.io/v1", key, model)
                .auth_scheme(AuthScheme::Header("xi-api-key".into()))
                .timeout(Duration::from_secs(120)),
            max_audio_bytes: 25 * 1024 * 1024,
        }
    }

    pub fn openrouter(key: impl Into<String>, model: impl Into<String>) -> Self {
        Self {
            provider: SpeechProvider::OpenRouter,
            transport: ClientConfig::openrouter(key, model),
            max_audio_bytes: 25 * 1024 * 1024,
        }
    }

    #[must_use]
    pub fn base_url(mut self, base: impl Into<String>) -> Self {
        self.transport.base_url = base.into();
        self
    }

    #[must_use]
    pub fn timeout(mut self, timeout: Duration) -> Self {
        self.transport.timeout = timeout;
        self
    }

    #[must_use]
    pub fn max_response_bytes(mut self, bytes: usize) -> Self {
        self.transport.max_response_bytes = bytes.max(1);
        self
    }

    #[must_use]
    pub fn max_audio_bytes(mut self, bytes: usize) -> Self {
        self.max_audio_bytes = bytes;
        self
    }
}

/// Encoded audio file. `format` is the OpenRouter format, e.g. wav or ogg.
#[derive(Clone)]
pub struct AudioInput {
    pub bytes: Vec<u8>,
    pub filename: String,
    pub mime_type: String,
    pub format: String,
}

impl AudioInput {
    pub fn wav(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            filename: "speech.wav".into(),
            mime_type: "audio/wav".into(),
            format: "wav".into(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct ElevenLabsOptions {
    pub keyterms: Vec<String>,
    pub diarize: bool,
    pub no_verbatim: bool,
    pub tag_audio_events: bool,
    pub transcript_edit: Option<String>,
}

#[derive(Debug, Clone, Default)]
pub struct OpenRouterOptions {
    /// Native `provider` object, including provider.options and data policies.
    /// Options are provider/model-specific; unsupported fields may be ignored.
    pub provider: Option<Value>,
}

#[derive(Debug, Clone, Default)]
pub enum SpeechProviderOptions {
    #[default]
    Default,
    ElevenLabs(ElevenLabsOptions),
    OpenRouter(OpenRouterOptions),
}

#[derive(Debug, Clone, Default)]
pub struct SpeechOptions {
    /// ISO 639-1 or 639-3; None lets the provider detect the language.
    pub language: Option<String>,
    /// Word timestamps. Some OpenRouter models reject structured output.
    pub word_timestamps: bool,
    pub provider: SpeechProviderOptions,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptWord {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub speaker: Option<String>,
    pub confidence: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TranscriptSegment {
    pub text: String,
    pub start: f64,
    pub end: f64,
    pub speaker: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Transcript {
    /// Original recognition, never replaced by edited_transcript.
    pub text: String,
    pub edited_text: Option<String>,
    pub language: Option<String>,
    pub duration_seconds: Option<f64>,
    pub words: Vec<TranscriptWord>,
    pub segments: Vec<TranscriptSegment>,
    pub usage: Option<Value>,
    /// Original response preserves unsupported fields and edit-failure details.
    pub raw: Value,
}

pub struct SpeechClient {
    inner: WireClient,
    config: SpeechConfig,
}

impl SpeechClient {
    pub fn new(config: SpeechConfig) -> Result<Self, LlmError> {
        if config.transport.model.trim().is_empty() {
            return Err(LlmError::Config("transcription model is required".into()));
        }
        Ok(Self {
            inner: WireClient::new(config.transport.clone())?,
            config,
        })
    }

    pub async fn transcribe(
        &self,
        audio: AudioInput,
        options: SpeechOptions,
    ) -> Result<Transcript, LlmError> {
        if audio.bytes.is_empty() || audio.bytes.len() > self.config.max_audio_bytes {
            return Err(LlmError::Config(format!(
                "audio must contain 1..={} bytes",
                self.config.max_audio_bytes
            )));
        }
        if let Some(language) = &options.language
            && (!(2..=3).contains(&language.len())
                || !language.bytes().all(|b| b.is_ascii_alphabetic()))
        {
            return Err(LlmError::Config(
                "language must be an ISO 639-1 or 639-3 code".into(),
            ));
        }
        let request = match self.config.provider {
            SpeechProvider::ChatGptProxy => {
                if options.word_timestamps
                    || !matches!(options.provider, SpeechProviderOptions::Default)
                {
                    return Err(LlmError::Config(
                        "ChatGPT proxy supports only language and plain JSON transcription".into(),
                    ));
                }
                let part = Part::bytes(audio.bytes)
                    .file_name(audio.filename)
                    .mime_str(&audio.mime_type)?;
                let mut form = Form::new()
                    .text("model", "chatgpt-transcribe")
                    .text("response_format", "json")
                    .part("file", part);
                if let Some(language) = options.language {
                    form = form.text("language", language);
                }
                self.inner
                    .post_request(&self.inner.endpoint("audio/transcriptions"))?
                    .multipart(form)
            }
            SpeechProvider::ElevenLabs => {
                let extra = match options.provider {
                    SpeechProviderOptions::Default => ElevenLabsOptions::default(),
                    SpeechProviderOptions::ElevenLabs(extra) => extra,
                    _ => {
                        return Err(LlmError::Config(
                            "OpenRouter options on ElevenLabs request".into(),
                        ));
                    }
                };
                validate_elevenlabs_options(&extra)?;
                let part = Part::bytes(audio.bytes)
                    .file_name(audio.filename)
                    .mime_str(&audio.mime_type)?;
                let mut form = Form::new()
                    .text("model_id", self.config.transport.model.clone())
                    .part("file", part)
                    .text(
                        "timestamps_granularity",
                        if options.word_timestamps {
                            "word"
                        } else {
                            "none"
                        },
                    )
                    .text("diarize", extra.diarize.to_string())
                    .text("no_verbatim", extra.no_verbatim.to_string())
                    .text("tag_audio_events", extra.tag_audio_events.to_string());
                if let Some(language) = options.language {
                    form = form.text("language_code", language);
                }
                for term in extra.keyterms {
                    form = form.text("keyterms", term);
                }
                if let Some(edit) = extra.transcript_edit {
                    form = form.text("transcript_edit", edit);
                }
                self.inner
                    .post_request(&self.inner.endpoint("speech-to-text"))?
                    .multipart(form)
            }
            SpeechProvider::OpenRouter => {
                let extra = match options.provider {
                    SpeechProviderOptions::Default => OpenRouterOptions::default(),
                    SpeechProviderOptions::OpenRouter(extra) => extra,
                    _ => return Err(LlmError::Config(
                        "ElevenLabs options on OpenRouter request; use provider.options explicitly"
                            .into(),
                    )),
                };
                if extra.provider.as_ref().is_some_and(|v| !v.is_object()) {
                    return Err(LlmError::Config(
                        "OpenRouter provider must be an object".into(),
                    ));
                }
                if !["wav", "mp3", "flac", "m4a", "ogg", "webm", "aac"]
                    .contains(&audio.format.as_str())
                {
                    return Err(LlmError::Config(
                        "unsupported OpenRouter audio format".into(),
                    ));
                }
                let mut body = json!({
                    "model": self.config.transport.model,
                    "input_audio": {"data": STANDARD.encode(&audio.bytes), "format": audio.format},
                    "response_format": if options.word_timestamps { "verbose_json" } else { "json" }
                });
                if options.word_timestamps {
                    body["timestamp_granularities"] = json!(["segment", "word"]);
                }
                if let Some(language) = options.language {
                    body["language"] = language.into();
                }
                if let Some(provider) = extra.provider {
                    body["provider"] = provider;
                }
                self.inner
                    .request(&self.inner.endpoint("audio/transcriptions"))?
                    .json(&body)
            }
        };
        let mut response = request.send().await?;
        let status = response.status();
        // Classify rejections before reading a potentially slow/unbounded error body.
        if !status.is_success() {
            let retry_after = response
                .headers()
                .get(reqwest::header::RETRY_AFTER)
                .and_then(|value| value.to_str().ok())
                .and_then(parse_retry_after);
            if retry_after.is_some() || matches!(status.as_u16(), 408 | 429 | 500..=599) {
                return Err(LlmError::TranscriptionUnavailable {
                    status: status.as_u16(),
                    retry_after,
                });
            }
            return Err(LlmError::ApiError {
                status: status.as_u16(),
                body: "transcription request rejected".into(),
            });
        }
        let limit = self.config.transport.max_response_bytes;
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await? {
            let actual = bytes.len().saturating_add(chunk.len());
            if actual > limit {
                return Err(LlmError::ResponseTooLarge { limit, actual });
            }
            bytes.extend_from_slice(&chunk);
        }
        normalize_response(self.config.provider, &bytes)
    }
}

pub(super) fn parse_retry_after(value: &str) -> Option<Duration> {
    value
        .trim()
        .parse::<u64>()
        .ok()
        .map(Duration::from_secs)
        .or_else(|| {
            httpdate::parse_http_date(value).ok().map(|date| {
                date.duration_since(std::time::SystemTime::now())
                    .unwrap_or_default()
            })
        })
}

fn validate_elevenlabs_options(options: &ElevenLabsOptions) -> Result<(), LlmError> {
    if options.keyterms.len() > 1000
        || options.keyterms.iter().any(|term| {
            term.trim().is_empty()
                || term.chars().count() > 50
                || term.split_whitespace().count() > 5
                || term.contains(['<', '>', '{', '}', '[', ']', '\\'])
        })
    {
        return Err(LlmError::Config(
            "invalid ElevenLabs keyterms (max 1000 terms, 50 characters and 5 words each)".into(),
        ));
    }
    if options
        .transcript_edit
        .as_ref()
        .is_some_and(|edit| edit.chars().count() > 2000)
    {
        return Err(LlmError::Config(
            "transcript_edit exceeds 2000 characters".into(),
        ));
    }
    Ok(())
}

#[derive(Deserialize)]
struct WireTranscript {
    text: String,
    language: Option<String>,
    language_code: Option<String>,
    duration: Option<f64>,
    audio_duration_secs: Option<f64>,
    edited_transcript: Option<Value>,
    usage: Option<Value>,
    #[serde(default)]
    words: Option<Vec<WireWord>>,
    #[serde(default)]
    segments: Option<Vec<WireSegment>>,
}

#[derive(Deserialize)]
struct WireWord {
    text: Option<String>,
    word: Option<String>,
    start: Option<f64>,
    end: Option<f64>,
    #[serde(rename = "type")]
    kind: Option<String>,
    speaker_id: Option<Value>,
    speaker: Option<Value>,
    confidence: Option<f64>,
}

#[derive(Deserialize)]
struct WireSegment {
    text: String,
    start: f64,
    end: f64,
    speaker: Option<Value>,
}

fn speaker_id(value: Option<Value>) -> Option<String> {
    match value {
        Some(Value::String(s)) => Some(s),
        Some(Value::Number(n)) => Some(n.to_string()),
        _ => None,
    }
}

fn normalize_response(provider: SpeechProvider, bytes: &[u8]) -> Result<Transcript, LlmError> {
    let raw: Value = serde_json::from_slice(bytes)
        .map_err(|_| LlmError::ParseResponse("invalid transcription JSON".into()))?;
    let wire: WireTranscript = serde_json::from_value(raw.clone())
        .map_err(|_| LlmError::ParseResponse("invalid transcription response shape".into()))?;
    let words = wire
        .words
        .unwrap_or_default()
        .into_iter()
        .filter(|w| w.kind.as_deref().is_none_or(|k| k == "word"))
        .map(|w| {
            let text = w
                .text
                .or(w.word)
                .ok_or_else(|| LlmError::ParseResponse("word has no text".into()))?;
            let (start, end) = match (w.start, w.end) {
                (None, None) => return Ok(None),
                (Some(start), Some(end)) => (start, end),
                _ => return Err(LlmError::ParseResponse("partial word timestamps".into())),
            };
            if !start.is_finite() || !end.is_finite() || start < 0.0 || end < start {
                return Err(LlmError::ParseResponse("invalid word timestamps".into()));
            }
            Ok(Some(TranscriptWord {
                text,
                start,
                end,
                speaker: speaker_id(w.speaker_id.or(w.speaker)),
                confidence: w.confidence,
            }))
        })
        .collect::<Result<Vec<_>, LlmError>>()?
        .into_iter()
        .flatten()
        .collect();
    let segments = wire
        .segments
        .unwrap_or_default()
        .into_iter()
        .map(|s| {
            if !s.start.is_finite() || !s.end.is_finite() || s.start < 0.0 || s.end < s.start {
                return Err(LlmError::ParseResponse("invalid segment timestamps".into()));
            }
            Ok(TranscriptSegment {
                text: s.text,
                start: s.start,
                end: s.end,
                speaker: speaker_id(s.speaker),
            })
        })
        .collect::<Result<Vec<_>, LlmError>>()?;
    let edited_text = wire
        .edited_transcript
        .as_ref()
        .filter(|v| v.get("kind").and_then(Value::as_str) == Some("transcript"))
        .and_then(|v| v.get("text"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    Ok(Transcript {
        text: wire.text,
        edited_text,
        language: match provider {
            SpeechProvider::ElevenLabs => wire.language_code,
            SpeechProvider::OpenRouter => wire.language,
            SpeechProvider::ChatGptProxy => None,
        },
        duration_seconds: wire.duration.or(wire.audio_duration_secs),
        words,
        segments,
        usage: wire.usage,
        raw,
    })
}
