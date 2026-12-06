# llm-relay

Provider-neutral Rust types, protocol conversion, and HTTP transport for Anthropic and OpenAI-compatible LLM APIs. The `protocol` module represents messages, tool calls/results, multimodal content and opaque reasoning independently of provider wire types. HTTP clients remain explicitly wire-oriented.

## Why use it with Rig?

The crates solve different problems:

- **llm-relay** owns portable provider configuration, custom API URLs, authentication, custom headers, retries, response limits, canonical message conversion, embeddings, and normalized SSE events.
- **Rig** owns higher-level agent orchestration: tool loops, extractors, hooks, memory, and retrieval integrations.

Enable the `rig` feature to construct native Rig clients from the same `ClientConfig`. This keeps application settings independent of a specific provider without reimplementing Rig's agent runtime.

## Features

- Anthropic and OpenAI-compatible chat APIs with arbitrary HTTP(S) API bases
- Bidirectional message, tool-call, thinking, response, and usage conversion
- Normalized OpenAI/Anthropic SSE streaming, including tool argument deltas
- OpenAI-compatible embeddings with dimensions, input type, and encoding format
- Bearer, custom API-key-header, or no-auth operation
- Custom headers, configurable timeouts, bounded responses, and retry policy
- Optional Rig client adapters
- Types-only mode for proxies and protocol gateways

## Cargo features

| Feature | Default | Description |
|---|---:|---|
| `client` | yes | HTTP chat client |
| `embeddings` | no | OpenAI-compatible embeddings |
| `transcription` | no | File STT: ElevenLabs multipart and OpenRouter JSON audio |
| `streaming` | no | Normalized SSE chat streams |
| `rig` | no | Build Rig OpenAI/Anthropic clients from `ClientConfig` |

```toml
llm-relay = { version = "1", features = ["embeddings", "streaming", "rig"] }
```

Use `default-features = false` for types and conversion without an HTTP runtime.

## Protocol conversion and 1.0 migration

`protocol::translate_request(source, target, &json)` supports Messages, Chat
Completions and Responses. Use `decode_request` / `encode_request` to edit the
neutral `Request` between codecs. Identity translations preserve native JSON;
cross-protocol translations reject unrepresentable items and return diagnostics
for approximations. Call `.enforce(Policy::Strict)` to reject those approximations,
or choose `Policy::Compatible` explicitly. Backend-specific restrictions belong
to the application.

`protocol::Decoder` consumes parsed Responses events. `Encoder` renders native
Responses, Chat Completions or Messages SSE frames; `Event::Finish` carries a
completion that can render ordinary JSON. The caller owns SSE framing input,
HTTP, cancellation, timeouts and accounting. Call `Decoder::finish()` at EOF to
detect truncation. Completed Messages/Chat responses can also be translated in
both directions; their transport stream decoders remain in the optional wire
client. There is no Messages/Chat streaming decoder in `protocol` yet.

Opaque reasoning remains tagged by its originating protocol. Responses reasoning
can round-trip through Messages thinking signatures using a versioned envelope;
foreign signed reasoning is rejected when crossing backends. This is a relay
extension, not a signature accepted by another provider.

Breaking changes from 0.3:

- Removed root `Message`, `ContentBlock`, and `MessagesResponse` exports. Use
  neutral `protocol::{Request, Item, Content}` for gateways, or explicitly import
  `wire::anthropic` types for the wire HTTP client.
- Renamed `types` to `wire`, `LlmClient` to `WireClient`, `ChatOptions` to
  `WireChatOptions`, and streaming types to `WireChatStream` / `WireStreamEvent`.
- Removed public `convert` and old `Inbound*` request types. Use `protocol`
  codecs; provider preparation helpers live under `anthropic`.
- There are no deprecated aliases. Embeddings and Rig configuration remain
  available through their existing feature flags.

## API base URL contract

For OpenAI-compatible servers, `base_url` is the complete API base before the endpoint name. It commonly ends in `/v1`:

```text
http://localhost:11434/v1 + chat/completions
https://openrouter.ai/api/v1 + embeddings
```

For Anthropic-compatible servers, both the server root and a pasted `/v1` or `/v1/messages` URL are accepted and normalized.

## Chat

```rust,no_run
use llm_relay::{WireChatOptions, ClientConfig, WireClient};

# async fn example() -> Result<(), Box<dyn std::error::Error>> {
let config = ClientConfig::openai_compatible(
    "https://llm.example.com/v1",
    "secret",
    "my-model",
)
.header("X-Tenant", "notes-rs");

let client = WireClient::new(config)?;
let response = client
    .complete("Explain hybrid search", WireChatOptions::default())
    .await?;
println!("{}", response.text());
# Ok(())
# }
```

Anthropic-compatible custom server:

```rust,no_run
# use llm_relay::{ClientConfig, WireClient};
# fn example() -> Result<(), Box<dyn std::error::Error>> {
let client = WireClient::new(
    ClientConfig::anthropic("secret", "claude-compatible-model")
        .base_url("https://anthropic-proxy.example.com"),
)?;
# Ok(())
# }
```

Local server without authentication:

```rust,no_run
# use llm_relay::{ClientConfig, WireClient};
# fn example() -> Result<(), Box<dyn std::error::Error>> {
let client = WireClient::new(ClientConfig::local_openai_compatible(
    "http://localhost:11434/v1",
    "qwen3",
))?;
# Ok(())
# }
```

## Structured output

OpenAI-compatible providers that implement `response_format.json_schema` can
return a value validated against a schema generated from the Rust type:

```rust,no_run
use llm_relay::{ClientConfig, WireClient};
use schemars::JsonSchema;
use serde::Deserialize;

#[derive(Deserialize, JsonSchema)]
struct Keywords {
    values: Vec<String>,
}

# async fn example() -> Result<(), Box<dyn std::error::Error>> {
let client = WireClient::new(ClientConfig::openrouter("secret", "google/gemini-3.1-flash-lite"))?;
let response = client
    .complete_structured::<Keywords>("Extract keywords from: Rust and SQLite", "keywords", None)
    .await?;
println!("{:?}", response.data.values);
# Ok(())
# }
```

OpenAI-compatible transports use strict `response_format.json_schema`. Native
Anthropic Messages transports use `output_config.format` with the generated
schema and deserialize the constrained JSON response through the same typed API.

## Streaming

```rust,no_run
use futures_util::StreamExt;
use llm_relay::{WireChatOptions, ClientConfig, WireClient, WireStreamEvent};
use llm_relay::wire::anthropic::Message;

# async fn example() -> Result<(), Box<dyn std::error::Error>> {
let client = WireClient::new(ClientConfig::openrouter("secret", "openai/gpt-5.4-mini"))?;
let mut stream = client
    .chat_stream(&[Message::user_text("Hello")], WireChatOptions::default())
    .await?;

while let Some(event) = stream.next().await {
    match event? {
        WireStreamEvent::TextDelta { text } => print!("{text}"),
        WireStreamEvent::Usage { usage } => eprintln!("{} tokens", usage.total_tokens()),
        _ => {}
    }
}
# Ok(())
# }
```

## Embeddings

```rust,no_run
use llm_relay::{EmbeddingsClient, EmbeddingsConfig};

# async fn example() -> Result<(), Box<dyn std::error::Error>> {
let client = EmbeddingsClient::new(
    EmbeddingsConfig::openai_compatible(
        "https://embeddings.example.com/v1",
        "secret",
        "embedding-model",
    )
    .dimensions(1024)
    .input_type("document"),
)?;
let vectors = client.create_embeddings(&["first", "second"]).await?;
# Ok(())
# }
```

## File transcription

Enable `transcription` for native ElevenLabs and OpenRouter file transcription.
This does not enable a realtime WebSocket session. The application owns audio
capture, VAD, segmentation, ordering, revisions and cancellation.

```rust,no_run
use llm_relay::{AudioInput, ElevenLabsOptions, SpeechClient, SpeechConfig,
    SpeechOptions, SpeechProviderOptions};

# async fn example() -> Result<(), Box<dyn std::error::Error>> {
let client = SpeechClient::new(SpeechConfig::elevenlabs(
    std::env::var("ELEVENLABS_API_KEY")?, "scribe_v2"))?;
let transcript = client.transcribe(
    AudioInput::wav(std::fs::read("speech.wav")?),
    SpeechOptions {
        language: Some("ru".into()),
        word_timestamps: true,
        provider: SpeechProviderOptions::ElevenLabs(ElevenLabsOptions {
            keyterms: vec!["Rust".into(), "Tokio".into()],
            ..Default::default()
        }),
    },
).await?;
println!("{}", transcript.text);
# Ok(())
# }
```

For OpenRouter use `SpeechConfig::openrouter(key, "elevenlabs/scribe-v2")`.
It sends base64 JSON to `audio/transcriptions`; native ElevenLabs sends multipart
to `speech-to-text` with `xi-api-key`. Common results preserve original text,
optional edited text, words, speakers, segments, usage and the raw response.
ElevenLabs log probabilities are not mislabeled as confidence scores.

`OpenRouterOptions::provider` accepts the native routing/options object. Vendor
options differ by model and provider: vocabulary and editing are not silently
translated into supposedly universal fields. Passing the wrong provider's typed
options returns a configuration error before any request.

Audio is buffered in memory with a configurable 25 MiB default ceiling. Response
bodies are limited while receiving. There are no automatic retries: a lost
response can still have been billed. Dropping the future cancels the request;
the server may already have processed it. Provider error bodies are not echoed
into error messages. Timestamps always refer to original recognition, not edited
text. This feature has local HTTP contract tests; live API compatibility must
be checked separately before relying on a particular provider option.

## Rig adapter

```rust,no_run
use llm_relay::{ClientConfig, RigClient};

# fn example() -> Result<(), Box<dyn std::error::Error>> {
let config = ClientConfig::openai_compatible(
    "http://localhost:8000/v1",
    "",
    "local-model",
);

match config.rig_client()? {
    RigClient::OpenAi(client) => {
        let _model = client.completion(&config.model);
    }
    RigClient::Anthropic(client) => {
        let _model = client.completion(&config.model);
    }
}
# Ok(())
# }
```

The adapter uses Rig 0.44 provider clients. Call `client.completion(model)` to
build a model, then use
`model.call(rig::completion::CompletionRequest::new(prompt).max_tokens(1024))`
for a single completion or pass the model to the separate `rig-agent` runtime.
OpenAI-compatible clients keep using Chat Completions rather than Responses.
The `RigClient` variants now contain boxed `OpenAI` and `Anthropic` clients;
code naming the previous Rig client types must migrate to the new types.

Not every “compatible” server implements streaming, tool calling, structured output, or usage reporting. Applications should probe the capabilities they actually need instead of assuming complete compatibility.

## Native multimodal chat

`WireClient::chat_openai_attempt(&serde_json::Value)` sends a non-streaming native
chat request without flattening image content into text. It retains the caller's
message history, `image_url` parts, `reasoning_effort` and response schema. The
caller owns the wire schema and provider capability checks; transport auth,
timeouts and response limits still come from `ClientConfig`. This native method
performs one attempt without hidden retries and retains HTTP Retry-After.

With the `streaming` feature, `chat_openai_stream_attempt(request, on_text)`
preserves the same native fields and returns the final `ChatResponse`, while
calling `on_text` for content deltas. It performs no hidden retries, retains
HTTP `Retry-After`, bounds bytes before SSE parsing, and requires a finish reason
and `[DONE]`. Reasoning is excluded from content callbacks. A server returning
ordinary JSON is accepted without callbacks. Callers own structured prefix
validation and must treat preview text as provisional until successful completion.

## Subscription transcription proxies

With `transcription`, `SpeechConfig::chatgpt_proxy(base_url, key)` targets the
`claude-proxy-rs` multipart `/audio/transcriptions` contract: Bearer authentication,
`model=chatgpt-transcribe`, `response_format=json`, file and optional language.
It returns the same normalized Transcript while preserving the raw response.
Word timestamps and provider-specific options are rejected before upload.
The upstream ASR model is undisclosed; this is not the public transcription API.

Transient transcription HTTP errors (408, 429, 5xx) and any other non-success
response carrying `Retry-After` (for example a refused redirect) return
`LlmError::TranscriptionUnavailable { status, retry_after }`. `Retry-After` supports
both seconds and HTTP dates. Error bodies are discarded before reading; permanent
rejections retain `ApiError`. There are still no automatic retries or provider
switches: applications own cooldowns, fallback consent and duplicate billing.

Cache-write usage retains the optional `cache_creation` duration breakdown (`ephemeral_5m_input_tokens` and `ephemeral_1h_input_tokens`) in typed responses, streaming usage and Messages/Chat Completions response conversions. Older responses without the breakdown remain supported. Code constructing `Usage` or `ResponseUsage` with struct literals must include the new optional field (or use `..Default::default()` for `Usage`).
