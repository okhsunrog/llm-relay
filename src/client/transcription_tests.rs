use super::LlmError;
use super::transcription::*;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[test]
fn retry_after_accepts_seconds_and_http_date() {
    use std::time::{Duration, SystemTime};
    assert_eq!(parse_retry_after("12"), Some(Duration::from_secs(12)));
    let future = httpdate::fmt_http_date(SystemTime::now() + Duration::from_secs(60));
    let duration = parse_retry_after(&future).unwrap();
    assert!(duration > Duration::from_secs(58) && duration <= Duration::from_secs(60));
    assert_eq!(
        parse_retry_after("Thu, 01 Jan 1970 00:00:00 GMT"),
        Some(Duration::ZERO)
    );
    assert_eq!(parse_retry_after("invalid"), None);
}

async fn server(status: u16, response: Value) -> (String, tokio::task::JoinHandle<String>) {
    server_with_headers(status, response, "").await
}

async fn server_with_headers(
    status: u16,
    response: Value,
    headers: &'static str,
) -> (String, tokio::task::JoinHandle<String>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let task = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = Vec::new();
        loop {
            let mut chunk = [0; 4096];
            let n = socket.read(&mut chunk).await.unwrap();
            assert!(n > 0, "request ended before declared body");
            request.extend_from_slice(&chunk[..n]);
            if let Some(end) = request.windows(4).position(|w| w == b"\r\n\r\n") {
                let headers = String::from_utf8_lossy(&request[..end]).to_lowercase();
                let length: usize = headers
                    .lines()
                    .find_map(|l| l.strip_prefix("content-length:"))
                    .unwrap()
                    .trim()
                    .parse()
                    .unwrap();
                if request.len() >= end + 4 + length {
                    break;
                }
            }
        }
        let body = response.to_string();
        socket.write_all(format!("HTTP/1.1 {status} Test\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n{headers}\r\n{body}", body.len()).as_bytes()).await.unwrap();
        String::from_utf8(request).unwrap()
    });
    (base, task)
}

#[tokio::test]
async fn transcription_redirect_preserves_retry_after() {
    let (base, request) =
        server_with_headers(302, json!({}), "location: /region\r\nretry-after: 90\r\n").await;
    let client =
        SpeechClient::new(SpeechConfig::elevenlabs("test", "scribe_v2").base_url(base)).unwrap();
    let error = client
        .transcribe(AudioInput::wav(vec![1]), SpeechOptions::default())
        .await
        .unwrap_err();
    assert!(
        matches!(error, LlmError::TranscriptionUnavailable { status: 302, retry_after: Some(delay) } if delay == std::time::Duration::from_secs(90))
    );
    request.await.unwrap();
}

#[tokio::test]
async fn native_chat_preserves_image_history_and_reasoning() {
    let (base, captured) = server(
        200,
        json!({"choices":[{"message":{"content":"ok"},"finish_reason":"stop"}]}),
    )
    .await;
    let client = super::WireClient::new(super::ClientConfig::openai_compatible(
        base,
        "test-secret",
        "gpt-6.1-sol",
    ))
    .unwrap();
    let request = json!({"model":"gpt-6.1-sol","reasoning_effort":"low","messages":[
        {"role":"assistant","content":"previous answer"},
        {"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AQID"}}]}
    ]});
    assert_eq!(
        client.chat_openai_value(&request).await.unwrap().text(),
        Some("ok")
    );
    let sent = captured.await.unwrap();
    let (headers, body) = sent.split_once("\r\n\r\n").unwrap();
    assert!(headers.starts_with("POST /v1/chat/completions "));
    assert_eq!(serde_json::from_str::<Value>(body).unwrap(), request);
}

#[tokio::test]
async fn chatgpt_proxy_uses_multipart_without_unsupported_options() {
    let (base, captured) = server(200, json!({"text":"Go interface"})).await;
    let client = SpeechClient::new(SpeechConfig::chatgpt_proxy(base, "test-secret")).unwrap();
    let result = client
        .transcribe(
            AudioInput::wav(vec![1, 2]),
            SpeechOptions {
                language: Some("ru".into()),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(result.text, "Go interface");
    assert!(result.words.is_empty());
    let sent = captured.await.unwrap();
    assert!(
        sent.to_lowercase()
            .contains("authorization: bearer test-secret")
    );
    assert!(sent.starts_with("POST /v1/audio/transcriptions "));
    assert!(sent.contains("name=\"language\"\r\n\r\nru"));
    assert!(sent.contains("name=\"model\"\r\n\r\nchatgpt-transcribe"));
    assert!(!sent.contains("timestamps_granularity"));
    let error = client
        .transcribe(
            AudioInput::wav(vec![1]),
            SpeechOptions {
                word_timestamps: true,
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(error, LlmError::Config(_)));
}

#[tokio::test]
async fn elevenlabs_multipart_retains_original_and_edited_text() {
    let (base, captured) = server(
        200,
        json!({
            "text":"А, Rust", "language_code":"rus",
            "words":[{"text":"А,","type":"word","start":0.1,"end":0.2,"speaker_id":"speaker_0"},
                     {"text":" ","type":"spacing","start":0.2,"end":0.3},
                     {"text":"Rust","type":"word","start":0.3,"end":0.5,"logprob":-0.1}],
            "edited_transcript":{"kind":"transcript","text":"Rust"}
        }),
    )
    .await;
    let client =
        SpeechClient::new(SpeechConfig::elevenlabs("test-secret", "scribe_v2").base_url(base))
            .unwrap();
    let result = client
        .transcribe(
            AudioInput::wav(vec![1, 2, 3]),
            SpeechOptions {
                language: Some("ru".into()),
                word_timestamps: true,
                provider: SpeechProviderOptions::ElevenLabs(ElevenLabsOptions {
                    keyterms: vec!["Rust".into(), "Tokio".into()],
                    transcript_edit: Some("Remove fillers".into()),
                    ..Default::default()
                }),
            },
        )
        .await
        .unwrap();
    assert_eq!(result.text, "А, Rust");
    assert_eq!(result.edited_text.as_deref(), Some("Rust"));
    assert_eq!(result.words.len(), 2);
    assert_eq!(result.words[0].speaker.as_deref(), Some("speaker_0"));
    assert!(
        result.words[1].confidence.is_none(),
        "logprob is not confidence"
    );
    let request = captured.await.unwrap();
    let headers = request.split("\r\n\r\n").next().unwrap().to_lowercase();
    assert!(headers.starts_with("post /v1/speech-to-text "));
    assert!(headers.contains("xi-api-key: test-secret"));
    assert!(!headers.contains("authorization:"));
    assert!(headers.contains("content-type: multipart/form-data; boundary="));
    assert_eq!(request.matches("name=\"keyterms\"").count(), 2);
    assert!(request.contains("name=\"transcript_edit\""));
}

#[tokio::test]
async fn openrouter_uses_json_audio_and_native_provider_options() {
    let (base, captured) = server(
        200,
        json!({"text":"Send", "language":"en", "duration":1.0,
        "words":[{"word":"Send","start":0.0,"end":1.0,"speaker":0,"confidence":0.9}],
        "segments":[{"text":"Send","start":0.0,"end":1.0,"speaker":0}], "usage":{"cost":0.001}}),
    )
    .await;
    let client = SpeechClient::new(
        SpeechConfig::openrouter("test-secret", "microsoft/mai-transcribe-2").base_url(base),
    )
    .unwrap();
    let result = client
        .transcribe(
            AudioInput::wav(vec![1, 2, 3]),
            SpeechOptions {
                word_timestamps: true,
                provider: SpeechProviderOptions::OpenRouter(OpenRouterOptions {
                    provider: Some(json!({"options":{"azure":{"diarization":{"enabled":true}}}})),
                }),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(result.words[0].speaker.as_deref(), Some("0"));
    assert_eq!(result.segments[0].speaker.as_deref(), Some("0"));
    assert_eq!(result.usage.unwrap()["cost"], 0.001);
    let request = captured.await.unwrap();
    let (headers, body) = request.split_once("\r\n\r\n").unwrap();
    assert!(headers.starts_with("POST /v1/audio/transcriptions "));
    assert!(
        headers
            .to_lowercase()
            .contains("authorization: bearer test-secret")
    );
    let body: Value = serde_json::from_str(body).unwrap();
    assert_eq!(body["input_audio"]["data"], "AQID");
    assert_eq!(body["response_format"], "verbose_json");
    assert_eq!(
        body["provider"]["options"]["azure"]["diarization"]["enabled"],
        true
    );
}

#[tokio::test]
async fn rejects_mismatched_options_before_network_request() {
    let client = SpeechClient::new(SpeechConfig::openrouter("unused", "model")).unwrap();
    let error = client
        .transcribe(
            AudioInput::wav(vec![1]),
            SpeechOptions {
                provider: SpeechProviderOptions::ElevenLabs(Default::default()),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
    assert!(matches!(error, LlmError::Config(_)));
}

#[tokio::test]
async fn elevenlabs_without_timestamps_preserves_text_and_duration() {
    let (base,captured)=server(200,json!({"text":"Go interface","language_code":"eng","audio_duration_secs":2.5,
        "words":[{"text":"Go","type":"word","logprob":-0.01},{"text":" ","type":"spacing"},{"text":"interface","type":"word"}]})).await;
    let client =
        SpeechClient::new(SpeechConfig::elevenlabs("test", "scribe_v2").base_url(base)).unwrap();
    let result = client
        .transcribe(AudioInput::wav(vec![1]), Default::default())
        .await
        .unwrap();
    assert_eq!(result.text, "Go interface");
    assert_eq!(result.duration_seconds, Some(2.5));
    assert!(
        result.words.is_empty(),
        "Do not invent timestamps for untimed words"
    );
    assert_eq!(result.raw["words"].as_array().unwrap().len(), 3);
    captured.await.unwrap();
}

#[tokio::test]
async fn rejects_oversized_response_while_receiving() {
    let (base, captured) = server(200, json!({"text":"x".repeat(512)})).await;
    let client = SpeechClient::new(
        SpeechConfig::elevenlabs("test", "scribe_v2")
            .base_url(base)
            .max_response_bytes(64),
    )
    .unwrap();
    let error = client
        .transcribe(AudioInput::wav(vec![1]), Default::default())
        .await
        .unwrap_err();
    assert!(matches!(
        error,
        LlmError::ResponseTooLarge { limit: 64, .. }
    ));
    captured.await.unwrap();
}

#[tokio::test]
async fn provider_error_does_not_echo_untrusted_body() {
    let (base, captured) = server(401, json!({"detail":"secret or private audio"})).await;
    let client =
        SpeechClient::new(SpeechConfig::elevenlabs("test", "scribe_v2").base_url(base)).unwrap();
    let error = client
        .transcribe(AudioInput::wav(vec![1]), Default::default())
        .await
        .unwrap_err();
    assert!(matches!(error, LlmError::ApiError { status: 401, .. }));
    assert!(!error.to_string().contains("private audio"));
    captured.await.unwrap();
}
