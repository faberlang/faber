//! Bounded HTTP admission for typed completion snapshots.
use super::children::{BackendHandle, ChildTeardown};
use super::completion::{
    AdmittedCompletion, CompletionReply, Correlation, GenerationSettings, ToolCall,
};
use crate::catalog::Catalog;
use crate::history::{Content, HistorySnapshot, Role};
use faber_leaf::{Arg, Reply};
use serde_json::{Value, json};
use std::collections::{HashMap, VecDeque};

/// Transport-owned settings; headers can include provider credentials and must
/// never be passed to history, providers of tools, or diagnostic output.
pub struct HttpCompletionConfig {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub slots: usize,
    pub max_queued: usize,
    pub max_request_bytes: usize,
    pub max_response_bytes: usize,
    pub timeout_ms: i64,
}
struct Flight {
    request: Option<AdmittedCompletion>,
    teardown: Option<(ChildTeardown, Correlation)>,
    bytes: usize,
}
/// Owns a leaf HTTP pool. Call `pump` from the host reactor, never from the
/// generated agent loop. Pending entries contain capabilities, not JSON bodies.
pub struct HttpCompletionAdapter {
    config: HttpCompletionConfig,
    pool: i64,
    pending: VecDeque<AdmittedCompletion>,
    active: HashMap<i64, Flight>,
    last_session: Option<Correlation>,
    closed: bool,
    pool_closed: bool,
    cleanup_errors: Vec<String>,
}
impl HttpCompletionAdapter {
    pub fn open(config: HttpCompletionConfig) -> Result<Self, String> {
        if config.slots == 0
            || config.max_request_bytes == 0
            || config.max_response_bytes == 0
            || config.timeout_ms <= 0
        {
            return Err("invalid HTTP completion limits".into());
        }
        let slots = i64::try_from(config.slots).map_err(|_| "HTTP slot limit overflow")?;
        let max_body =
            i64::try_from(config.max_response_bytes).map_err(|_| "HTTP response limit overflow")?;
        let Reply::Int(pool) = call(
            "http:client_open_pool",
            &[Arg::Map(vec![
                ("max_total_conns".into(), Arg::Int(slots)),
                ("max_idle_per_host".into(), Arg::Int(slots)),
                ("max_body_bytes".into(), Arg::Int(max_body)),
            ])],
        )?
        else {
            return Err("HTTP pool returned invalid handle".into());
        };
        Ok(Self {
            config,
            pool,
            pending: VecDeque::new(),
            active: HashMap::new(),
            last_session: None,
            closed: false,
            pool_closed: false,
            cleanup_errors: Vec::new(),
        })
    }
    /// Reject without consuming the capability when the pending queue is full.
    pub fn enqueue(&mut self, request: AdmittedCompletion) -> Result<(), AdmittedCompletion> {
        if self.closed || self.pending.len() >= self.config.max_queued {
            return Err(request);
        }
        self.pending.push_back(request);
        Ok(())
    }
    /// Cancel a queued or in-flight call. A cancelled HTTP slot remains charged
    /// until the reactor reports its terminal event.
    pub fn cancel(&mut self, correlation: Correlation) -> bool {
        if let Some(pos) = self
            .pending
            .iter()
            .position(|r| r.correlation() == correlation)
        {
            if let Some(request) = self.pending.remove(pos) {
                let cancelled = request.cancel();
                request.confirm_backend_complete();
                return cancelled;
            }
        }
        for (&id, flight) in &mut self.active {
            if flight
                .request
                .as_ref()
                .is_some_and(|r| r.correlation() == correlation)
            {
                let Some(request) = flight.request.take() else {
                    return false;
                };
                let cancelled = request.cancel();
                if let Err(error) = call("http:client_cancel", &[Arg::Int(self.pool), Arg::Int(id)])
                {
                    self.cleanup_errors.push(error);
                }
                return cancelled;
            }
        }
        false
    }
    #[must_use]
    pub fn queued(&self) -> usize {
        self.pending.len()
    }
    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.active.len()
    }
    /// Bytes handed to HTTP for live requests, including cancelling slots.
    #[must_use]
    pub fn in_flight_bytes(&self) -> usize {
        self.active.values().map(|f| f.bytes).sum()
    }
    /// Close admission and cancel all work. In-flight slots remain reserved
    /// until their actual reactor terminal events are observed by `pump`.
    pub fn close(&mut self) {
        self.closed = true;
        for request in self.pending.drain(..) {
            request.cancel();
            request.confirm_backend_complete();
        }
        for (&id, flight) in &mut self.active {
            if let Some(request) = flight.request.take() {
                request.cancel();
                if let Err(error) = call("http:client_cancel", &[Arg::Int(self.pool), Arg::Int(id)])
                {
                    self.cleanup_errors.push(error);
                }
            }
        }
    }
    /// Take failures encountered while asking the reactor to cancel work.
    pub fn take_cleanup_errors(&mut self) -> Vec<String> {
        std::mem::take(&mut self.cleanup_errors)
    }
    /// Close the owned reactor pool explicitly, reporting close failures.
    pub fn close_pool(&mut self) -> Result<(), String> {
        if !self.closed {
            self.close();
        }
        if !self.pool_closed {
            call("http:client_close_pool", &[Arg::Int(self.pool)])?;
            self.pool_closed = true;
        }
        Ok(())
    }
    /// Drain terminal events and alternate sessions with queued work.
    /// `wait_ms` is bounded by the caller.
    pub fn pump(&mut self, wait_ms: i64) -> Result<(), String> {
        for (&id, flight) in &mut self.active {
            if flight
                .request
                .as_ref()
                .is_some_and(|request| request.with_request(|_, _, _| ()).is_none())
            {
                flight.request = None;
                if let Err(error) = call("http:client_cancel", &[Arg::Int(self.pool), Arg::Int(id)])
                {
                    self.cleanup_errors.push(error);
                }
            }
        }
        let wait_ms = if !self.pending.is_empty() && self.active.len() < self.config.slots {
            0
        } else {
            wait_ms.max(0)
        };
        let Reply::List(events) = call(
            "http:client_next_events",
            &[Arg::Int(self.pool), Arg::Int(wait_ms), Arg::Int(256)],
        )?
        else {
            return Err("HTTP reactor returned invalid events".into());
        };
        for event in events {
            self.event(event);
        }
        while self.active.len() < self.config.slots {
            let pos = self
                .last_session
                .and_then(|last| {
                    self.pending
                        .iter()
                        .position(|request| !request.correlation().same_session(last))
                })
                .unwrap_or(0);
            let Some(request) = self.pending.remove(pos) else {
                break;
            };
            let Some(body) = request.with_request(|history, catalog, settings| {
                render(history, catalog, settings, self.config.max_request_bytes)
            }) else {
                request.confirm_backend_complete();
                continue;
            };
            let body = match body {
                Ok(body) if body.len() <= self.config.max_request_bytes => body,
                Ok(_) => {
                    request.finish(Err("HTTP request body exceeds limit".into()));
                    request.confirm_backend_complete();
                    continue;
                }
                Err(e) => {
                    request.finish(Err(e));
                    request.confirm_backend_complete();
                    continue;
                }
            };
            if request.with_request(|_, _, _| ()).is_none() {
                request.confirm_backend_complete();
                continue;
            }
            let bytes = body.len();
            let teardown = request
                .backend_teardown()
                .map(|teardown| (teardown, request.correlation()));
            let headers = self
                .config
                .headers
                .iter()
                .map(|(k, v)| (k.clone(), Arg::Str(v.clone())))
                .collect();
            let result = call(
                "http:client_start",
                &[
                    Arg::Int(self.pool),
                    Arg::Str("POST".into()),
                    Arg::Str(self.config.url.clone()),
                    Arg::Map(headers),
                    Arg::Bytes(body),
                    Arg::Bool(false),
                    Arg::Int(self.config.timeout_ms),
                ],
            );
            match result {
                Ok(Reply::Int(id)) => {
                    self.last_session = Some(request.correlation());
                    self.active.insert(
                        id,
                        Flight {
                            request: Some(request),
                            teardown,
                            bytes,
                        },
                    );
                }
                Ok(_) => {
                    request.finish(Err("HTTP start returned invalid handle".into()));
                    request.confirm_backend_complete();
                }
                Err(error) => {
                    request.finish(Err(error));
                    request.confirm_backend_complete();
                }
            }
        }
        Ok(())
    }
    fn event(&mut self, event: Reply) {
        let Reply::Map(fields) = event else {
            return;
        };
        let get = |key: &str| {
            fields
                .iter()
                .find(|(name, _)| name == key)
                .map(|(_, value)| value)
        };
        let Some(Reply::Int(id)) = get("req_id") else {
            return;
        };
        let Some(Reply::Str(kind)) = get("kind") else {
            return;
        };
        if kind != "response" && kind != "error" {
            return;
        }
        let Some(flight) = self.active.remove(id) else {
            return;
        };
        let Flight {
            request, teardown, ..
        } = flight;
        if let Some(request) = request {
            let result = if kind == "error" {
                let error = match get("error_kind") {
                    Some(Reply::Str(s)) => s.as_str(),
                    _ => "transport",
                };
                let message = match get("message") {
                    Some(Reply::Str(s)) => s.as_str(),
                    _ => "unknown error",
                };
                Err(format!("gateway transport {error}: {message}"))
            } else {
                match (get("status"), get("body")) {
                    (Some(Reply::Int(status)), Some(Reply::Bytes(body)))
                        if !(200..300).contains(status) =>
                    {
                        Err(format!(
                            "gateway HTTP {status}: {}",
                            String::from_utf8_lossy(body)
                        ))
                    }
                    (Some(Reply::Int(_)), Some(Reply::Bytes(body))) => parse_reply(body),
                    _ => Err("invalid HTTP response event".into()),
                }
            };
            request.finish(result);
        }
        if let Some((teardown, correlation)) = teardown {
            teardown.complete(BackendHandle::Completion(correlation));
        }
    }
}
impl Drop for HttpCompletionAdapter {
    fn drop(&mut self) {
        for request in self.pending.drain(..) {
            request.cancel();
            request.confirm_backend_complete();
        }
        for (_, flight) in self.active.drain() {
            if let Some(request) = flight.request {
                request.cancel();
            }
        }
        if !self.pool_closed {
            drop(call("http:client_close_pool", &[Arg::Int(self.pool)]));
        }
    }
}
fn call(route: &str, args: &[Arg]) -> Result<Reply, String> {
    faber_leaf::serve(route, args)
        .ok_or_else(|| "HTTP reactor route unavailable".to_owned())?
        .map_err(|error| error.to_string())
}

fn utf8(bytes: &[u8]) -> Result<&str, String> {
    std::str::from_utf8(bytes).map_err(|_| "history text is not UTF-8".into())
}
fn role(role: &Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
    }
}
/// Typed entries are projected; validated raw messages retain their exact wire.
fn render(
    history: &HistorySnapshot,
    catalog: &Catalog,
    settings: &GenerationSettings,
    limit: usize,
) -> Result<Vec<u8>, String> {
    enum Message<'a> {
        Typed(Value),
        Raw(&'a [u8]),
    }
    let mut messages: Vec<Message<'_>> = Vec::new();
    let mut call_group = false;
    for (_, entry) in history.iter() {
        match entry {
            Content::RawMessage { body, .. } => {
                messages.push(Message::Raw(body));
                call_group = false;
            }
            Content::Message { role: r, body, .. } => {
                messages.push(Message::Typed(
                    json!({"role":role(r), "content":utf8(body)?}),
                ));
                call_group = false;
            }
            Content::AssistantCall {
                call_id,
                name,
                arguments,
                ..
            } => {
                let header = !call_group
                    && messages
                        .last()
                        .is_some_and(|m| matches!(m, Message::Typed(value) if value["role"] == "assistant" && value.get("tool_calls").is_none()));
                if !call_group && !header {
                    messages.push(Message::Typed(json!({"role":"assistant", "content":null})));
                }
                let Some(Message::Typed(Value::Object(message))) = messages.last_mut() else {
                    return Err("invalid assistant call group".into());
                };
                let calls = message.entry("tool_calls").or_insert_with(|| json!([]));
                let Some(calls) = calls.as_array_mut() else {
                    return Err("invalid assistant tool calls".into());
                };
                calls.push(json!({"id":call_id,"type":"function","function":{"name":name,"arguments":utf8(arguments)?}}));
                call_group = true;
            }
            Content::ToolResult { call_id, body, .. } => {
                messages.push(Message::Typed(
                    json!({"role":"tool", "tool_call_id":call_id,"content":utf8(body)?}),
                ));
                call_group = false;
            }
        }
    }
    let mut payload = json!({"model":settings.model});
    if let Some(tokens) = settings.max_tokens.filter(|n| *n > 0) {
        payload["max_tokens"] = json!(tokens);
    }
    if settings.tools_enabled {
        let wire = catalog.model_tools_wire(true);
        let tools: Value = serde_json::from_str(&wire).map_err(|_| "invalid catalog".to_owned())?;
        if tools.as_array().is_some_and(|items| !items.is_empty()) {
            payload["tools"] = tools;
            payload["tool_choice"] = json!("auto");
        }
    }
    let mut out = LimitedWriter {
        bytes: Vec::new(),
        limit,
    };
    use std::io::Write;
    serde_json::to_writer(&mut out, &payload)
        .map_err(|_| "HTTP request body exceeds limit".to_owned())?;
    out.bytes.pop(); // Replace the object terminator with the messages member.
    out.write_all(b",\"messages\":[")
        .map_err(|_| "HTTP request body exceeds limit")?;
    for (index, message) in messages.into_iter().enumerate() {
        if index != 0 {
            out.write_all(b",")
                .map_err(|_| "HTTP request body exceeds limit")?;
        }
        match message {
            Message::Typed(value) => serde_json::to_writer(&mut out, &value)
                .map_err(|_| "HTTP request body exceeds limit".to_owned())?,
            Message::Raw(body) => out
                .write_all(body)
                .map_err(|_| "HTTP request body exceeds limit")?,
        }
    }
    out.write_all(b"]}")
        .map_err(|_| "HTTP request body exceeds limit")?;
    Ok(out.bytes)
}

struct LimitedWriter {
    bytes: Vec<u8>,
    limit: usize,
}
impl std::io::Write for LimitedWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > self.limit.saturating_sub(self.bytes.len()) {
            return Err(std::io::Error::other("request body exceeds limit"));
        }
        self.bytes.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
fn parse_reply(body: &[u8]) -> Result<CompletionReply, String> {
    let root: Value = serde_json::from_slice(body).map_err(|_| "invalid gateway response JSON")?;
    let raw_root: HashMap<&str, &serde_json::value::RawValue> =
        serde_json::from_slice(body).map_err(|_| "invalid gateway response JSON")?;
    let raw_choices: Vec<&serde_json::value::RawValue> = serde_json::from_str(
        raw_root
            .get("choices")
            .ok_or("gateway response missing choices")?
            .get(),
    )
    .map_err(|_| "gateway response missing choices")?;
    let raw_choice: HashMap<&str, &serde_json::value::RawValue> = serde_json::from_str(
        raw_choices
            .first()
            .ok_or("gateway response missing choices")?
            .get(),
    )
    .map_err(|_| "gateway response missing choices")?;
    let raw_message = raw_choice
        .get("message")
        .ok_or("gateway response missing message")?
        .get()
        .to_owned();
    let choice = root
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|v| v.first())
        .ok_or("gateway response missing choices")?;
    let msg = choice
        .get("message")
        .filter(|v| v.is_object())
        .ok_or("gateway response missing message")?;
    let text = |v: &Value, key: &str| v.get(key).and_then(Value::as_str).unwrap_or("").to_owned();
    let mut reasoning = text(msg, "reasoning");
    if reasoning.trim().is_empty() {
        reasoning = text(msg, "reasoning_content");
    }
    let calls = msg
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .map(|c| ToolCall {
            id: text(c, "id"),
            name: text(&c["function"], "name"),
            arguments: c["function"]
                .get("arguments")
                .and_then(Value::as_str)
                .unwrap_or("{}")
                .to_owned(),
        })
        .collect();
    Ok(CompletionReply {
        raw_message: Some(raw_message),
        content: text(msg, "content"),
        reasoning,
        finish_reason: text(choice, "finish_reason").trim().to_lowercase(),
        tool_calls: calls,
        prompt_tokens: root["usage"]["prompt_tokens"].as_u64().unwrap_or(0),
        completion_tokens: root["usage"]["completion_tokens"].as_u64().unwrap_or(0),
    })
}

#[cfg(test)]
#[path = "http_completion_test.rs"]
mod tests;
