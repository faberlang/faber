//! Opt-in reference-history adapter for generated hosted agents.
use crate::catalog::Catalog;
use crate::history::{Content, ConversationView, HistorySnapshot};
use crate::hosted::children::ChildTeardown;
use crate::hosted::completion::{
    AdmittedCompletion, CompletionCancellation, CompletionReply, CompletionSession,
    GenerationSettings, Settlement,
};
use faber::Valor;
use faber::frame::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest};
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};

pub const APPEND_ROUTE: &str = "faber:agent/history_append";
pub const STATS_ROUTE: &str = "faber:agent/history_stats";
pub const READ_ROUTE: &str = "faber:agent/history_read";
pub const REPLACE_ROUTE: &str = "faber:agent/history_replace";
pub const REFERENCE_COMPLETE_ROUTE: &str = "faber:agent/reference_complete";
pub const AUXILIARY_COMPLETE_ROUTE: &str = "faber:agent/reference_aux_complete";

/// Submit an admitted completion to the shared transport.
pub type Submit = dyn Fn(AdmittedCompletion) -> Result<(), String> + Send + Sync;

struct State {
    session: CompletionSession,
    estimates: Vec<usize>,
    estimate_total: usize,
}
/// Wrap one session dispatch. The owner supplies the provider transport and a view.
pub struct ReferenceHost {
    inner: Arc<dyn HostDispatch>,
    catalog: Arc<Catalog>,
    state: Mutex<State>,
    submit: Arc<Submit>,
}

fn message(content: &Content) -> Result<Value, String> {
    match content {
        Content::RawMessage { body, .. } => serde_json::from_slice(body).map_err(|e| e.to_string()),
        _ => Err("reference adapter requires raw provider messages".into()),
    }
}
fn estimate(value: &Value) -> usize {
    value
        .get("content")
        .and_then(Value::as_str)
        .map_or(0, |s| s.chars().count())
        + 32
}
fn response_wire(reply: CompletionReply) -> Result<String, String> {
    let message: Value = if let Some(raw) = reply.raw_message {
        serde_json::from_str(&raw).map_err(|e| format!("invalid provider message: {e}"))?
    } else {
        let calls: Vec<Value> = reply.tool_calls.into_iter().map(|call| json!({"id": call.id, "type": "function", "function": {"name":call.name, "arguments":call.arguments}})).collect();
        let mut message =
            json!({"role":"assistant", "content":reply.content, "reasoning":reply.reasoning});
        if !calls.is_empty() {
            message["tool_calls"] = Value::Array(calls);
        }
        message
    };
    // Reject invalid roles and exchange metadata before returning to the agent.
    if !matches!(
        Content::raw_message(message.to_string().into_bytes())?,
        Content::RawMessage {
            role: crate::history::Role::Assistant,
            ..
        }
    ) {
        return Err("provider completion must be an assistant message".into());
    }
    Ok(json!({"choices":[{"message":message,"finish_reason":reply.finish_reason}], "usage":{"prompt_tokens":reply.prompt_tokens,"completion_tokens":reply.completion_tokens}}).to_string())
}
impl ReferenceHost {
    pub fn new(
        inner: Arc<dyn HostDispatch>,
        view: ConversationView,
        catalog: Arc<Catalog>,
        submit: Arc<Submit>,
    ) -> Result<Self, String> {
        Self::new_shared(inner, Arc::new(Mutex::new(view)), catalog, submit)
    }
    /// Share the view with lookup tools; only this adapter may mutate it.
    pub fn new_shared(
        inner: Arc<dyn HostDispatch>,
        view: Arc<Mutex<ConversationView>>,
        catalog: Arc<Catalog>,
        submit: Arc<Submit>,
    ) -> Result<Self, String> {
        let guard = view
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let estimates: Vec<usize> = guard
            .iter()
            .map(|(_, item)| message(item).map(|v| estimate(&v)))
            .collect::<Result<_, _>>()?;
        drop(guard);
        let session = CompletionSession::new_shared(view, Arc::clone(&catalog), 1, |_| {})?;
        let estimate_total = estimates.iter().sum();
        Ok(Self {
            inner,
            catalog,
            state: Mutex::new(State {
                session,
                estimates,
                estimate_total,
            }),
            submit,
        })
    }
    /// Attach child teardown tracking to this host's completion session.
    pub fn with_teardown(self, teardown: ChildTeardown) -> Self {
        teardown.attach();
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .session
            .set_teardown(teardown);
        self
    }
    pub fn snapshot(&self) -> HistorySnapshot {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .session
            .snapshot()
    }
    pub fn fork_prefix(&self, len: usize) -> Result<ConversationView, String> {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .session
            .fork_prefix(len)
    }
    fn answer(&self, route: &str, wire: &str) -> Result<String, String> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match route {
            APPEND_ROUTE => {
                let value: Value = serde_json::from_str(wire).map_err(|e| e.to_string())?;
                let content = Content::raw_message(wire.as_bytes().to_vec())?;
                state.session.append(content)?;
                let chars = estimate(&value);
                state.estimates.push(chars);
                state.estimate_total = state.estimate_total.saturating_add(chars);
                Ok("{}".into())
            }
            STATS_ROUTE => Ok(json!({"chars":state.estimate_total, "tools": self.catalog.model_tools_wire(true).as_ref() != "[]"}).to_string()),
            READ_ROUTE => {
                let snapshot = state.session.snapshot();
                let values = snapshot.iter().map(|(_, c)| message(c)).collect::<Result<Vec<_>, _>>()?;
                Ok(json!({"messages": values}).to_string())
            }
            REPLACE_ROUTE => {
                let value: Value = serde_json::from_str(wire).map_err(|e| e.to_string())?;
                let lo = value.get("lo").and_then(Value::as_u64).and_then(|v| usize::try_from(v).ok()).ok_or("invalid range start")?;
                let hi = value.get("hi").and_then(Value::as_u64).and_then(|v| usize::try_from(v).ok()).ok_or("invalid range end")?;
                let summary = value.get("summary").ok_or("missing summary")?;
                let content = Content::raw_message(summary.to_string().into_bytes())?;
                state.session.replace_range(lo..hi, content)?;
                let removed: usize = state.estimates[lo..hi].iter().sum();
                let added = estimate(summary);
                state.estimates.splice(lo..hi, [added]);
                state.estimate_total = state.estimate_total.saturating_sub(removed).saturating_add(added);
                Ok("{}".into())
            }
            _ => Err("unknown reference route".into()),
        }
    }
}
impl HostDispatch for ReferenceHost {
    fn start(
        &self,
        request: SermoRequest,
        responses: ResponseSender,
        cancellation: Cancellation,
    ) -> Result<(), DispatchError> {
        let route = request.route.as_str();
        if !matches!(
            route,
            APPEND_ROUTE
                | STATS_ROUTE
                | READ_ROUTE
                | REPLACE_ROUTE
                | REFERENCE_COMPLETE_ROUTE
                | AUXILIARY_COMPLETE_ROUTE
        ) {
            return self.inner.start(request, responses, cancellation);
        }
        let Valor::Textus(wire) = request.opener else {
            return Err(DispatchError::new("reference_argument", "expected text"));
        };
        if route == REFERENCE_COMPLETE_ROUTE || route == AUXILIARY_COMPLETE_ROUTE {
            let value: Value = serde_json::from_str(&wire)
                .map_err(|e| DispatchError::new("reference_argument", e.to_string()))?;
            let model = value
                .get("model")
                .and_then(Value::as_str)
                .ok_or_else(|| DispatchError::new("reference_argument", "missing model"))?
                .to_owned();
            if model.len() > crate::hosted::completion::MAX_MODEL_BYTES {
                return Err(DispatchError::new("reference_argument", "model too long"));
            }
            let settings = GenerationSettings {
                model,
                max_tokens: value.get("max_tokens").and_then(Value::as_u64),
                tools_enabled: route == REFERENCE_COMPLETE_ROUTE
                    && value
                        .get("tools_enabled")
                        .and_then(Value::as_bool)
                        .unwrap_or(false),
            };
            let sender = responses.clone();
            let cancellation_subscription = cancellation.clone();
            let slot: Arc<Mutex<Option<CompletionCancellation>>> = Arc::new(Mutex::new(None));
            let weak_slot = Arc::downgrade(&slot);
            let abandon: Arc<dyn Fn() + Send + Sync> = Arc::new(move || {
                if let Some(slot) = weak_slot.upgrade() {
                    let cancel = slot
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                    if let Some(cancel) = cancel {
                        cancel.cancel();
                    }
                }
            });
            let reply_slot = Arc::clone(&slot);
            let reply_abandon = Arc::clone(&abandon);
            let state = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let snapshot = if route == AUXILIARY_COMPLETE_ROUTE {
                let mut view = state.session.empty_view();
                let messages = value
                    .get("messages")
                    .and_then(Value::as_array)
                    .ok_or_else(|| DispatchError::new("reference_argument", "missing messages"))?;
                for message in messages {
                    let content = Content::raw_message(message.to_string().into_bytes())
                        .map_err(|e| DispatchError::new("reference_argument", e))?;
                    view.append(content)
                        .map_err(|e| DispatchError::new("reference_argument", e))?;
                }
                view.snapshot()
            } else {
                state.session.snapshot()
            };
            let correlation = state
                .session
                .submit_snapshot_callback(snapshot, settings, move |settlement| {
                    let _subscription = reply_abandon;
                    reply_slot
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .take();
                    if cancellation.is_cancelled() {
                        drop(sender.cancel());
                        return;
                    }
                    match settlement {
                        Settlement::Completed(Ok(reply)) => match response_wire(reply) {
                            Ok(wire) => {
                                drop(sender.item(Valor::Textus(wire)));
                                drop(sender.done());
                            }
                            Err(error) => {
                                drop(sender.error(error));
                            }
                        },
                        Settlement::Completed(Err(error)) => {
                            drop(sender.error(error));
                        }
                        Settlement::Cancelled => {
                            drop(sender.cancel());
                        }
                    }
                })
                .map_err(|e| DispatchError::new("reference_submit", e))?;
            *slot
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) =
                Some(state.session.cancellation(correlation));
            let lease_abandon = Arc::clone(&abandon);
            let lease = responses.set_resource_lease("reference-completion", 0, move || {
                lease_abandon();
                Ok(())
            });
            if let Err(error) = lease {
                drop(state);
                abandon();
                return Err(error);
            }
            drop(state);
            cancellation_subscription.on_receive_abandoned(&abandon);
            let admitted = self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .session
                .admit_next();
            drop(responses);
            let Some(admitted) = admitted else {
                return Ok(());
            };
            if let Err(error) = (self.submit)(admitted.clone()) {
                admitted.finish(Err(error));
                admitted.confirm_backend_complete();
            }
            return Ok(());
        }
        match self.answer(route, &wire) {
            Ok(text) => {
                drop(responses.item(Valor::Textus(text)));
                drop(responses.done());
                Ok(())
            }
            Err(error) => Err(DispatchError::new("reference_history", error)),
        }
    }
}
