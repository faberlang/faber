//! A generated agent can share an executor thread with other sessions. Scope
//! the dispatch and capture to one poll, including cleanup on cancellation.
pub use faber::frame::HostDispatch;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

/// Default leaf dispatch for hosted sessions.
#[must_use]
pub fn leaf_dispatch() -> Arc<dyn HostDispatch> {
    Arc::new(faber::leaf::LeafDispatch)
}

/// Sermo route carrying an OpenAI-compatible request and returning the
/// response JSON as text. The embedding host owns credentials and transport.
pub const COMPLETE_ROUTE: &str = "faber:agent/complete";

/// A caller-driven agent run. The caller supplies a wake-aware executor and
/// a host that can retain response senders for asynchronous operations.
/// Dropping the session drops its future and cancels pending Sermo receives.
pub struct HostedSession {
    scope: Scope,
    body: Option<Pin<Box<dyn Future<Output = Result<i64, String>>>>>,
}

/// Result and private console output of one completed session.
#[derive(Debug)]
pub struct SessionOutput {
    pub result: Result<i64, String>,
    pub stdout: String,
    pub stderr: String,
}

struct Scope {
    dispatch: Arc<dyn HostDispatch>,
    stdout: Arc<Mutex<String>>,
    stderr: Arc<Mutex<String>>,
}

impl Scope {
    fn enter<T>(&self, f: impl FnOnce() -> T) -> T {
        faber::stdout::with_thread_capture(self.stdout.clone(), self.stderr.clone(), || {
            faber::with_thread_host_dispatch(self.dispatch.clone(), f)
        })
    }
}

impl HostedSession {
    /// Pass the future returned by the generated agent's `agent::run` with
    /// `Config.hosted` set. No global dispatch is installed.
    pub fn new(
        dispatch: Arc<dyn HostDispatch>,
        body: impl Future<Output = Result<i64, String>> + 'static,
    ) -> Self {
        Self {
            scope: Scope {
                dispatch,
                stdout: Arc::default(),
                stderr: Arc::default(),
            },
            body: Some(Box::pin(body)),
        }
    }
}

fn take(buffer: &Mutex<String>) -> String {
    std::mem::take(
        &mut *buffer
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner),
    )
}

impl Future for HostedSession {
    type Output = SessionOutput;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let Self { scope, body } = self.get_mut();
        let Some(future) = body.as_mut() else {
            return Poll::Pending;
        };
        let result = std::task::ready!(scope.enter(|| future.as_mut().poll(cx)));
        scope.enter(|| drop(body.take()));
        Poll::Ready(SessionOutput {
            result,
            stdout: take(&scope.stdout),
            stderr: take(&scope.stderr),
        })
    }
}

impl Drop for HostedSession {
    fn drop(&mut self) {
        if let Some(body) = self.body.take() {
            self.scope.enter(|| drop(body));
        }
    }
}

pub mod children;
pub mod completion;
pub mod conversation;

pub mod driver;
pub mod http_completion;
pub mod mixed_wait;
pub mod plugins;
pub mod reference;
