//! One owner polls generated futures. A route may complete on any thread.
//! Queue only wakeups, never scan the suspended population.
use faber::frame::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest};
use faber::{FaberZero, Valor};
use faber_compiler_host::hosted::{COMPLETE_ROUTE, HostedSession};
use faber_compiler_host::{
    INBOX_DRAIN_ROUTE, INBOX_WAIT_ROUTE, TASKS_SUBMIT_ROUTE, TOOLS_LIST_ROUTE,
};
use faber_gen_agent::{agent, config::Config};
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, mpsc};
use std::task::{Context, Poll, Wake, Waker};

pub struct Ticket {
    pub session: usize,
    pub sender: ResponseSender,
    pub cancellation: Cancellation,
}
impl Ticket {
    pub fn reply(self, text: String) {
        self.sender.item(Valor::Textus(text)).unwrap();
        self.sender.done().unwrap();
    }
}
pub enum Event {
    Poll(usize),
    Post(Ticket, String),
    Batch(Ticket, String),
    Wait(Ticket),
}
struct Host {
    id: usize,
    events: mpsc::Sender<Event>,
    queued: AtomicBool,
    catalog: Arc<str>,
}
impl Wake for Host {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }
    fn wake_by_ref(self: &Arc<Self>) {
        if !self.queued.swap(true, Ordering::AcqRel) {
            drop(self.events.send(Event::Poll(self.id)));
        }
    }
}
impl HostDispatch for Host {
    fn start(
        &self,
        request: SermoRequest,
        sender: ResponseSender,
        cancellation: Cancellation,
    ) -> Result<(), DispatchError> {
        let ticket = Ticket {
            session: self.id,
            sender,
            cancellation,
        };
        let Valor::Textus(wire) = request.opener else {
            panic!("unexpected opener on {}", request.route)
        };
        let event = match request.route.as_str() {
            TOOLS_LIST_ROUTE => return Ok(ticket.reply(self.catalog.to_string())),
            INBOX_DRAIN_ROUTE => {
                return Ok(
                    ticket.reply(r#"{"messages":[],"pending_notify":0,"cancelled":false}"#.into())
                );
            }
            INBOX_WAIT_ROUTE => Event::Wait(ticket),
            TASKS_SUBMIT_ROUTE => Event::Batch(ticket, wire),
            COMPLETE_ROUTE => Event::Post(ticket, wire),
            other => panic!("unexpected route {other}"),
        };
        self.events.send(event).unwrap();
        Ok(())
    }
}
struct Session {
    host: Arc<Host>,
    body: HostedSession,
}
pub struct Driver {
    tx: mpsc::Sender<Event>,
    pub events: mpsc::Receiver<Event>,
    sessions: HashMap<usize, Session>,
    pub polls: usize,
    pub peak: usize,
    pub frame_bytes: usize,
}
impl Driver {
    pub fn new() -> Self {
        let (tx, events) = mpsc::channel();
        Self {
            tx,
            events,
            sessions: HashMap::new(),
            polls: 0,
            peak: 0,
            frame_bytes: 0,
        }
    }
    pub fn start(&mut self, id: usize, catalog: Arc<str>) {
        // Explicit test configuration. Never load ambient credentials or a real gateway.
        let cfg = Config {
            hosted: true,
            prompt: format!("work-{id}"),
            model: id.to_string(),
            max_steps: 6,
            max_tool_output: 2048,
            enable_tools: true,
            read_only: true,
            final_synthesis: true,
            ..Config::faber_zero()
        };
        let host = Arc::new(Host {
            id,
            events: self.tx.clone(),
            queued: AtomicBool::new(false),
            catalog,
        });
        host.wake_by_ref();
        let body = agent::run(cfg);
        self.frame_bytes = std::mem::size_of_val(&body);
        let session = Session {
            body: HostedSession::new(host.clone(), body),
            host,
        };
        assert!(self.sessions.insert(id, session).is_none());
        self.peak = self.peak.max(self.sessions.len());
    }
    pub fn cancel(&mut self, ticket: Ticket) {
        let session = self.sessions.remove(&ticket.session).unwrap();
        drop(session);
        assert!(ticket.cancellation.is_cancelled());
        assert!(ticket.sender.item(Valor::Textus("late".into())).is_err());
    }
    pub fn step(&mut self, id: usize) -> bool {
        let Some(session) = self.sessions.get_mut(&id) else {
            return false;
        };
        self.polls += 1;
        session.host.queued.store(false, Ordering::Release);
        let waker = Waker::from(session.host.clone());
        let Poll::Ready(outcome) =
            Pin::new(&mut session.body).poll(&mut Context::from_waker(&waker))
        else {
            return false;
        };
        assert_eq!(outcome.result, Ok(0), "session {id}");
        assert_eq!(outcome.stdout.trim(), format!("done-{id}"));
        assert!(outcome.stderr.is_empty());
        self.sessions.remove(&id);
        true
    }
    pub fn len(&self) -> usize {
        self.sessions.len()
    }
}
