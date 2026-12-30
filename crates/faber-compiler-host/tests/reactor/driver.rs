//! One owner polls generated futures. A route may complete on any thread.
//! Queue only wakeups, never scan the suspended population.
use faber::frame::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest};
use faber::{FaberZero, Valor};
use faber_compiler_host::hosted::driver::{HostedDriver, SessionHandle, SessionPoll};
use faber_compiler_host::hosted::{COMPLETE_ROUTE, HostedSession};
use faber_compiler_host::{
    INBOX_DRAIN_ROUTE, INBOX_WAIT_ROUTE, TASKS_SUBMIT_ROUTE, TOOLS_LIST_ROUTE,
};
use faber_gen_agent::{agent, config::Config};
use std::collections::HashMap;
use std::sync::{Arc, mpsc};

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
    Poll,
    Post(Ticket, String),
    Batch(Ticket, String),
    Wait(Ticket),
}
struct Host {
    id: usize,
    events: mpsc::Sender<Event>,
    catalog: Arc<str>,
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
pub struct Driver {
    tx: mpsc::Sender<Event>,
    pub events: mpsc::Receiver<Event>,
    sessions: HashMap<usize, SessionHandle>,
    ids: HashMap<SessionHandle, usize>,
    driver: HostedDriver,
    pub polls: usize,
    pub peak: usize,
    pub frame_bytes: usize,
}
impl Driver {
    pub fn new() -> Self {
        let (tx, events) = mpsc::channel();
        let wake_tx = tx.clone();
        let driver = HostedDriver::new(200_000, move || {
            drop(wake_tx.send(Event::Poll));
        });
        Self {
            tx,
            events,
            sessions: HashMap::new(),
            ids: HashMap::new(),
            driver,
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
            catalog,
        });
        let body = agent::run(cfg);
        self.frame_bytes = std::mem::size_of_val(&body);
        let handle = self.driver.admit(HostedSession::new(host, body)).unwrap();
        assert!(self.sessions.insert(id, handle).is_none());
        assert!(self.ids.insert(handle, id).is_none());
        self.peak = self.peak.max(self.sessions.len());
    }
    pub fn cancel(&mut self, ticket: Ticket) {
        let handle = self.sessions.remove(&ticket.session).unwrap();
        self.ids.remove(&handle);
        assert!(self.driver.cancel(handle));
        assert!(ticket.cancellation.is_cancelled());
        assert!(ticket.sender.item(Valor::Textus("late".into())).is_err());
    }
    pub fn step(&mut self) -> Option<usize> {
        self.polls += 1;
        let (handle, SessionPoll::Complete(outcome)) = self.driver.poll_next()? else {
            return None;
        };
        let id = self.ids.remove(&handle).unwrap();
        assert_eq!(outcome.result, Ok(0), "session {id}");
        assert_eq!(outcome.stdout.trim(), format!("done-{id}"));
        assert!(outcome.stderr.is_empty());
        self.sessions.remove(&id);
        Some(id)
    }
    pub fn len(&self) -> usize {
        self.sessions.len()
    }
}
