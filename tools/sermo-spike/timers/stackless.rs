// Only the task launcher and the timer host are ours. The awaited functions,
// including the Sermo call in Norma, are extracted unchanged from Faber output.
mod queue;
mod time {
    include!("../target/timers/sleep.rs");
}
include!("../target/timers/jobs.rs");
use faber::frame::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest};
use std::{
    cell::RefCell,
    future::Future,
    pin::Pin,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    task::{Context, Poll, Wake, Waker},
};
struct Timer;
struct Request {
    delay: u64,
    sender: ResponseSender,
    cancel: Cancellation,
}
thread_local! {
    static NEW:RefCell<Option<Request>>=const{RefCell::new(None)};
}
impl HostDispatch for Timer {
    fn start(
        &self,
        request: SermoRequest,
        sender: ResponseSender,
        cancel: Cancellation,
    ) -> Result<(), DispatchError> {
        assert_eq!(request.route, "tempus:dormiet");
        let faber::Valor::Numerus(ms) = request.opener else {
            panic!("invalid duration")
        };
        assert!(
            NEW.replace(Some(Request {
                delay: ms.try_into().unwrap(),
                sender,
                cancel
            }))
            .is_none()
        );
        Ok(())
    }
}
struct Signal(AtomicUsize);
impl Wake for Signal {
    fn wake(self: Arc<Self>) {
        self.0.fetch_add(1, Ordering::Relaxed);
    }
}
struct Stackless {
    id: usize,
    body: Pin<Box<dyn Future<Output = i64>>>,
    signal: Arc<Signal>,
    timer: Option<Request>,
}
impl queue::Job for Stackless {
    fn new(id: usize, ms: u64) -> Self {
        Self {
            id,
            body: Box::pin(job(id as i64, ms as i64)),
            signal: Arc::new(Signal(AtomicUsize::new(0))),
            timer: None,
        }
    }
    fn step(&mut self) -> Option<u64> {
        if let Some(ticket) = self.timer.take() {
            assert!(!ticket.cancel.is_cancelled());
            assert_eq!(self.signal.0.load(Ordering::Relaxed), 0);
            ticket.sender.done().unwrap();
            // Check the actual Sermo awaiter was woken before polling again.
            assert_eq!(self.signal.0.swap(0, Ordering::Relaxed), 1);
        }
        let waker = Waker::from(self.signal.clone());
        match self.body.as_mut().poll(&mut Context::from_waker(&waker)) {
            Poll::Pending => {
                let req = NEW.take().expect("await without a timer");
                let delay = req.delay;
                self.timer = Some(req);
                Some(delay)
            }
            Poll::Ready(v) => {
                assert_eq!(v, self.id as i64 * 9 + 32);
                assert!(NEW.take().is_none());
                None
            }
        }
    }
}
fn main() {
    let args: Vec<_> = std::env::args().collect();
    faber::frame::install_host_dispatch(Arc::new(Timer)).unwrap();
    queue::drive::<Stackless>(
        args[1].parse().unwrap(),
        args[2].parse().unwrap(),
        args[3].parse().unwrap(),
    );
}

#[test]
fn cancelling_one_waiter_does_not_wake_its_neighbor() {
    use queue::Job;
    faber::frame::install_host_dispatch(Arc::new(Timer)).unwrap();
    for phase in 1..=2 {
        let mut cancelled = Stackless::new(0, 100);
        let mut other = Stackless::new(1, 1);
        assert_eq!(cancelled.step(), Some(100));
        assert_eq!(other.step(), Some(1));
        if phase == 2 {
            assert_eq!(cancelled.step(), Some(1));
        }
        let outstanding = cancelled.timer.take().unwrap();
        assert!(!outstanding.cancel.is_cancelled());
        drop(cancelled);
        assert!(outstanding.cancel.is_cancelled());
        assert!(outstanding.sender.item(faber::Valor::Numerus(99)).is_err());
        assert_eq!(other.signal.0.load(Ordering::Relaxed), 0);
        assert_eq!(other.step(), Some(1));
        assert_eq!(other.step(), None);
    }
}
