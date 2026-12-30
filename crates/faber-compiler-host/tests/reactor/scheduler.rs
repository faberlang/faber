use faber::frame::{Cancellation, DispatchError, HostDispatch, ResponseSender, SermoRequest};
use faber_compiler_host::hosted::HostedSession;
use faber_compiler_host::hosted::driver::{
    AdmissionError, HostedDriver, SessionHandle, SessionPoll,
};
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, mpsc};
use std::task::{Context, Poll, Waker};
use std::time::Duration;

struct NoDispatch;
impl HostDispatch for NoDispatch {
    fn start(
        &self,
        _: SermoRequest,
        _: ResponseSender,
        _: Cancellation,
    ) -> Result<(), DispatchError> {
        panic!("unexpected dispatch")
    }
}
struct Probe {
    saved: Arc<Mutex<Option<Waker>>>,
    self_wake: bool,
}
impl Future for Probe {
    type Output = Result<i64, String>;
    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        *self.saved.lock().unwrap() = Some(cx.waker().clone());
        if self.self_wake {
            cx.waker().wake_by_ref();
        }
        Poll::Pending
    }
}
fn probe(saved: Arc<Mutex<Option<Waker>>>, self_wake: bool) -> HostedSession {
    HostedSession::new(Arc::new(NoDispatch), Probe { saved, self_wake })
}
fn tick(
    rx: &mpsc::Receiver<()>,
    driver: &mut HostedDriver,
) -> Option<(SessionHandle, SessionPoll)> {
    rx.recv_timeout(Duration::from_secs(2))
        .expect("missing ready poke");
    driver.poll_next()
}
pub fn exercise() {
    assert_eq!(std::mem::size_of::<SessionHandle>(), 4);
    let (tx, rx) = mpsc::channel();
    let mut driver = HostedDriver::new(2, move || {
        tx.send(()).unwrap();
    });
    let saved = Arc::new(Mutex::new(None));
    let first = driver.admit(probe(saved.clone(), false)).unwrap();
    let busy = driver
        .admit(probe(Arc::new(Mutex::new(None)), true))
        .unwrap();
    assert!(matches!(
        driver.admit(probe(Arc::new(Mutex::new(None)), false)),
        Err(AdmissionError::Capacity)
    ));
    assert!(matches!(tick(&rx, &mut driver), Some((h, SessionPoll::Pending)) if h == first));
    assert!(matches!(tick(&rx, &mut driver), Some((h, SessionPoll::Pending)) if h == busy));
    let wake = saved.lock().unwrap().clone().unwrap();
    std::thread::scope(|scope| {
        for _ in 0..8 {
            let wake = wake.clone();
            scope.spawn(move || {
                for _ in 0..100 {
                    wake.wake_by_ref();
                }
            });
        }
    });
    assert!(matches!(tick(&rx, &mut driver), Some((h, SessionPoll::Pending)) if h == busy));
    assert!(matches!(tick(&rx, &mut driver), Some((h, SessionPoll::Pending)) if h == first));
    assert!(driver.cancel(busy));
    assert!(driver.cancel(first));
    wake.wake_by_ref();
    assert!(tick(&rx, &mut driver).is_none());
    assert!(rx.try_recv().is_err());
    // Repeated admissions and cancellations leave just one coalesced poke,
    // even when old wakers are retained and invoked after cancellation.
    let mut retained = Vec::new();
    for _ in 0..1000 {
        let saved = Arc::new(Mutex::new(None));
        let h = driver.admit(probe(saved.clone(), false)).unwrap();
        if retained.is_empty() {
            assert!(matches!(
                tick(&rx, &mut driver),
                Some((_, SessionPoll::Pending))
            ));
            retained.push(saved.lock().unwrap().clone().unwrap());
        }
        assert!(driver.cancel(h));
        for waker in &retained {
            waker.wake_by_ref();
        }
    }
    assert!(tick(&rx, &mut driver).is_none());
    assert!(rx.try_recv().is_err());
    assert!(driver.is_empty());
    let fault = driver
        .admit(HostedSession::new(Arc::new(NoDispatch), async {
            Err("fault".into())
        }))
        .unwrap();
    assert_ne!(fault, first);
    match tick(&rx, &mut driver) {
        Some((h, SessionPoll::Complete(out))) => {
            assert_eq!(h, fault);
            assert_eq!(out.result, Err("fault".into()));
        }
        _ => panic!("fault did not complete"),
    }
    assert!(driver.is_empty());
}
