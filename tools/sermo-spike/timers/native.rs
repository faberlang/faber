// The CLIF program reads its arguments once before the first await.
// The fixture only calls the sleep route from time.sleep_async.
use crate::{Arena, Incipit, producer};
use std::cell::Cell;
#[path = "timer_queue.rs"]
mod queue;
thread_local! {
    static ROOT: Cell<*const Arena>=const{Cell::new(std::ptr::null())};
    static ENTRY: Cell<Option<Incipit>>=const{Cell::new(None)};
}
struct Env {
    id: usize,
    ms: u64,
}
struct Native {
    handle: i64,
    _env: Box<Env>,
}
unsafe extern "C" fn invoke(env: *mut std::ffi::c_void) -> i64 {
    let e = unsafe { &*env.cast::<Env>() };
    faber_leaf::process::install_argv(vec![e.id.to_string(), e.ms.to_string()]);
    unsafe { ENTRY.get().unwrap()(ROOT.get().cast()) }.into()
}
impl queue::Job for Native {
    fn new(id: usize, ms: u64) -> Self {
        let mut env = Box::new(Env { id, ms });
        // The heap allocation remains alive through every suspension.
        let handle = unsafe {
            producer::__faber_clif_v1_producer_start(
                ROOT.get(),
                Some(invoke),
                std::ptr::from_mut(&mut *env).cast(),
            )
        };
        assert!(handle > 0);
        Self { handle, _env: env }
    }
    fn step(&mut self) -> Option<u64> {
        let mut value = 0;
        match unsafe {
            producer::__faber_clif_v1_producer_next(ROOT.get(), self.handle, &mut value)
        } {
            0 => None,
            1 => Some(value.try_into().unwrap()),
            other => panic!("task status {other}, payload {value}"),
        }
    }
}
pub(super) fn execute(args: Vec<String>, entry: Incipit) -> i32 {
    let n = args[0].parse().unwrap();
    let window = args[1].parse().unwrap();
    let delay = args[2].parse().unwrap();
    unsafe {
        crate::with_run_arena(vec![], |root| {
            ROOT.set(root.cast());
            ENTRY.set(Some(entry));
            queue::drive::<Native>(n, window, delay);
            ENTRY.set(None);
            ROOT.set(std::ptr::null());
        })
    };
    0
}
