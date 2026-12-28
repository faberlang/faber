//! Fixture-specific stackless producer. Only the scalar sequence route is admitted.
//! Negative internal producer IDs separate this table from the ordinary fiber table.
use std::cell::RefCell;
#[allow(unused_parens, non_snake_case)]
mod generated {
    include!("answer.rs");
    pub(super) fn sequence(id: i64) -> faber::Gen<'static, i64> {
        __answer_0__faber_lazy(id)
    }
}
type Cursor = faber::Gen<'static, i64>;
struct State {
    streams: Vec<Option<(Cursor, bool)>>,
    live: usize,
    parked: usize,
    high: usize,
    yields: usize,
}
thread_local! {
    static STATE:RefCell<State>=const{RefCell::new(State{streams:Vec::new(),live:0,parked:0,high:0,yields:0})};
}

pub(crate) fn register(id: i64) -> i64 {
    STATE.with_borrow_mut(|s| {
        s.streams.push(Some((generated::sequence(id), false)));
        s.live += 1;
        -(s.streams.len() as i64)
    })
}

fn take(handle: i64) -> Option<(Cursor, bool)> {
    STATE.with_borrow_mut(|s| {
        let index = handle.checked_neg()?.checked_sub(1)? as usize;
        let pair = s.streams.get_mut(index)?.take()?;
        if pair.1 {
            s.parked -= 1;
        }
        s.live -= 1;
        Some(pair)
    })
}
pub(super) fn next(handle: i64) -> Option<i64> {
    let (stream, _) = take(handle)?;
    let value = stream.try_next().unwrap()?;
    STATE.with_borrow_mut(|s| {
        s.streams[(-handle - 1) as usize] = Some((stream, true));
        s.live += 1;
        s.parked += 1;
        s.high = s.high.max(s.parked);
        s.yields += 1;
    });
    Some(value)
}
pub(super) fn finish(handle: i64) {
    drop(take(handle));
}
pub(super) fn reset() {
    STATE.with_borrow_mut(|s| {
        if !s.streams.is_empty() {
            eprintln!(
                "stackless_handles={} peak_parked={} yielded={} pending_at_reset={}",
                s.streams.len(),
                s.high,
                s.yields,
                s.live
            );
            assert_eq!((s.live, s.parked), (0, 0));
        }
    });
}
