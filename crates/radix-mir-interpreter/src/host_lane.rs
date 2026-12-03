//! Sequential scheduling primitive for synchronous host lane launches.
//!
//! Argument evaluation and alias management belong to the caller. This primitive only
//! schedules the already-evaluated signed extent and stops at the first body failure.

// The launch dispatch is not connected until capture aliasing is implemented.
#[allow(dead_code)]
pub(crate) fn for_each_host_lane<E>(
    extent: i64,
    mut body: impl FnMut(i64) -> Result<(), E>,
) -> Result<(), E> {
    for lane in 0..extent {
        body(lane)?;
    }
    Ok(())
}
