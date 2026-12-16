//! [`BufferPool`] laws: exact-length reuse, largest-first eviction under
//! budget pressure, and counter bookkeeping.

use super::BufferPool;
use crate::error::HostError;

#[test]
fn take_returns_the_parked_buffer_of_exactly_that_length() {
    let mut pool = BufferPool::default();
    pool.park(8, "first-8");
    pool.park(8, "second-8");
    pool.park(16, "the-16");
    assert_eq!(pool.take(8).as_deref(), Some("second-8"));
    assert_eq!(pool.take(8).as_deref(), Some("first-8"));
    assert_eq!(
        pool.take(8),
        None,
        "a length nothing is parked for is not served"
    );
    assert_eq!(pool.take(16).as_deref(), Some("the-16"));
    assert_eq!(pool.take(16), None);
    assert_eq!(pool.parked_buffers(), 0);
    assert_eq!(pool.parked_bytes(), 0);
    assert_eq!(pool.hits(), 3);
}

#[test]
fn evict_for_releases_nothing_while_the_demand_fits_the_budget() {
    let mut pool = BufferPool::default();
    pool.park(8, "the-8");
    pool.park(16, "the-16");
    let mut released = Vec::new();
    pool.evict_for(8, 32, &mut |len, payload| {
        released.push((len, payload));
        Ok(())
    })
    .expect("no eviction needed");
    assert!(released.is_empty());
    assert_eq!(pool.parked_bytes(), 24);
    // The invariant the adapters rely on: parked bytes count as held.
    assert_eq!(pool.parked_buffers(), 2);
}

#[test]
fn evict_for_releases_largest_first_until_the_demand_fits() {
    let mut pool = BufferPool::default();
    pool.park(8, "the-8");
    pool.park(16, "the-16");
    pool.park(32, "the-32");
    let mut released = Vec::new();
    // Live bytes plus the incoming allocation demand 28 bytes against a
    // 60-byte budget with 56 bytes parked: the 32-byte buffer alone brings
    // the held total back under it.
    pool.evict_for(28, 60, &mut |len, payload| {
        released.push((len, payload));
        Ok(())
    })
    .expect("eviction succeeds");
    assert_eq!(released.len(), 1);
    assert_eq!(released[0], (32, "the-32"));
    assert_eq!(pool.parked_bytes(), 24);
    // Eviction is a real driver release, so it is the adapter's release
    // counter that moves, never the pool's hit counter.
    assert_eq!(pool.hits(), 0);
}

#[test]
fn evict_for_empties_the_pool_when_the_demand_needs_it_all() {
    let mut pool = BufferPool::default();
    pool.park(8, "the-8");
    pool.park(16, "the-16");
    let mut released = Vec::new();
    pool.evict_for(u64::MAX / 2, 64, &mut |len, payload| {
        released.push((len, payload));
        Ok(())
    })
    .expect("eviction drains the pool without failing");
    assert_eq!(released.len(), 2);
    assert_eq!(pool.parked_buffers(), 0);
    assert_eq!(pool.parked_bytes(), 0);
}

#[test]
fn evict_for_handles_totals_that_exceed_the_integer_range() {
    let mut pool = BufferPool::default();
    pool.park(8, "the-8");
    let mut released = Vec::new();
    pool.evict_for(u64::MAX, u64::MAX, &mut |len, payload| {
        released.push((len, payload));
        Ok(())
    })
    .expect("parked bytes cannot fit alongside the demand");
    assert_eq!(released, vec![(8, "the-8")]);
    assert_eq!(pool.parked_bytes(), 0);
    assert_eq!(pool.parked_buffers(), 0);
}

#[test]
fn evict_for_propagates_the_first_release_failure() {
    let mut pool = BufferPool::default();
    pool.park(16, "the-16");
    pool.park(8, "the-8");
    let mut calls = 0;
    let error = pool
        .evict_for(u64::MAX / 2, 64, &mut |_len, _payload| {
            calls += 1;
            if calls == 1 {
                return Err(HostError::internal("release refused").with_arg("probe", "release"));
            }
            Ok(())
        })
        .expect_err("the first release failure surfaces");
    // The propagated error is the one this mock raised, identified by its
    // code and named facts rather than message prose.
    assert_eq!(error.code, "E_INTERNAL");
    assert!(error.has_arg("probe", "release"));
    assert_eq!(calls, 1);
    assert_eq!(
        pool.parked_bytes(),
        8,
        "the failed buffer is out of the pool"
    );
}
