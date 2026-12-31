#[cfg(unix)]
use super::tests::{field_i64, field_str};
#[cfg(unix)]
use crate::{Arg, LeafErrorKind, Reply, TEST_LOCK, serve};
#[cfg(unix)]
use std::time::{Duration, Instant};

#[cfg(unix)]
fn call(route: &str, args: &[Arg]) -> Reply {
    serve(route, args).unwrap().unwrap()
}

#[cfg(unix)]
fn start(id: i64, accepting: bool) -> (i64, String) {
    let Reply::Int(handle) = call(
        "faber:mesh/start_node",
        &[
            Arg::Int(id),
            Arg::Str("tcp://127.0.0.1:0".into()),
            Arg::Nil,
            Arg::Nil,
            Arg::Nil,
            Arg::Bool(accepting),
        ],
    ) else {
        panic!("expected handle")
    };
    let Reply::Str(addr) = call("faber:mesh/addr", &[Arg::Int(handle)]) else {
        panic!("expected address")
    };
    (handle, addr)
}

#[cfg(unix)]
fn set(handle: i64, endpoints: Arg) -> Reply {
    call("faber:mesh/set_endpoints", &[Arg::Int(handle), endpoints])
}

#[cfg(unix)]
fn rows(handle: i64) -> Vec<Reply> {
    let Reply::List(rows) = call("faber:mesh/endpoints", &[Arg::Int(handle)]) else {
        panic!("expected endpoints")
    };
    rows
}

#[cfg(unix)]
fn wait_for(handle: i64, predicate: impl Fn(&[Reply]) -> bool) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let current = rows(handle);
        if predicate(&current) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "endpoint convergence timed out: {current:?}"
        );
        std::thread::sleep(Duration::from_millis(15));
    }
}

#[cfg(unix)]
fn has(rows: &[Reply], id: i64, endpoint: &str, hops: i64, next: i64) -> bool {
    rows.iter().any(|row| {
        field_i64(row, "node_id") == Some(id)
            && field_str(row, "endpoint") == Some(endpoint)
            && field_i64(row, "hops") == Some(hops)
            && field_i64(row, "next_hop") == Some(next)
    })
}

#[cfg(unix)]
fn link(handle: i64, peer: i64, addr: &str) {
    assert_eq!(
        call(
            "faber:mesh/add_link",
            &[Arg::Int(handle), Arg::Int(peer), Arg::Str(addr.into())]
        ),
        Reply::Bool(true)
    );
}

#[cfg(unix)]
#[test]
fn endpoint_discovery_late_join_and_explicit_direct_link() {
    let _guard = TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    crate::mesh::reset_handles();
    let (relay, relay_addr) = start(3, true);
    let (worker, worker_addr) = start(2, true);
    assert_eq!(rows(worker), Vec::<Reply>::new());
    assert_eq!(
        set(
            worker,
            Arg::Strs(vec![worker_addr.clone(), worker_addr.clone()])
        ),
        Reply::Bool(true)
    );
    assert_eq!(
        set(worker, Arg::List(vec![Arg::Str(worker_addr.clone())])),
        Reply::Bool(false)
    );
    assert_eq!(rows(worker), Vec::<Reply>::new());
    link(worker, 3, &relay_addr);
    wait_for(relay, |rs| has(rs, 2, &worker_addr, 1, 2));
    let (caller, caller_addr) = start(1, true);
    assert_eq!(rows(caller), Vec::<Reply>::new());
    assert_eq!(
        set(caller, Arg::Strs(vec![caller_addr.clone()])),
        Reply::Bool(true)
    );
    link(caller, 3, &relay_addr);
    wait_for(caller, |rs| has(rs, 2, &worker_addr, 2, 3));
    assert!(
        rows(caller)
            .iter()
            .all(|row| field_i64(row, "node_id") != Some(1))
    );
    let learned = rows(caller)
        .into_iter()
        .find(|row| field_i64(row, "node_id") == Some(2))
        .unwrap();
    let learned_addr = field_str(&learned, "endpoint").unwrap().to_owned();
    link(caller, 2, &learned_addr);
    wait_for(caller, |rs| has(rs, 2, &worker_addr, 1, 2));
    call("faber:mesh/drop_link", &[Arg::Int(caller), Arg::Int(2)]);
    wait_for(caller, |rs| has(rs, 2, &worker_addr, 2, 3));

    let alternate = "tcp://127.0.0.1:12345";
    assert_eq!(
        set(worker, Arg::List(vec![Arg::Str(alternate.into())])),
        Reply::Bool(true)
    );
    wait_for(caller, |rs| {
        has(rs, 2, alternate, 2, 3) && !has(rs, 2, &worker_addr, 2, 3)
    });
    for bad in [
        Arg::List(vec![Arg::Str(worker_addr.clone()), Arg::Int(1)]),
        Arg::Strs(vec!["tcp://0.0.0.0:0".into()]),
        Arg::Strs(vec![worker_addr.clone(); 17]),
    ] {
        let err = serve("faber:mesh/set_endpoints", &[Arg::Int(worker), bad])
            .unwrap()
            .unwrap_err();
        assert_eq!(err.kind(), LeafErrorKind::InvalidArgument);
    }
    assert!(has(&rows(caller), 2, alternate, 2, 3));
    assert_eq!(set(worker, Arg::List(vec![])), Reply::Bool(true));
    wait_for(caller, |rs| {
        rs.iter().all(|row| field_i64(row, "node_id") != Some(2))
    });
    assert_eq!(set(worker, Arg::Strs(vec![])), Reply::Bool(false));
    assert_eq!(
        set(worker, Arg::Strs(vec![worker_addr.clone()])),
        Reply::Bool(true)
    );
    wait_for(caller, |rs| has(rs, 2, &worker_addr, 2, 3));
    call("faber:mesh/drop_link", &[Arg::Int(worker), Arg::Int(3)]);
    call("faber:mesh/drop_link", &[Arg::Int(relay), Arg::Int(2)]);
    wait_for(caller, |rs| {
        rs.iter().all(|row| field_i64(row, "node_id") != Some(2))
    });
    crate::mesh::reset_handles();
}
