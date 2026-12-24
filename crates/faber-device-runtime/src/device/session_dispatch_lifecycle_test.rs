//! Repeated cleanup on the software Metal driver, without physical device execution.
use super::*;

#[test]
fn repeated_flush_cleanup_observes_retained_growth_and_teardown() {
    let captured = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let dispatcher = scalar_bound_dispatcher(captured.clone());
    let weak = Rc::downgrade(&dispatcher);
    let hook: ResidencyHook = dispatcher.clone();
    let mut warm = None;
    for cycle in 0..100 {
        {
            let mut args = [host_tensor([1.0; 4]), Value::Int(3), host_tensor([2.0; 4])];
            hook.borrow_mut().set_call_ordinal(Some(cycle));
            hook.borrow_mut()
                .dispatch(KA, &mut args, Span::default())
                .expect("dispatch");
            assert_eq!(dispatcher.borrow().call_by_launch.len(), 1);
            hook.borrow_mut().flush().expect("flush");
        }
        dispatcher.borrow_mut().sweep();
        let d = dispatcher.borrow();
        let stats = d.runtime_stats();
        assert!(d.call_by_launch.is_empty());
        assert_eq!(stats.live_buffers, 0);
        assert_eq!(stats.allocated_bytes, 0);
        let snapshot = (
            stats.peak_allocated_bytes,
            d.peak_host_transfer_staging_bytes,
        );
        if cycle == 0 {
            warm = Some(snapshot);
        }
        assert_eq!(
            Some(snapshot),
            warm,
            "peak bytes should plateau after warm-up"
        );
    }
    // A refused upload must not retain its freshly allocated device buffer.
    let data = DenseCell::new(DenseStorage::Values(vec![Value::Int(0)]));
    assert!(
        dispatcher
            .borrow_mut()
            .alloc_and_upload(
                4,
                &Layout::replica(),
                ElementKind::record(4),
                &data,
                Span::default()
            )
            .is_err()
    );
    assert_eq!(dispatcher.borrow().runtime_stats().allocated_bytes, 0);
    // The receipt intentionally retains one launch record per call; it is not a
    // leaked tensor owner or a bounded cache. The capture is test-owned too.
    assert_eq!(dispatcher.borrow().launch_log.len(), 100);
    assert_eq!(captured.lock().unwrap().len(), 100);
    dispatcher.borrow_mut().finish().expect("teardown");
    let d = dispatcher.borrow();
    let stats = d.runtime_stats();
    assert_eq!(
        (
            stats.live_buffers,
            stats.allocated_bytes,
            d.live_handle_count()
        ),
        (0, 0, 0)
    );
    assert!(d.call_by_launch.is_empty());
    eprintln!(
        "fake Metal: warm/peak device and host staging bytes {:?}; teardown live bytes {}; retained call tags {}; launch log entries {}; captured launches {}. Host total live/peak bytes and backend cached capacity are not observed",
        warm.unwrap(),
        stats.allocated_bytes,
        d.call_by_launch.len(),
        d.launch_log.len(),
        captured.lock().unwrap().len()
    );
    drop(d);
    drop(hook);
    drop(dispatcher);
    assert!(
        weak.upgrade().is_none(),
        "no unreachable dispatcher owner remains"
    );
}
