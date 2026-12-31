use super::*;
use crate::value::Value;
use radix_mir_core::MirFunctionId;
use std::cell::RefCell;
use std::rc::Rc;

#[derive(Default)]
struct RecordingDispatcher {
    downloads: Vec<ElementRange>,
}

impl KernelDispatcher for RecordingDispatcher {
    fn dispatch(
        &mut self,
        _function: MirFunctionId,
        _args: &mut [Value],
        _span: Span,
    ) -> Result<Option<Value>, RunnerError> {
        Ok(None)
    }

    fn make_host_current(
        &mut self,
        _token: DeviceToken,
        range: ElementRange,
    ) -> Result<(), RunnerError> {
        self.downloads.push(range);
        Ok(())
    }
}

fn new_slot() -> (ResidencySlot, Rc<RefCell<RecordingDispatcher>>) {
    let dispatcher = Rc::new(RefCell::new(RecordingDispatcher::default()));
    let hook: ResidencyHook = dispatcher.clone();
    let slot = ResidencySlot::default();
    slot.mark(DeviceToken(1), hook, false);
    (slot, dispatcher)
}

#[test]
fn sparse_and_two_element_neighbor_reads_stay_exact() {
    let (slot, dispatcher) = new_slot();
    assert!(slot.ensure_host_element(2, 1024));
    assert!(slot.ensure_host_element(3, 1024));
    assert!(slot.ensure_host_element(500, 1024));
    assert!(slot.ensure_host_element(100, 1024));
    assert_eq!(
        dispatcher.borrow().downloads,
        vec![2..3, 3..4, 500..501, 100..101]
    );
}

#[test]
fn sequential_scan_coalesces_into_growing_chunks() {
    let len = 524_288;
    let (slot, dispatcher) = new_slot();
    for index in 0..len {
        assert!(slot.ensure_host_element(index, len));
    }
    let downloads = &dispatcher.borrow().downloads;
    assert_eq!(downloads[0], 0..1);
    assert_eq!(downloads[1], 1..2);
    assert_eq!(downloads[2], 2..258);
    assert_eq!(downloads[3], 258..770);
    assert!(
        downloads.len() <= 20,
        "expected logarithmic chunk count for {len} elements, got {}",
        downloads.len()
    );
    let total_downloaded: usize = downloads.iter().map(|r| r.end - r.start).sum();
    assert_eq!(total_downloaded, len);
}

#[test]
fn sequential_readahead_stops_at_already_covered_range() {
    let (slot, dispatcher) = new_slot();
    assert!(slot.ensure_host(100..110));
    for index in 0..120 {
        assert!(slot.ensure_host_element(index, 1000));
    }
    let downloads = &dispatcher.borrow().downloads;
    assert_eq!(downloads[0], 100..110);
    assert_eq!(downloads[1], 0..1);
    assert_eq!(downloads[2], 1..2);
    assert_eq!(downloads[3], 2..100);
    // Crossing the already-covered 100..110 gap restarts cleanly at 110.
    assert_eq!(downloads[4], 110..111);
}
