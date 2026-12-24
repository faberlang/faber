//! Thread-local observation of source reads in package pipeline tests.
//! A probe reads bytes to find test sections; it does not parse a body.
use std::cell::RefCell;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum ReadKind {
    TestSectionProbe,
    Body,
    Fingerprint,
}

thread_local! {
    static READS: RefCell<Option<Vec<(ReadKind, PathBuf)>>> = const { RefCell::new(None) };
}

pub(crate) fn record(kind: ReadKind, path: &Path) {
    READS.with(|reads| {
        if let Some(reads) = reads.borrow_mut().as_mut() {
            reads.push((kind, path.to_owned()));
        }
    });
}

pub(crate) fn observe<T>(f: impl FnOnce() -> T) -> (T, Vec<(ReadKind, PathBuf)>) {
    READS.with(|reads| assert!(reads.borrow_mut().replace(Vec::new()).is_none()));
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            READS.with(|reads| {
                reads.borrow_mut().take();
            });
        }
    }
    let guard = Guard;
    let result = f();
    let reads = READS.with(|reads| reads.borrow_mut().take().unwrap());
    drop(guard);
    (result, reads)
}
