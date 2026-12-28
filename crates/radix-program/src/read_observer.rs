//! Test-only observation of package selection and source I/O.
//!
//! Roots are queue seeds, not the complete import closure. Discovery probes
//! can read text without parsing it; body reads enter the source loader, while
//! fingerprint reads hash bytes independently of parsing. Records describe
//! attempted operations, including failures, and retain lexical paths.

use std::cell::RefCell;
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub(crate) enum Kind {
    Root,
    Discovery,
    Body,
    Fingerprint,
}

thread_local! {
    static RECORDS: RefCell<Option<Vec<(Kind, PathBuf)>>> = const { RefCell::new(None) };
}

pub(crate) struct Observer(std::marker::PhantomData<std::rc::Rc<()>>);
impl Observer {
    pub(crate) fn install() -> Self {
        RECORDS.with(|records| {
            let mut records = records.borrow_mut();
            assert!(records.is_none(), "observer already installed");
            *records = Some(Vec::new());
        });
        Self(std::marker::PhantomData)
    }
    pub(crate) fn collect(self) -> Vec<(Kind, PathBuf)> {
        RECORDS.with(|records| records.borrow_mut().take().unwrap())
    }
}
impl Drop for Observer {
    fn drop(&mut self) {
        RECORDS.with(|records| {
            records.borrow_mut().take();
        });
    }
}
pub(crate) fn record(kind: Kind, path: &Path) {
    RECORDS.with(|records| {
        if let Some(records) = records.borrow_mut().as_mut() {
            records.push((kind, path.to_path_buf()));
        }
    });
}
