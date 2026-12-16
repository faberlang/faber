//! Pure single-use private launch facts and collective completion tokens.
use crate::runtime::PartitionOperation;

pub(super) trait OperationKind {
    fn preserves_completion(&self) -> bool;
}

impl OperationKind for PartitionOperation {
    fn preserves_completion(&self) -> bool {
        match self {
            Self::Lanes { .. } | Self::SumI32 { .. } => false,
            Self::CompletedStage { .. } => true,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Configured<M, O> {
    module: M,
    entry: String,
    operation: O,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Operations<M, O> {
    pending: Option<Configured<M, O>>,
    completion: Option<(M, String)>,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum Take<O> {
    Unconfigured,
    Stale { configured_entry: String },
    Ready(O),
}

impl<M: Eq, O: OperationKind> Operations<M, O> {
    pub(super) fn new() -> Self {
        Self {
            pending: None,
            completion: None,
        }
    }

    pub(super) fn configure(&mut self, module: M, entry: &str, operation: O) -> Result<(), ()> {
        if self.pending.is_some() {
            return Err(());
        }
        if !operation.preserves_completion() {
            self.completion = None;
        }
        self.pending = Some(Configured {
            module,
            entry: entry.to_owned(),
            operation,
        });
        Ok(())
    }

    pub(super) fn take(&mut self, module: &M, entry: &str) -> Take<O> {
        let Some(configured) = self.pending.take() else {
            self.completion = None;
            return Take::Unconfigured;
        };
        if &configured.module != module || configured.entry != entry {
            self.completion = None;
            return Take::Stale {
                configured_entry: configured.entry,
            };
        }
        Take::Ready(configured.operation)
    }

    pub(super) fn complete(&mut self, module: M, entry: &str) {
        self.completion = Some((module, entry.to_owned()));
    }

    pub(super) fn consume_completion(&mut self, module: &M, entry: &str) -> bool {
        self.completion
            .take()
            .is_some_and(|(id, name)| &id == module && name == entry)
    }

    pub(super) fn invalidate_module(&mut self, module: &M) {
        if self.completion.as_ref().is_some_and(|(id, _)| id == module) {
            self.completion = None;
        }
    }

    #[cfg(test)]
    pub(super) fn completion(&self) -> Option<&(M, String)> {
        self.completion.as_ref()
    }
}
