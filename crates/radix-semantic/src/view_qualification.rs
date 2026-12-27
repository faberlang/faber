//! Experimental, per-analysis evidence for qualifying typed slice operations.
//! No syntax, type names or probe results are inferred from fixture paths.
use radix_diagnostics::DiagnosticId;
use radix_lexer::Span;
use radix_target::Target;
use std::sync::{Arc, Mutex};

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
pub(crate) enum View {
    Bytes,
    Tensor,
}

impl View {
    pub(crate) fn refusal(self, target: Target) -> Option<DiagnosticId> {
        match self {
            Self::Bytes if matches!(target, Target::HirRust | Target::MirClif) => None,
            Self::Tensor if target == Target::MirClif => None,
            Self::Bytes => Some(DiagnosticId::SliceViewTargetUnsupported),
            Self::Tensor => Some(DiagnosticId::TensorSliceViewTargetUnsupported),
        }
    }
}

/// Allocate a fresh collector for one source analysis. Never persist it across inputs.
#[derive(Clone, Debug, Default)]
pub struct ViewRequirements(Arc<Mutex<Vec<(View, Span)>>>);

impl ViewRequirements {
    /// Serialize the experimental per-entry qualification evidence separately from HIR.
    #[doc(hidden)]
    pub fn snapshot(&self) -> Result<Vec<u8>, postcard::Error> {
        postcard::to_allocvec(&*self.0.lock().unwrap())
    }

    /// Recover a complete snapshot, rejecting trailing data and reversed spans.
    #[doc(hidden)]
    pub fn restore(bytes: &[u8]) -> Result<Self, postcard::Error> {
        let (views, rest) = postcard::take_from_bytes::<Vec<(View, Span)>>(bytes)?;
        if !rest.is_empty() || views.iter().any(|(_, span)| span.start > span.end) {
            return Err(postcard::Error::DeserializeBadEncoding);
        }
        Ok(Self(Arc::new(Mutex::new(views))))
    }

    /// Defer only the lowering decision for an otherwise well-typed view.
    pub(crate) fn record(&self, kind: View, span: Span) {
        self.0.lock().unwrap().push((kind, span));
    }

    /// Check the same recorded operations independently for every consumer.
    #[must_use]
    pub fn refusals(&self, target: Target) -> Vec<(DiagnosticId, Span)> {
        self.0
            .lock()
            .unwrap()
            .iter()
            .filter_map(|(kind, span)| kind.refusal(target).map(|id| (id, *span)))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::analyze_source_with_config;

    fn errors(source: &str, views: Option<ViewRequirements>) -> Vec<DiagnosticId> {
        let mut cfg = crate::PassConfig::for_target(Target::HirFhir);
        cfg.view_requirements = views;
        cfg.locale_pack = Some(
            crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(
                "en",
            ))
            .unwrap(),
        );
        analyze_source_with_config(source, cfg)
            .diagnostics
            .iter()
            .filter(|d| d.is_error())
            .map(|d| d.diagnostic_id.unwrap())
            .collect()
    }

    #[test]
    fn qualification_is_per_target_and_preserves_default_refusals() {
        for (fixture, expected) in [
            (
                include_str!(
                    "../../../corpus/behavior/byte-slice-view/byte-view-endian-tensor-roundtrip/main.fab"
                ),
                DiagnosticId::SliceViewTargetUnsupported,
            ),
            (
                include_str!(
                    "../../../corpus/behavior/tensor/tensor-window-copy-into-writes-the-base/main.fab"
                ),
                DiagnosticId::TensorSliceViewTargetUnsupported,
            ),
        ] {
            let body = fixture
                .split_once("+++ faber\n")
                .unwrap()
                .1
                .split("\n+++ ")
                .next()
                .unwrap();
            let body = body
                .replace("import from \"norma:console\"", "")
                .replace("console.out ⇇", "print");
            assert!(errors(&body, None).contains(&expected));
            let views = ViewRequirements::default();
            let found = errors(&body, Some(views.clone()));
            assert!(found.is_empty(), "{found:?}");
            let bytes = views.snapshot().unwrap();
            let restored = ViewRequirements::restore(&bytes).unwrap();
            assert_eq!(
                views.refusals(Target::HirC),
                restored.refusals(Target::HirC)
            );
            let mut extra = bytes;
            extra.push(0);
            assert!(ViewRequirements::restore(&extra).is_err());
            for target in [Target::HirC, Target::HirGo] {
                let refusals = views.refusals(target);
                assert!(!refusals.is_empty());
                assert!(refusals.iter().all(|(id, _)| *id == expected));
            }
            assert!(views.refusals(Target::MirClif).is_empty());
        }
    }

    #[test]
    fn deferral_does_not_admit_a_dynamic_size() {
        let views = ViewRequirements::default();
        let found = errors(
            "main {\n let list<b8> raw ← |00 01 02 03|\n let size n ← 2\n print raw.slice<size n>(1).length()\n}\n",
            Some(views.clone()),
        );
        assert!(
            found.contains(&DiagnosticId::SliceViewSizeNotStatic),
            "{found:?}"
        );
        assert!(views.refusals(Target::HirC).is_empty());
    }
}
