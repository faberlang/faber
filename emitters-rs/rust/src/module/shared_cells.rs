//! Shared-cell (`Rc<Cell<T>>` / `Rc<RefCell<T>>`) capture analysis.
//!
//! Extracted from `module.rs` to keep individual source files compact.

#![allow(clippy::too_many_lines, clippy::unused_self)]

use super::RustCodegen;
use handroll::{FxHashMap, FxHashSet};
use radix_hir::{DefId, HirItemKind, HirModule};
use radix_lexer::{Interner, Symbol};
use radix_types::{TypeId, TypeTable};

/// Storage carrier of a shared captured binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SharedCellKind {
    /// `Rc<Cell<T>>` for trivially-Copy payloads: `get`/`set`, never a
    /// dynamic borrow.
    Cell,
    /// `Rc<RefCell<T>>` for non-Copy payloads. Rebound alias cells use
    /// `borrow()` for value reads and `borrow_mut()` for places; other shared
    /// captures retain `borrow_mut()` access.
    RefCell,
}

/// Methods whose escaping value closure refers to `ego`, keyed to the genus
/// and method name. Raw IIFE and intrinsic callbacks do not escape.
pub(super) fn collect_instance_sharing_methods(
    hir: &HirModule,
    interner: &Interner,
    types: Option<&TypeTable>,
) -> FxHashMap<DefId, (DefId, Symbol)> {
    struct Detector<'a> {
        interner: &'a Interner,
        types: Option<&'a TypeTable>,
        self_def: DefId,
        in_closure: bool,
        found: bool,
    }
    impl Detector<'_> {
        fn visit_raw(&mut self, expr: &radix_hir::HirExpression) {
            if let radix_hir::HirExpressionKind::Closure(_, _, _, body) = &expr.kind {
                radix_hir::visit::HirVisitor::visit_expr(self, body);
            } else {
                radix_hir::visit::HirVisitor::visit_expr(self, expr);
            }
        }
    }
    impl radix_hir::visit::HirVisitor for Detector<'_> {
        fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
            if self.found {
                return;
            }
            if let radix_hir::HirExpressionKind::Path(def_id) = &expr.kind
                && self.in_closure
                && *def_id == self.self_def
            {
                self.found = true;
                return;
            }
            if let radix_hir::HirExpressionKind::Call(callee, _, args, _) = &expr.kind {
                self.visit_raw(callee);
                for arg in args {
                    self.visit_expr(&arg.expr);
                }
                return;
            }
            if let radix_hir::HirExpressionKind::MethodCall(receiver, method, _, args, _) =
                &expr.kind
            {
                use radix_intrinsics::IntrinsicMirKind;
                use radix_types::MirCollectionOp;
                let callback = receiver
                    .ty
                    .zip(self.types)
                    .and_then(|(ty, types)| {
                        radix_intrinsics::lookup_method_for_type_id(
                            ty,
                            types,
                            self.interner.resolve(*method),
                            args.len(),
                        )
                    })
                    .and_then(|entry| match entry.mir_kind {
                        IntrinsicMirKind::HigherOrderFilter
                        | IntrinsicMirKind::HigherOrderFind
                        | IntrinsicMirKind::HigherOrderAll
                        | IntrinsicMirKind::HigherOrderAny
                        | IntrinsicMirKind::HigherOrderMap
                        | IntrinsicMirKind::HigherOrderReduce
                        | IntrinsicMirKind::HigherOrderScan
                        | IntrinsicMirKind::HigherOrderSortBy => Some(0),
                        IntrinsicMirKind::Collection(MirCollectionOp::RegexReplace) => Some(1),
                        _ => None,
                    });
                self.visit_expr(receiver);
                for (i, arg) in args.iter().enumerate() {
                    if callback == Some(i) {
                        self.visit_raw(&arg.expr);
                    } else {
                        self.visit_expr(&arg.expr);
                    }
                }
                return;
            }
            if matches!(expr.kind, radix_hir::HirExpressionKind::Closure(..)) {
                let previous = self.in_closure;
                self.in_closure = true;
                radix_hir::visit::walk_expr(self, expr);
                self.in_closure = previous;
                return;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }

    let mut methods = FxHashMap::default();
    for item in &hir.items {
        let HirItemKind::Struct(strukt) = &item.kind else {
            continue;
        };
        for method in &strukt.methods {
            if matches!(method.receiver, radix_hir::HirReceiver::Owned) {
                continue;
            }
            let Some(body) = method.func.body.as_ref() else {
                continue;
            };
            let mut detector = Detector {
                interner,
                types,
                self_def: item.def_id,
                in_closure: false,
                found: false,
            };
            radix_hir::visit::HirVisitor::visit_block(&mut detector, body);
            if detector.found {
                methods.insert(method.def_id, (item.def_id, method.func.name));
            }
        }
    }
    methods
}

impl<'a> RustCodegen<'a> {
    /// Captured locals that need shared-cell storage in Rust.
    ///
    /// A rebound captured `var` always shares. Rust carriers for lists, maps,
    /// text, and records are values (a closure clone would be a copy), so a
    /// captured non-Copy binding whose content is mutated in place shares too.
    /// Members of a rebound alias class join this map afterwards (see
    /// `install_rebound_alias_cells`): they share one `Rc<RefCell<…>>` carrier
    /// because the runner re-points a rebound name instead of writing through.
    /// A local that receives an instance-sharing method shares the same way:
    /// the method takes its instance by `Rc<RefCell<…>>`, so the caller's
    /// binding must hold that carrier.
    pub(super) fn collect_shared_captures(
        &self,
        hir: &HirModule,
        binding_types: &FxHashMap<DefId, TypeId>,
        types: &TypeTable,
    ) -> FxHashMap<DefId, SharedCellKind> {
        let facts = radix_hir::capture::CaptureFacts::for_module(hir);
        let mut shared: FxHashMap<DefId, SharedCellKind> = facts
            .captured
            .iter()
            .filter_map(|def_id| {
                let ty = *binding_types.get(def_id)?;
                let copy = crate::stmt::type_is_trivially_copy(ty, types);
                let shares = facts.shared.contains(def_id)
                    || (!copy && facts.content_mutated.contains(def_id));
                shares.then_some((
                    *def_id,
                    if copy {
                        SharedCellKind::Cell
                    } else {
                        SharedCellKind::RefCell
                    },
                ))
            })
            .collect();

        struct LocalDefs {
            locals: FxHashSet<DefId>,
        }
        impl radix_hir::visit::HirVisitor for LocalDefs {
            fn visit_local(&mut self, local: &radix_hir::HirLocal) {
                self.locals.insert(local.def_id);
                radix_hir::visit::walk_local(self, local);
            }
        }
        let mut local_defs = LocalDefs {
            locals: FxHashSet::default(),
        };
        radix_hir::visit::HirVisitor::visit_program(&mut local_defs, hir);
        let local_defs = local_defs.locals;

        struct SharingReceivers<'a> {
            codegen: &'a RustCodegen<'a>,
            locals: &'a FxHashSet<DefId>,
            receivers: Vec<DefId>,
        }
        impl radix_hir::visit::HirVisitor for SharingReceivers<'_> {
            fn visit_expr(&mut self, expr: &radix_hir::HirExpression) {
                if let radix_hir::HirExpressionKind::MethodCall(receiver, method, ..) = &expr.kind
                    && let radix_hir::HirExpressionKind::Path(def_id) = &receiver.kind
                    && self.locals.contains(def_id)
                    && self
                        .codegen
                        .resolve_method_call_def(receiver, *method)
                        .and_then(|def_id| self.codegen.instance_sharing_method_owner(def_id))
                        .is_some()
                    && !self.receivers.contains(def_id)
                {
                    self.receivers.push(*def_id);
                }
                radix_hir::visit::walk_expr(self, expr);
            }
        }
        let mut receivers = SharingReceivers {
            codegen: self,
            locals: &local_defs,
            receivers: Vec::new(),
        };
        radix_hir::visit::HirVisitor::visit_program(&mut receivers, hir);
        for def_id in receivers.receivers {
            shared.insert(def_id, SharedCellKind::RefCell);
        }
        shared
    }
}
