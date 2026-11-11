//! Function parameters: ordinary, copied, lane and inherited lane parameters, and test
//! bindings.

use super::{
    DefId, FunctionBuilder, HirParamMode, LocalBinding, MirIntrinsic, MirLocalDecl, MirLocalId, MirOperand, MirParam,
    MirParamMode, MirPlace, MirType, SemanticMutability, Span, Type, TypeId,
};

impl FunctionBuilder<'_> {
    /// Append a parameter and its local slot in ABI order, binding `def_id` for body reads.
    ///
    /// `ty` and `name` belong to the supplied arenas. Access intent becomes `MirParamMode`; the
    /// local stores the referent type. Copy-view parameters bind a duplicate filled at body entry.
    /// This requires no current block; callers must supply unique definitions and valid signature
    /// types. Access wrappers and aliases are inspected, but mode/type agreement is not checked.
    ///
    /// # Panics
    /// Can panic if `ty` or an alias/access payload is outside this builder's type arena.
    pub fn add_param(&mut self, def_id: DefId, name: radix_lexer::Symbol, ty: TypeId, mode: HirParamMode, span: Span) {
        let local = self.next_local_id();
        // MIR access intent lives in parameter modes, not slot types. Peel the access wrapper so
        // calls and projections operate on payload storage.
        let (copy_param, storage_ty) = match self.normalized_type(ty) {
            Type::Ref(mutability, inner) => (*mutability == SemanticMutability::Copy, *inner),
            _ => (false, ty),
        };
        let mir_ty = MirType::semantic(storage_ty);
        // Keep `in` mutable and `MutRef`: scalar borrow frames must not treat it as an owned value.
        let (mir_mode, mutable) = match mode {
            HirParamMode::Owned | HirParamMode::Axis => (MirParamMode::Owned, false),
            HirParamMode::De => (MirParamMode::Ref, false),
            HirParamMode::In => (MirParamMode::MutRef, true),
            HirParamMode::Ex => (MirParamMode::Move, false),
        };
        self.params
            .push(MirParam { local, name: Some(name), ty: mir_ty, mode: mir_mode, span });
        self.locals
            .push(MirLocalDecl { id: local, name: Some(name), ty: mir_ty, mutable, span });
        if copy_param {
            // `copy`: the callee receives a fresh owned duplicate at entry; the caller's value is
            // never shared with the body.
            let duplicate = self.next_local_id();
            self.locals
                .push(MirLocalDecl { id: duplicate, name: Some(name), ty: mir_ty, mutable: true, span });
            self.copy_param_entries
                .push((local, duplicate, mir_ty, span));
            self.bindings
                .insert(def_id, LocalBinding { local: duplicate, ty: mir_ty });
            return;
        }
        self.bindings
            .insert(def_id, LocalBinding { local, ty: mir_ty });
    }

    /// Emit the entry deep copy for every `copy` parameter.
    pub(super) fn emit_copy_param_entries(&mut self) {
        for (param, duplicate, ty, span) in std::mem::take(&mut self.copy_param_entries) {
            self.runtime_call_to_place(
                Some(MirPlace::local(duplicate)),
                MirIntrinsic::Duplicate,
                vec![MirOperand::Place(MirPlace::local(param))],
                ty,
                span,
            );
        }
    }

    /// Bind a declared lane as a lane-mode parameter, preserving its declared type.
    pub(super) fn add_lane_param(&mut self, def_id: DefId, name: radix_lexer::Symbol, ty: TypeId, span: Span) {
        self.add_lane_param_with_mode(def_id, name, ty, span, MirParamMode::Lane);
    }

    /// Allocate the lane parameter of a region no source name refers to (a grouped reduction
    /// written without a `thread lane` binder).
    pub(super) fn add_unbound_lane_param(&mut self, ty: TypeId, span: Span) {
        let local = self.next_local_id();
        let mir_ty = MirType::semantic(ty);
        self.params
            .push(MirParam { local, name: None, ty: mir_ty, mode: MirParamMode::Lane, span });
        self.locals
            .push(MirLocalDecl { id: local, name: None, ty: mir_ty, mutable: false, span });
    }

    /// Bind a fragment's runtime lane with the distinct inherited-lane ABI mode.
    pub(super) fn add_inherited_lane_param(
        &mut self,
        def_id: DefId,
        name: radix_lexer::Symbol,
        ty: TypeId,
        span: Span,
    ) {
        self.add_lane_param_with_mode(def_id, name, ty, span, MirParamMode::LaneInherited);
    }

    /// Allocate immutable lane storage and retain the ABI distinction between declared and
    /// inherited lanes.
    pub(super) fn add_lane_param_with_mode(
        &mut self,
        def_id: DefId,
        name: radix_lexer::Symbol,
        ty: TypeId,
        span: Span,
        mode: MirParamMode,
    ) {
        let local = self.next_local_id();
        let mir_ty = MirType::semantic(ty);
        self.params
            .push(MirParam { local, name: Some(name), ty: mir_ty, mode, span });
        self.locals
            .push(MirLocalDecl { id: local, name: Some(name), ty: mir_ty, mutable: false, span });
        self.bindings
            .insert(def_id, LocalBinding { local, ty: mir_ty });
    }

    /// Allocate an unnamed local with a default span and bind a HIR definition for direct tests.
    ///
    /// Returns its function-local ID without emitting an initializer. `ty` must resolve in this
    /// builder's arena; a repeated definition replaces the map entry, not the earlier declaration.
    pub fn add_test_binding(&mut self, def_id: DefId, ty: MirType, mutable: bool) -> MirLocalId {
        let local = self.next_local_id();
        self.locals
            .push(MirLocalDecl { id: local, name: None, ty, mutable, span: Span::default() });
        self.bindings.insert(def_id, LocalBinding { local, ty });
        local
    }
}
