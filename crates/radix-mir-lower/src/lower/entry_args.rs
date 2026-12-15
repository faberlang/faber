//! Entry arguments: runtime record locals and fields, CLI record initializers, and raw
//! entry arguments.

use super::{
    FunctionBuilder, HirBlock, HirStatementKind, LocalBinding, MirAggregateFields, MirAggregateItem, MirAggregateKind,
    MirConstant, MirError, MirIntrinsic, MirLocalDecl, MirLocalId, MirNamedOperand, MirOperand, MirPlace, MirProvider,
    MirProviderKind, MirRuntimeRecordField, MirRuntimeRecordValue, MirType, Primitive, Span, Symbol, Type, TypeId,
};

impl FunctionBuilder<'_> {
    /// CLI argument records are synthesized locals, not ABI parameters; reject non-record metadata.
    pub(super) fn add_runtime_record_local(&mut self, param: &radix_hir::HirParam) {
        let mir_ty = MirType::semantic(param.ty);
        let id = self.next_local_id();
        self.storage.locals.push(MirLocalDecl {
            id,
            name: Some(param.name),
            ty: mir_ty,
            mutable: true,
            span: param.span,
        });
        if matches!(self.types.get(param.ty), Type::Record(_)) {
            self.lower_cli_record_initializer(id, param.ty, mir_ty, param.span);
        } else {
            self.errors
                .push(MirError::not_yet(param.span, "non-record CLI argument binding"));
        }
        self.bindings
            .insert(param.def_id, LocalBinding { local: id, ty: mir_ty });
    }

    /// Allocate field temps in record iteration order; the external CLI adapter must fill them
    /// before use.
    pub(super) fn runtime_adapter_record_fields(&mut self, record_ty: TypeId, span: Span) -> Vec<MirNamedOperand> {
        let fields = match self.types.get(record_ty) {
            Type::Record(fields) => fields.clone(),
            _ => return Vec::new(),
        };
        fields
            .into_iter()
            .map(|(name, field_ty)| {
                let ty = MirType::semantic(field_ty);
                let temp = self.push_temp(ty, span);
                MirNamedOperand { name, value: MirOperand::Temp(temp) }
            })
            .collect()
    }

    /// Materialize array/row recipes in field order; scalar operands need no extra construct.
    pub(super) fn runtime_record_fields(
        &mut self,
        fields: Vec<MirRuntimeRecordField>,
        span: Span,
    ) -> Vec<MirNamedOperand> {
        fields
            .into_iter()
            .map(|field| {
                let value = match field.value {
                    MirRuntimeRecordValue::Operand(value) => value,
                    MirRuntimeRecordValue::Array { ty, items } => self.construct_temp(
                        MirAggregateKind::Array,
                        MirAggregateFields::Ordered(items.into_iter().map(MirAggregateItem::Operand).collect()),
                        ty,
                        span,
                    ),
                    MirRuntimeRecordValue::Rows { ty, rows } => {
                        let row_ty = match self.types.get(ty.semantic_id()) {
                            Type::Array(element) => MirType::semantic(*element),
                            _ => ty,
                        };
                        let items = rows
                            .into_iter()
                            .map(|row| {
                                let items = row.into_iter().map(MirAggregateItem::Operand).collect();
                                MirAggregateItem::Operand(self.construct_temp(
                                    MirAggregateKind::Array,
                                    MirAggregateFields::Ordered(items),
                                    row_ty,
                                    span,
                                ))
                            })
                            .collect();
                        self.construct_temp(MirAggregateKind::Array, MirAggregateFields::Ordered(items), ty, span)
                    }
                };
                MirNamedOperand { name: field.name, value }
            })
            .collect()
    }

    /// Descriptor-derived CLI record fields for a record type (shared default-path fallback).
    /// Returns an empty surface for non-CLI record locals, matching the pre-fallback behavior.
    pub(super) fn cli_record_fields_for_type(&mut self, ty: TypeId, span: Span) -> Vec<MirNamedOperand> {
        let Some(fields) = self.context.cli.record_fields_by_type.get(&ty).cloned() else {
            return Vec::new();
        };
        self.runtime_record_fields(fields, span)
    }

    /// CLI record sources, in priority order: adapter temps, parsed runtime fields, descriptor
    /// defaults.
    pub(super) fn lower_cli_record_initializer(&mut self, id: MirLocalId, ty: TypeId, mir_ty: MirType, span: Span) {
        let native = self
            .context
            .cli
            .native_record
            .filter(|(record_ty, _, _)| *record_ty == ty)
            .map(|(_, name, descriptor)| (name, descriptor))
            .or_else(|| {
                self.context
                    .cli
                    .current_native_record
                    .filter(|(record_ty, _, _)| *record_ty == ty)
                    .map(|(_, name, descriptor)| (name, descriptor))
            });
        if let Some((name, descriptor)) = native {
            self.runtime_call_to_place(
                Some(MirPlace::local(id)),
                MirIntrinsic::Provider(MirProvider {
                    kind: MirProviderKind::Kernel(radix_mir::KernelModule::Process),
                    module: Vec::new(),
                    name,
                }),
                vec![MirOperand::Constant(MirConstant::String(descriptor))],
                mir_ty,
                span,
            );
            return;
        }
        let fields = if self.context.cli.adapter_mode.is_active() {
            // The record reads runtime-filled temps; the emitted adapter seeds them from the typed
            // value table.
            self.runtime_adapter_record_fields(ty, span)
        } else if let Some(fields) = self
            .context
            .cli
            .parsed_record_fields_by_type
            .get(&ty)
            .cloned()
        {
            self.runtime_record_fields(fields, span)
        } else {
            self.cli_record_fields_for_type(ty, span)
        };
        let value = self.construct_temp(MirAggregateKind::Record, MirAggregateFields::Named(fields), mir_ty, span);
        self.assign(MirPlace::local(id), value, mir_ty, span);
    }

    /// Bind only the synthesized first raw-argv local through the process provider; device locals
    /// stay runtime-owned.
    pub(super) fn lower_raw_entry_args(&mut self, entry: &HirBlock, args_name: Option<Symbol>) {
        let Some(statement) = entry.statements.first() else {
            return;
        };
        let HirStatementKind::Local(local) = &statement.kind else {
            return;
        };
        if !local.runtime_provided || Some(local.name) != args_name {
            return;
        }
        let Some(ty) = local.ty else {
            return;
        };
        if !matches!(self.types.get(ty), Type::Array(element) if *element == self.types.primitive(Primitive::String)) {
            return;
        }
        if self.lower_local(local, statement.span).is_none() {
            return;
        }
        let binding = self.bindings[&local.def_id];
        let Some((module, name)) = self
            .context
            .interner
            .and_then(|interner| Some((interner.lookup("processus")?, interner.lookup("argv")?)))
        else {
            self.errors
                .push(MirError::unsupported(statement.span, "raw entry args provider identity"));
            return;
        };
        self.runtime_call_to_place(
            Some(MirPlace::local(binding.local)),
            MirIntrinsic::Provider(MirProvider {
                kind: MirProviderKind::Kernel(radix_mir::KernelModule::Process),
                module: vec![module],
                name,
            }),
            Vec::new(),
            binding.ty,
            statement.span,
        );
    }
}
