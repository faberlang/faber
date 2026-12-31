//! Recover declaration witnesses from a checked local HIR unit. Never infer
//! an associated size from the arguments of a call being specialized.
use super::{AssocSizeSupply, AssocSizeSupplyRow, Resolver};
use handroll::FxHashSet;
use radix_hir::{
    DefId, HirDefMarkKind, HirExpressionKind, HirItemKind, HirLiteral, HirModule, HirPresentation,
};
use radix_syntax::{FieldModifier, GenericParamKind};
use radix_types::{Primitive, TypeTable};

impl Resolver {
    /// Restore local literal and forwarded associated sizes from validated HIR.
    /// Only a marked declaration can supply a witness. Imported owners without
    /// a declaration remain unavailable.
    ///
    /// # Errors
    /// Returns the offending definition on malformed or ambiguous evidence.
    /// Callers must discard the resolver after an error.
    pub fn restore_artifact_sizes(
        &mut self,
        hir: &HirModule,
        presentation: &HirPresentation,
        types: &TypeTable,
    ) -> Result<(), DefId> {
        let mut marked = FxHashSet::default();
        for id in presentation
            .decls
            .ids_with_mark(HirDefMarkKind::AssociatedSize)
        {
            if !marked.insert(id) {
                return Err(id);
            }
        }
        if marked.is_empty() {
            return Ok(());
        }
        for item in &hir.items {
            let HirItemKind::Struct(def) = &item.kind else {
                continue;
            };
            let mut rows = Vec::new();
            let mut names = FxHashSet::default();
            for field in &def.fields {
                let id = field.def_id;
                if !marked.remove(&id) {
                    continue;
                }
                if field.modifier != Some(FieldModifier::Const)
                    || field.ty != types.primitive(Primitive::Int)
                    || !names.insert(field.name)
                {
                    return Err(id);
                }
                let supply = match field.init.as_ref().map(|e| &e.kind) {
                    Some(HirExpressionKind::Literal(HirLiteral::Int(value))) => {
                        AssocSizeSupply::Literal(*value)
                    }
                    Some(HirExpressionKind::Path(param)) => {
                        let param = def
                            .type_params
                            .iter()
                            .find(|p| p.def_id == *param && p.kind == GenericParamKind::Size)
                            .ok_or(id)?;
                        AssocSizeSupply::ParamRef(param.name)
                    }
                    _ => return Err(id),
                };
                rows.push(AssocSizeSupplyRow {
                    name: field.name,
                    supply,
                    span: field.span,
                });
            }
            if !rows.is_empty() {
                if self.assoc_size_supplies.contains_key(&item.def_id) {
                    return Err(item.def_id);
                }
                // Forwarded supplies index the full applied argument vector.
                self.register_generic_param_descriptors(
                    item.def_id,
                    def.type_params
                        .iter()
                        .map(radix_hir::HirTypeParam::descriptor),
                );
                self.assoc_size_supplies.insert(item.def_id, Some(rows));
            }
        }
        if let Some(unmatched) = marked.into_iter().min_by_key(|id| id.0) {
            return Err(unmatched);
        }
        Ok(())
    }

    #[doc(hidden)]
    #[must_use]
    pub fn has_no_assoc_size_supplies(&self) -> bool {
        self.assoc_size_supplies.is_empty()
    }
}
