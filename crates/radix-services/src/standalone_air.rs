//! Projection for emitters whose whole input must be representable as schema-1 AIR.
//! Resolve names against original types before rewriting any handles. Constructors,
//! projections, arguments and results must all use the same positional layout.

#[cfg(test)]
use super::{
    AirBlock, AirExpr, AirProgram, AirValueId, FxHashMap, Type, TypeId, remap_function_types,
};
#[cfg(test)]
use crate::air::AirFieldKey;
use crate::diagnostics::Diagnostic;
use crate::driver::AnalyzedModule;
#[cfg(test)]
use crate::lexer::{Interner, Symbol};
use crate::semantic::RadixLane;
#[cfg(test)]
use crate::semantic::TypeTable;

fn unsupported(message: &str, issue: &'static str) -> Vec<Diagnostic> {
    let error = crate::codegen::not_yet(message, issue);
    vec![Diagnostic::codegen_error(&error.message).with_args(error.args)]
}

pub(super) fn check_source(analysis: &AnalyzedModule) -> Result<(), Vec<Diagnostic>> {
    if analysis.hir.entry.is_some() {
        return Err(unsupported(
            "standalone AIR cannot contain a host entry",
            "air_host_entry_unsupported",
        ));
    }
    if analysis.hir.items.iter().any(|item| {
        matches!(&item.kind, crate::hir::HirItemKind::Function(_))
            && analysis.radix_lanes.lane_for(item.def_id) != Some(RadixLane::Air)
    }) {
        return Err(unsupported(
            "standalone AIR requires AIR-lane functions",
            "air_host_function_unsupported",
        ));
    }
    Ok(())
}

#[cfg(test)]
struct Layout<'a> {
    types: &'a mut TypeTable,
    names: &'a Interner,
    mapped: FxHashMap<TypeId, TypeId>,
    fields: FxHashMap<TypeId, Vec<Symbol>>,
}

#[cfg(test)]
impl Layout<'_> {
    fn project_type(&mut self, id: TypeId) -> Result<TypeId, String> {
        if let Some(&ty) = self.mapped.get(&id) {
            return Ok(ty);
        }
        let projected = match self.types.get(id).clone() {
            Type::Ref(_, inner) | Type::Alias(_, inner) => {
                let ty = self.project_type(inner)?;
                if let Some(keys) = self.fields.get(&inner).cloned() {
                    self.fields.insert(id, keys);
                }
                ty
            }
            Type::Record(fields) => {
                let mut keys: Vec<_> = fields.keys().copied().collect();
                keys.sort_by_key(|&key| self.names.resolve(key));
                let members = keys
                    .iter()
                    .map(|key| self.project_type(fields[key]))
                    .collect::<Result<Vec<_>, _>>()?;
                self.fields.insert(id, keys);
                self.types.intern(Type::Tuple(members))
            }
            Type::Tuple(items) => {
                let members = items
                    .into_iter()
                    .map(|ty| self.project_type(ty))
                    .collect::<Result<Vec<_>, _>>()?;
                self.types.intern(Type::Tuple(members))
            }
            _ => id,
        };
        self.mapped.insert(id, projected);
        Ok(projected)
    }

    fn block(
        &mut self,
        block: &mut AirBlock,
        mut visible: FxHashMap<AirValueId, TypeId>,
    ) -> Result<(), String> {
        for binding in &mut block.bindings {
            self.project_type(binding.ty)?;
            match &mut binding.expr {
                AirExpr::Record { fields } => {
                    let keys = self
                        .fields
                        .get(&binding.ty)
                        .ok_or("missing AIR record layout")?;
                    if keys.len() != fields.len() {
                        return Err("AIR record arity mismatch".into());
                    }
                    let values = keys
                        .iter()
                        .map(|key| {
                            fields
                                .iter()
                                .find(|f| f.name == *key)
                                .map(|f| f.value)
                                .ok_or("missing AIR record field")
                        })
                        .collect::<Result<Vec<_>, _>>()?;
                    binding.expr = AirExpr::Tuple(values);
                }
                AirExpr::Field { object, field } => {
                    if let AirFieldKey::Name(key) = *field {
                        let pos = visible
                            .get(object)
                            .and_then(|ty| self.fields.get(ty))
                            .and_then(|keys| keys.iter().position(|k| *k == key))
                            .ok_or("unknown AIR record field")?;
                        *field = AirFieldKey::Position(
                            u32::try_from(pos).map_err(|_| "AIR record too wide")?,
                        );
                    }
                }
                AirExpr::Block(body) => self.block(body, visible.clone())?,
                AirExpr::If {
                    then_block,
                    else_block,
                    ..
                } => {
                    self.block(then_block, visible.clone())?;
                    if let Some(body) = else_block {
                        self.block(body, visible.clone())?;
                    }
                }
                AirExpr::Match { arms, .. } => {
                    for arm in arms {
                        self.block(&mut arm.body, visible.clone())?;
                    }
                }
                _ => {}
            }
            visible.insert(binding.value, binding.ty);
        }
        Ok(())
    }
}

#[cfg(test)]
pub(super) fn project(
    program: &mut AirProgram,
    types: &mut TypeTable,
    names: &Interner,
) -> Result<(), String> {
    if program.functions.is_empty() {
        return Err("standalone AIR requires a concrete function".into());
    }
    let mut layout = Layout {
        types,
        names,
        mapped: FxHashMap::default(),
        fields: FxHashMap::default(),
    };
    for function in &mut program.functions {
        layout.project_type(function.return_ty)?;
        let mut visible = FxHashMap::default();
        for param in &function.params {
            layout.project_type(param.ty)?;
            visible.insert(param.value, param.ty);
        }
        layout.block(&mut function.body, visible)?;
        remap_function_types(function, &layout.mapped);
    }
    Ok(())
}
