//! Final link step for the bundled emitter. The runtime import set is
//! registered conservatively before function indices and fragments are fixed.
//! Compact only the finished module, after all fragment relocations.
use wasm_encoder::reencode::{Error, Reencode};
use wasmparser::{ElementItems, ExternalKind, Operator, Parser, Payload, TypeRef};

type LinkError = Error<&'static str>;

pub(super) fn shake(bytes: &[u8]) -> Result<Vec<u8>, LinkError> {
    let mut signatures = Vec::new();
    let mut bodies = Vec::new();
    let mut roots = Vec::new();
    let mut imports = 0;
    let mut types = 0;
    for payload in Parser::new(0).parse_all(bytes) {
        match payload? {
            Payload::TypeSection(section) => types = section.count(),
            Payload::ImportSection(section) => {
                for import in section.into_imports() {
                    if let TypeRef::Func(ty) = import?.ty {
                        signatures.push(ty);
                    }
                }
                imports = signatures.len();
            }
            Payload::FunctionSection(section) => {
                for ty in section {
                    signatures.push(ty?);
                }
            }
            Payload::ExportSection(section) => {
                for export in section {
                    let export = export?;
                    if export.kind == ExternalKind::Func {
                        roots.push(export.index);
                    }
                }
            }
            Payload::StartSection { func, .. } => roots.push(func),
            Payload::ElementSection(section) => {
                // Table slots are observable even without a direct call.
                for segment in section {
                    let ElementItems::Functions(items) = segment?.items else {
                        return Ok(bytes.to_vec());
                    };
                    for item in items {
                        roots.push(item?);
                    }
                }
            }
            Payload::CodeSectionEntry(body) => bodies.push(body),
            Payload::Version { .. }
            | Payload::TableSection(_)
            | Payload::MemorySection(_)
            | Payload::CodeSectionStart { .. }
            | Payload::DataSection(_)
            | Payload::End(_) => {}
            // Outside the emitter's MVP shape (e.g. relocations or globals
            // containing ref.func), preserve the original index spaces.
            _ => return Ok(bytes.to_vec()),
        }
    }
    if signatures.len() != imports + bodies.len() {
        return Err(Error::UserError("function/code count mismatch"));
    }
    let mut live = vec![false; signatures.len()];
    let mut live_types = vec![false; types as usize];
    while let Some(index) = roots.pop() {
        let index = index as usize;
        let seen = live
            .get_mut(index)
            .ok_or(Error::UserError("invalid function index"))?;
        if std::mem::replace(seen, true) {
            continue;
        }
        mark_type(&mut live_types, signatures[index])?;
        if index < imports {
            continue;
        }
        for op in bodies[index - imports].get_operators_reader()? {
            match op? {
                Operator::Call { function_index }
                | Operator::RefFunc { function_index }
                | Operator::ReturnCall { function_index } => roots.push(function_index),
                Operator::CallIndirect { type_index, .. }
                | Operator::ReturnCallIndirect { type_index, .. } => {
                    mark_type(&mut live_types, type_index)?
                }
                Operator::Block { blockty }
                | Operator::Loop { blockty }
                | Operator::If { blockty } => {
                    if let wasmparser::BlockType::FuncType(ty) = blockty {
                        mark_type(&mut live_types, ty)?;
                    }
                }
                _ => {}
            }
        }
    }
    let mut link = Link {
        functions: compact(live),
        types: compact(live_types),
        imports,
    };
    let mut module = wasm_encoder::Module::new();
    link.parse_core_module(&mut module, Parser::new(0), bytes)?;
    Ok(module.finish())
}

fn mark_type(types: &mut [bool], ty: u32) -> Result<(), LinkError> {
    *types
        .get_mut(ty as usize)
        .ok_or(Error::UserError("invalid type index"))? = true;
    Ok(())
}

fn compact(live: Vec<bool>) -> Vec<Option<u32>> {
    let mut next = 0;
    live.into_iter()
        .map(|keep| {
            keep.then(|| {
                next += 1;
                next - 1
            })
        })
        .collect()
}

struct Link {
    functions: Vec<Option<u32>>,
    types: Vec<Option<u32>>,
    imports: usize,
}

impl Reencode for Link {
    type Error = &'static str;

    fn function_index(&mut self, old: u32) -> Result<u32, LinkError> {
        self.functions
            .get(old as usize)
            .copied()
            .flatten()
            .ok_or(Error::UserError("unmapped function"))
    }

    fn type_index(&mut self, old: u32) -> Result<u32, LinkError> {
        self.types
            .get(old as usize)
            .copied()
            .flatten()
            .ok_or(Error::UserError("unmapped type"))
    }

    fn parse_type_section(
        &mut self,
        out: &mut wasm_encoder::TypeSection,
        section: wasmparser::TypeSectionReader<'_>,
    ) -> Result<(), LinkError> {
        for (i, ty) in section.into_iter_err_on_gc_types().enumerate() {
            let ty = ty?;
            if self.types[i].is_some() {
                out.ty().func_type(&self.func_type(ty)?);
            }
        }
        Ok(())
    }

    fn parse_import_section(
        &mut self,
        out: &mut wasm_encoder::ImportSection,
        section: wasmparser::ImportSectionReader<'_>,
    ) -> Result<(), LinkError> {
        let mut index = 0;
        for import in section.into_imports() {
            let import = import?;
            if matches!(import.ty, TypeRef::Func(_)) {
                index += 1;
                if self.functions[index - 1].is_none() {
                    continue;
                }
            }
            self.parse_import(out, import)?;
        }
        Ok(())
    }

    fn parse_function_section(
        &mut self,
        out: &mut wasm_encoder::FunctionSection,
        section: wasmparser::FunctionSectionReader<'_>,
    ) -> Result<(), LinkError> {
        for (i, ty) in section.into_iter().enumerate() {
            if self.functions[self.imports + i].is_some() {
                out.function(self.type_index(ty?)?);
            }
        }
        Ok(())
    }

    fn parse_code_section(
        &mut self,
        out: &mut wasm_encoder::CodeSection,
        section: wasmparser::CodeSectionReader<'_>,
    ) -> Result<(), LinkError> {
        for (i, body) in section.into_iter().enumerate() {
            if self.functions[self.imports + i].is_some() {
                self.parse_function_body(out, body?)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "shake_test.rs"]
mod tests;
