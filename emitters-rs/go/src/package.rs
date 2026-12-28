//! Validated single-unit and multi-module `EmitterPackage` v1 Go assembly.

use crate::{
    GoOutput, deduplicate_builtin_types,
    document::{DocumentError, EmitError, select_hir_section},
    go_import_binding_name,
    loaded_adapter::{EmitOptions, emit_loaded_unit, unsupported},
    merge_package_modules,
};
use radix_hir_fhir::emitter_package::{EmitterPackage, load_units};
use std::collections::{BTreeMap, BTreeSet};
use std::{fs, path::Path};

/// Assembled Go package files: entry `main.go` plus sibling `*.go` files in `package main`.
#[derive(Debug, Clone)]
pub struct EmittedGoPackage {
    pub entry_code: String,
    pub modules: Vec<(String, String)>,
}

#[derive(Debug, Clone)]
struct GoFuncSig {
    name: String,
    symbol: String,
    after_func: String,
    generic: bool,
}

#[derive(Debug, Clone)]
struct GoVarSig {
    name: String,
    symbol: String,
    go_type: String,
}

fn parse_go_func_sigs(code: &str) -> Vec<GoFuncSig> {
    let mut out = Vec::new();
    for line in code.lines() {
        let trimmed = line.trim_start();
        if !trimmed.starts_with("func ") {
            continue;
        }
        let rest = &trimmed["func ".len()..];
        if rest.starts_with('(') {
            continue;
        }
        let Some(paren) = rest.find(['(', '[']) else {
            continue;
        };
        let generic = rest.as_bytes()[paren] == b'[';
        let name = rest[..paren].trim();
        if name.is_empty() || name == "main" || name == "init" {
            continue;
        }
        let after = rest.trim_end();
        let after = after.strip_suffix('{').map_or(after, str::trim_end);
        out.push(GoFuncSig {
            name: name.to_owned(),
            symbol: name.to_owned(),
            after_func: after.to_owned(),
            generic,
        });
    }
    out
}

fn parse_go_var_sigs(code: &str) -> Vec<GoVarSig> {
    let mut out = Vec::new();
    for line in code.lines() {
        let Some(rest) = line.strip_prefix("var ") else {
            continue;
        };
        let Some(space) = rest.find(' ') else {
            continue;
        };
        let name = rest[..space].trim();
        let well_formed = !name.is_empty()
            && !name.as_bytes()[0].is_ascii_digit()
            && name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
        if !well_formed {
            continue;
        }
        let after = rest[space + 1..].trim_start();
        let Some(eq) = after.find(" = ") else {
            continue;
        };
        let go_type = after[..eq].trim();
        if go_type.is_empty() {
            continue;
        }
        out.push(GoVarSig {
            name: name.to_owned(),
            symbol: name.to_owned(),
            go_type: go_type.to_owned(),
        });
    }
    out
}

fn encoded_namespace_field(name: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut field = String::from("FaberGoName_");
    for byte in name.bytes() {
        field.push(char::from(HEX[usize::from(byte >> 4)]));
        field.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    field
}

fn namespace_fields(funcs: &[&GoFuncSig]) -> BTreeMap<String, String> {
    let mut by_base: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for f in funcs {
        by_base
            .entry(crate::capitalize(&f.name))
            .or_default()
            .push(f.name.clone());
    }
    let mut disambiguated = BTreeSet::new();
    for names in by_base.values() {
        if names.len() > 1 {
            for name in names {
                disambiguated.insert(name.clone());
            }
        }
    }
    let mut fields = BTreeMap::new();
    for (base, names) in by_base {
        for name in names {
            let field = if disambiguated.contains(&name) {
                encoded_namespace_field(&name)
            } else {
                base.clone()
            };
            fields.insert(name, field);
        }
    }
    fields
}

fn render_namespace_var(binding: &str, funcs: &[GoFuncSig], vars: &[GoVarSig]) -> String {
    let funcs: Vec<&GoFuncSig> = funcs.iter().filter(|f| !f.generic).collect();
    let fields = namespace_fields(&funcs);
    if funcs.is_empty() && vars.is_empty() {
        return format!("var {binding} = struct{{}}{{}}\n");
    }
    let mut w = String::new();
    w.push_str("var ");
    w.push_str(binding);
    w.push_str(" = struct {\n");
    for f in &funcs {
        let field = &fields[&f.name];
        let sig_tail = f.after_func.strip_prefix(&f.name).unwrap_or(&f.after_func);
        w.push('\t');
        w.push_str(field);
        w.push_str(" func");
        w.push_str(sig_tail);
        w.push('\n');
    }
    for v in vars {
        w.push('\t');
        w.push_str(&v.name);
        w.push(' ');
        w.push_str(&v.go_type);
        w.push('\n');
    }
    w.push_str("}{\n");
    for f in &funcs {
        let field = &fields[&f.name];
        w.push('\t');
        w.push_str(field);
        w.push_str(": ");
        w.push_str(&f.symbol);
        w.push_str(",\n");
    }
    for v in vars {
        w.push('\t');
        w.push_str(&v.name);
        w.push_str(": ");
        w.push_str(&v.symbol);
        w.push_str(",\n");
    }
    w.push_str("}\n");
    w
}

fn inject_after_imports(entry_code: &str, namespaces: &str) -> String {
    if namespaces.trim().is_empty() {
        return entry_code.to_owned();
    }
    let lines: Vec<&str> = entry_code.lines().collect();
    let Some(package_line) = lines
        .iter()
        .position(|line| line.trim_start().starts_with("package "))
    else {
        return format!("{entry_code}\n{namespaces}");
    };
    let mut cursor = package_line + 1;
    loop {
        while cursor < lines.len() && lines[cursor].trim().is_empty() {
            cursor += 1;
        }
        let Some(line) = lines.get(cursor).map(|line| line.trim_start()) else {
            break;
        };
        if line == "import (" || line.starts_with("import (") {
            cursor += 1;
            while cursor < lines.len() {
                let closes = lines[cursor].trim_start().starts_with(')');
                cursor += 1;
                if closes {
                    break;
                }
            }
        } else if line.starts_with("import ") {
            cursor += 1;
        } else {
            break;
        }
    }
    let mut rebuilt = String::new();
    for line in &lines[..cursor] {
        rebuilt.push_str(line);
        rebuilt.push('\n');
    }
    rebuilt.push('\n');
    rebuilt.push_str(namespaces);
    rebuilt.push('\n');
    for line in &lines[cursor..] {
        rebuilt.push_str(line);
        rebuilt.push('\n');
    }
    rebuilt
}

fn load_confined_package(
    dir: &Path,
) -> Result<(EmitterPackage, Vec<radix_hir_fhir::loaded::LoadedUnit>), EmitError> {
    let root = fs::canonicalize(dir).map_err(|e| DocumentError::Codec(e.to_string()))?;
    let read_raw = |rel: &str| -> Result<String, String> {
        let path = fs::canonicalize(root.join(rel)).map_err(|e| e.to_string())?;
        if !path.starts_with(&root) {
            return Err(format!("transport path `{rel}` escapes package"));
        }
        fs::read_to_string(path).map_err(|e| e.to_string())
    };
    let package: EmitterPackage =
        serde_json::from_str(&read_raw("package.json").map_err(DocumentError::Codec)?)
            .map_err(|e| DocumentError::Codec(e.to_string()))?;
    let read_normalized = |rel: &str| -> Result<String, String> {
        let text = read_raw(rel)?;
        let sexp = select_hir_section(&text).map_err(|e| e.to_string())?;
        Ok(format!("+++ sexp hir\n{sexp}\n"))
    };
    let units = load_units(&package, &read_normalized).map_err(DocumentError::Codec)?;
    Ok((package, units))
}

/// Emit a validated `EmitterPackage` directory into its `main.go` entry plus sibling `.go` files.
pub fn emit_package_plan(dir: &Path) -> Result<EmittedGoPackage, EmitError> {
    let (package, units) = load_confined_package(dir)?;
    emit_package_plan_units(&package, units)
}

/// Emit an already-decoded `EmitterPackage` and its `LoadedUnit`s into `main.go` plus sibling `.go` files.
pub fn emit_package_plan_units(
    package: &EmitterPackage,
    mut units: Vec<radix_hir_fhir::loaded::LoadedUnit>,
) -> Result<EmittedGoPackage, EmitError> {
    let entry_source = package.entry.as_deref().ok_or_else(|| {
        DocumentError::Codec("Go entryless library package assembly is not implemented".into())
    })?;
    let Some(entry_idx) = package
        .modules
        .iter()
        .position(|module| module.source == entry_source)
    else {
        return Err(DocumentError::Codec(format!(
            "package entry `{entry_source}` not found in package modules"
        ))
        .into());
    };

    for module in &package.modules {
        if module
            .providers
            .iter()
            .any(|p| p.provider != "norma" || p.module != ["console"])
        {
            return Err(unsupported(
                "Go carried external library provider assembly is not yet implemented",
            )
            .into());
        }
    }

    if units.len() == 1 && package.modules[0].imports.is_empty() {
        let out = emit_loaded_unit(&units.remove(0), &EmitOptions::default())?;
        return Ok(EmittedGoPackage {
            entry_code: out.code,
            modules: Vec::new(),
        });
    }

    let known_sources: BTreeSet<&str> = package.modules.iter().map(|m| m.source.as_str()).collect();
    for module in &package.modules {
        for import in &module.imports {
            if !known_sources.contains(import.source.as_str()) {
                return Err(DocumentError::Codec(format!(
                    "package import `{}` references unknown module `{}`",
                    import.binding, import.source
                ))
                .into());
            }
        }
    }

    let mut builtin_types = BTreeSet::new();
    let mut module_files: Vec<(String, String)> = Vec::new();
    let mut unit_funcs: BTreeMap<String, Vec<GoFuncSig>> = BTreeMap::new();
    let mut unit_vars: BTreeMap<String, Vec<GoVarSig>> = BTreeMap::new();

    for (idx, (module_meta, unit)) in package.modules.iter().zip(units.iter_mut()).enumerate() {
        if idx == entry_idx {
            continue;
        }
        deduplicate_builtin_types(
            &mut unit.artifact.hir,
            &mut unit.interner,
            &mut builtin_types,
        );
        let prefix = format!("FaberMod{idx}_");
        let emitted = emit_loaded_unit(
            unit,
            &EmitOptions {
                private_nominal_prefix: Some(prefix),
                allow_local_imports: true,
            },
        )?;
        unit_funcs.insert(
            module_meta.source.clone(),
            parse_go_func_sigs(&emitted.code),
        );
        unit_vars.insert(module_meta.source.clone(), parse_go_var_sigs(&emitted.code));
        module_files.push((format!("faber_mod_{idx}.go"), emitted.code));
    }

    let entry_unit = &mut units[entry_idx];
    deduplicate_builtin_types(
        &mut entry_unit.artifact.hir,
        &mut entry_unit.interner,
        &mut builtin_types,
    );
    let entry_prefix = (!module_files.is_empty()).then(|| format!("FaberMod{entry_idx}_"));
    let entry_out = emit_loaded_unit(
        entry_unit,
        &EmitOptions {
            private_nominal_prefix: entry_prefix,
            allow_local_imports: true,
        },
    )?;

    let mut namespace_block = String::new();
    let mut injected = BTreeSet::new();
    for module_meta in &package.modules {
        for import in &module_meta.imports {
            let binding = go_import_binding_name(&import.binding);
            if !injected.insert(binding.clone()) {
                continue;
            }
            let funcs = unit_funcs
                .get(&import.source)
                .map(Vec::as_slice)
                .unwrap_or_default();
            let vars = unit_vars
                .get(&import.source)
                .map(Vec::as_slice)
                .unwrap_or_default();
            namespace_block.push_str(&render_namespace_var(&binding, funcs, vars));
            namespace_block.push('\n');
        }
    }

    let entry_code = inject_after_imports(&entry_out.code, &namespace_block);
    Ok(EmittedGoPackage {
        entry_code,
        modules: module_files,
    })
}

#[cfg(test)]
#[path = "package_test.rs"]
mod refusal_tests;

/// Emit a validated `EmitterPackage` directory folded into one single-stream Go file.
pub fn emit_package(dir: &Path) -> Result<GoOutput, EmitError> {
    let plan = emit_package_plan(dir)?;
    let code = merge_package_modules(&plan.entry_code, &plan.modules)
        .map_err(|e| DocumentError::Codec(e.to_string()))?;
    Ok(GoOutput { code })
}

/// Emit an already-decoded `EmitterPackage` and its `LoadedUnit`s folded into one single-stream Go file.
pub fn emit_package_units(
    package: &EmitterPackage,
    units: Vec<radix_hir_fhir::loaded::LoadedUnit>,
) -> Result<GoOutput, EmitError> {
    let plan = emit_package_plan_units(package, units)?;
    let code = merge_package_modules(&plan.entry_code, &plan.modules)
        .map_err(|e| DocumentError::Codec(e.to_string()))?;
    Ok(GoOutput { code })
}
