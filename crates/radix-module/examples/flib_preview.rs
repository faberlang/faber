//! FLIB preview — render a Faber file's portable interface as canonical Faber
//! declaration text.
//!
//! Prototype for the "portable interface artifact" discussion: the compiler
//! already computes a `FileInterface` (public exports, signatures, struct
//! fields/methods — no bodies, no producer-local `TypeId`/`DefId`). This
//! example extracts it from an analyzed unit and renders it as a declaration
//! file in the language's own canonical surface, so we can see what a
//! distributable FLIB would look like.
//!
//! Note: the current `InterfaceParam` snapshot does not carry parameter
//! names, so this prototype threads them through a side map keyed by export
//! name (`"fn"` or `"Struct.method"`). Adding `name` to `InterfaceParam`
//! would make them first-class in the contract.
//!
//! Usage: `cargo run -p radix --example flib_preview -- <file.fab>`

use radix_module::driver::{AnalyzeRequest, AnalyzedModule, Config, Session, analyze_source};
use radix_module::file_interface::{
    FileExport, FileExportKind, FileInterface, InterfaceAliasExport, InterfaceAppliedArg, InterfaceBuiltinNominal,
    InterfaceCallable, InterfaceGenericParam, InterfaceIndexSnapshot, InterfaceMethodExport, InterfaceNominalExport,
    InterfaceParam, InterfaceStructExport, InterfaceStructField, InterfaceTypeSnapshot,
    snapshot_interface_callable_with_resolver, snapshot_interface_type_with_resolver,
};
use radix_module::hir::{HirFunction, HirInterface, HirItemKind, HirMethod, HirParamMode, HirTypeParam};
use radix_module::locale::{KeywordSurface, LocalePack, TypeBindingKind};
use radix_module::semantic::{CollectionKind, FuncSig, ParamType, Primitive, SemanticMutability, SemanticParamMode};
use std::collections::BTreeMap;
use std::fmt::Write as _;

fn main() {
    let mut locale = "la".to_owned();
    let mut path = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--locale" => locale = args.next().expect("--locale requires a value"),
            _ => path = Some(arg),
        }
    }
    let path = path.expect("usage: flib_preview [--locale <X>] <file.fab>");
    let source = std::fs::read_to_string(&path).expect("read source");

    let session = Session::new(Config::default().with_dev_locale_root());
    let unit = match analyze_source(&session, &path, &source, AnalyzeRequest::default()) {
        Ok(unit) => unit,
        Err(diagnostics) => {
            eprintln!("analysis failed:");
            for d in &diagnostics {
                eprintln!("  {:?}: {}", d.code, d.message);
            }
            std::process::exit(1);
        }
    };

    let (interface, param_names) = extract_interface(&unit);
    let pack_path = radix_module::locale::workspace_locale_pack_path(&locale);
    let pack = LocalePack::from_toml_path(&pack_path)
        .unwrap_or_else(|err| panic!("installed {locale} pack should load from {}: {err}", pack_path.display()));
    let surface = KeywordSurface::new(&pack);

    println!("# flib — portable interface (declaration surface)");
    println!("# source: {path}");
    println!("# locale: {locale}");
    println!("# generated from analyzed HIR; bodies are not part of the contract");
    println!("# exports: {}", interface.exports.len());
    println!();
    for (name, export) in &interface.exports {
        match &export.kind {
            FileExportKind::Function(callable) => {
                println!(
                    "{} {name}{}",
                    surface.contextual_keyword(radix_lexer::KeywordId::Functio),
                    render_callable(callable, param_names.get(name).map_or(&[], Vec::as_slice), &surface)
                );
            }
            FileExportKind::Struct(strukt) => render_struct(strukt, &param_names, &surface),
            FileExportKind::Enum(nominal) => {
                println!(
                    "{} {} {{}}",
                    surface.contextual_keyword(radix_lexer::KeywordId::Discretio),
                    nominal.name
                );
                // NOTE: the current FileInterface snapshots enum *identity*
                // only; variants are not yet part of the interface contract.
            }
            FileExportKind::Interface(nominal) => render_interface(nominal, &param_names, &surface),
            FileExportKind::TypeAlias(alias) => {
                println!(
                    "{} {}{} = {}",
                    surface.contextual_keyword(radix_lexer::KeywordId::Typus),
                    name,
                    render_generic_params(&alias.params),
                    render_type(&alias.body, &surface)
                );
            }
            FileExportKind::Const(snapshot, _) => {
                println!(
                    "{} {name} ∷ {}",
                    surface.contextual_keyword(radix_lexer::KeywordId::Fixum),
                    render_type(snapshot, &surface)
                );
            }
            FileExportKind::Space(space) => {
                println!(
                    "{} {}{}",
                    surface.contextual_keyword(radix_lexer::KeywordId::Spatium),
                    space.name,
                    render_generic_params(&space.params),
                );
            }
        }
        println!();
    }
}

// ── extraction (mirrors faber's package/file_interface.rs) ──────────────────

type ParamNames = BTreeMap<String, Vec<String>>;

fn extract_interface(unit: &AnalyzedModule) -> (FileInterface, ParamNames) {
    let mut interface = FileInterface::new();
    let mut param_names = ParamNames::new();
    for item in &unit.hir.items {
        let Some(name) = item_name(&item.kind, unit) else {
            continue;
        };
        let kind = match &item.kind {
            HirItemKind::Function(func) => {
                let ret = func
                    .ret_ty
                    .expect("public function must have a resolved return type");
                let (callable, names) = snapshot_fn_callable(func, unit, ret);
                param_names.insert(name.clone(), names);
                FileExportKind::Function(callable)
            }
            HirItemKind::TypeAlias(alias) => FileExportKind::TypeAlias(InterfaceAliasExport {
                name: name.clone(),
                params: interface_generic_params(&alias.type_params, &unit.interner),
                body: snapshot_interface_type_with_resolver(alias.ty, &unit.types, &unit.interner, &unit.resolver)
                    .expect("snapshot alias type"),
            }),
            HirItemKind::Struct(strukt) => {
                let (export, names) = snapshot_struct(strukt, &item.annotations, unit);
                param_names.extend(names);
                FileExportKind::Struct(export)
            }
            HirItemKind::Enum(enm) => FileExportKind::Enum(InterfaceNominalExport {
                name: unit.interner.resolve(enm.name).to_owned(),
                params: interface_generic_params(&enm.type_params, &unit.interner),
                methods: Vec::new(),
                // Preview example: no enum-variant snapshot helper exists yet,
                // so variants stay empty (identity-only contract surface).
                variants: Vec::new(),
                shared_fields: Vec::new(),
                radix_contract: None,
            }),
            HirItemKind::Interface(interface_decl) => {
                let (export, names) = snapshot_interface(interface_decl, unit);
                param_names.extend(names);
                FileExportKind::Interface(export)
            }
            HirItemKind::Constant(konst) => {
                let ty = konst.ty.or(konst.value.ty).expect("resolved constant type");
                FileExportKind::Const(
                    snapshot_interface_type_with_resolver(ty, &unit.types, &unit.interner, &unit.resolver)
                        .expect("snapshot constant type"),
                    None,
                )
            }
            HirItemKind::Schema(_) | HirItemKind::Import(_) | HirItemKind::Space(_) => continue,
        };
        interface.insert(FileExport { name, kind });
    }
    (interface, param_names)
}

fn item_name(item: &HirItemKind, unit: &AnalyzedModule) -> Option<String> {
    let name = match item {
        HirItemKind::Function(func) => unit.interner.resolve(func.name),
        HirItemKind::Struct(strukt) => unit.interner.resolve(strukt.name),
        HirItemKind::Enum(enm) => unit.interner.resolve(enm.name),
        HirItemKind::Interface(interface) => unit.interner.resolve(interface.name),
        HirItemKind::TypeAlias(alias) => unit.interner.resolve(alias.name),
        HirItemKind::Space(space) => unit.interner.resolve(space.name),
        HirItemKind::Schema(_) | HirItemKind::Import(_) => return None,
        HirItemKind::Constant(konst) => unit.interner.resolve(konst.name),
    };
    Some(name.to_owned())
}

// Return policy differs per site (strict for functions, `vacuum` default for methods),
// so `ret` stays at the call site.
fn snapshot_fn_callable(
    func: &HirFunction,
    unit: &AnalyzedModule,
    ret: radix_types::TypeId,
) -> (InterfaceCallable, Vec<String>) {
    let sig = FuncSig {
        type_params: HirTypeParam::descriptors(&func.type_params),
        params: func
            .params
            .iter()
            .map(|param| ParamType {
                ty: param.ty,
                mode: param_mode(param.mode),
                optional: param.optional,
                sponte: param.sponte,
            })
            .collect(),
        ret,
        err: func.err_ty,
        is_async: func.is_async,
        is_generator: func.is_generator,
        is_capturing: false,
        is_pure: false,
        is_readonly: false,
        is_static: false,
    };
    let callable = snapshot_interface_callable_with_resolver(&sig, &unit.types, &unit.interner, &unit.resolver)
        .expect("snapshot callable");
    let names = func
        .params
        .iter()
        .map(|p| unit.interner.resolve(p.name).to_owned())
        .collect();
    (callable, names)
}

fn snapshot_struct(
    strukt: &radix_module::hir::HirStruct,
    annotations: &[radix_module::hir::HirAnnotation],
    unit: &AnalyzedModule,
) -> (InterfaceStructExport, ParamNames) {
    let fields = strukt
        .fields
        .iter()
        .map(|field| InterfaceStructField {
            name: unit.interner.resolve(field.name).to_owned(),
            ty: snapshot_interface_type_with_resolver(field.ty, &unit.types, &unit.interner, &unit.resolver)
                .expect("snapshot struct field type"),
            optional: field.sponte,
            required: !field.sponte && field.init.is_none(),
            default: None,
            modifier: None,
            visibility: radix_module::semantic::passes::visibility_annotation::hir_member_visibility(
                &field.annotations,
                &unit.interner,
            ),
        })
        .collect();
    let struct_name = unit.interner.resolve(strukt.name).to_owned();
    let mut param_names = ParamNames::new();
    let methods = strukt
        .methods
        .iter()
        .map(|method| {
            let method_name = unit.interner.resolve(method.func.name).to_owned();
            let (callable, names) = snapshot_struct_method(method, unit);
            param_names.insert(format!("{struct_name}.{method_name}"), names);
            InterfaceMethodExport {
                name: method_name,
                callable,
                visibility: radix_module::semantic::passes::visibility_annotation::hir_member_visibility(
                    &method.annotations,
                    &unit.interner,
                ),
                unavailable: Vec::new(),
            }
        })
        .collect();
    (
        InterfaceStructExport {
            is_json: annotations
                .iter()
                .any(|annotation| unit.interner.resolve(annotation.family) == "json"),
            implements: Vec::new(),
            name: struct_name,
            params: interface_generic_params(&strukt.type_params, &unit.interner),
            fields,
            methods,
            annotation_contract: None,
        },
        param_names,
    )
}

fn snapshot_struct_method(method: &HirMethod, unit: &AnalyzedModule) -> (InterfaceCallable, Vec<String>) {
    let ret = method
        .func
        .ret_ty
        .unwrap_or_else(|| unit.types.primitive(Primitive::Void));
    snapshot_fn_callable(&method.func, unit, ret)
}

fn snapshot_interface(interface: &HirInterface, unit: &AnalyzedModule) -> (InterfaceNominalExport, ParamNames) {
    let interface_name = unit.interner.resolve(interface.name).to_owned();
    let mut param_names = ParamNames::new();
    let methods = interface
        .methods
        .iter()
        .map(|method| {
            let ret = method
                .ret_ty
                .unwrap_or_else(|| unit.types.primitive(Primitive::Void));
            let sig = FuncSig {
                type_params: Vec::new(),
                params: method
                    .params
                    .iter()
                    .map(|param| ParamType {
                        ty: param.ty,
                        mode: param_mode(param.mode),
                        optional: param.optional,
                        sponte: param.sponte,
                    })
                    .collect(),
                ret,
                err: method.err_ty,
                is_async: false,
                is_generator: false,
                is_capturing: false,
                is_pure: false,
                is_readonly: false,
                is_static: false,
            };
            let callable = snapshot_interface_callable_with_resolver(&sig, &unit.types, &unit.interner, &unit.resolver)
                .expect("snapshot interface method");
            let method_name = unit.interner.resolve(method.name).to_owned();
            param_names.insert(
                format!("{interface_name}.{method_name}"),
                method
                    .params
                    .iter()
                    .map(|p| unit.interner.resolve(p.name).to_owned())
                    .collect(),
            );
            InterfaceMethodExport {
                name: method_name,
                callable,
                visibility: radix_module::syntax::MemberVisibility::Public,
                unavailable: Vec::new(),
            }
        })
        .collect();
    // No enum-variant snapshot helper exists; variants stay empty (identity-only surface).
    (
        InterfaceNominalExport {
            name: interface_name,
            params: interface_generic_params(&interface.type_params, &unit.interner),
            methods,
            variants: Vec::new(),
            shared_fields: Vec::new(),
            radix_contract: None,
        },
        param_names,
    )
}

fn interface_generic_params(
    params: &[HirTypeParam],
    interner: &radix_module::lexer::Interner,
) -> Vec<InterfaceGenericParam> {
    params
        .iter()
        .map(|param| InterfaceGenericParam::new(interner.resolve(param.name), param.kind))
        .collect()
}

fn render_generic_params(params: &[InterfaceGenericParam]) -> String {
    if params.is_empty() {
        return String::new();
    }
    let rendered: Vec<String> = params
        .iter()
        .map(|param| match param.kind {
            radix_module::syntax::GenericParamKind::Size => {
                format!("magnitudo {}", param.name)
            }
            radix_module::syntax::GenericParamKind::Type => param.name.clone(),
            radix_module::syntax::GenericParamKind::Policy => format!("via {}", param.name),
        })
        .collect();
    format!("<{}>", rendered.join(", "))
}

fn param_mode(mode: HirParamMode) -> SemanticParamMode {
    match mode {
        HirParamMode::Owned | HirParamMode::Axis => SemanticParamMode::Owned,
        HirParamMode::Ref => SemanticParamMode::Ref,
        HirParamMode::Mut => SemanticParamMode::MutRef,
        HirParamMode::From => SemanticParamMode::Move,
    }
}

// ── rendering (canonical Faber declaration surface) ─────────────────────────

fn render_callable(callable: &InterfaceCallable, names: &[String], surface: &KeywordSurface) -> String {
    let mut out = String::new();
    if !callable.type_params.is_empty() {
        out.push('<');
        let rendered: Vec<&str> = callable
            .type_params
            .iter()
            .map(|param| param.name.as_str())
            .collect();
        out.push_str(&rendered.join(", "));
        out.push('>');
    }
    out.push('(');
    let params: Vec<String> = callable
        .params
        .iter()
        .enumerate()
        .map(|(idx, param)| {
            let name = names.get(idx).map_or("_", String::as_str);
            render_param(param, name, surface)
        })
        .collect();
    out.push_str(&params.join(", "));
    out.push(')');
    let posture = match (callable.is_async, callable.is_generator) {
        (true, true) => Some(radix_lexer::KeywordId::Flumen),
        (true, false) => Some(radix_lexer::KeywordId::Fiet),
        (false, true) => Some(radix_lexer::KeywordId::Fiunt),
        (false, false) => None,
    };
    if let Some(posture) = posture {
        out.push(' ');
        out.push_str(surface.contextual_keyword(posture));
    }
    let ret = render_type(&callable.ret, surface);
    match &callable.err {
        Some(err) => {
            write!(&mut out, " → {ret} ⇥ {}", render_type(err, surface)).expect("writing to String cannot fail");
        }
        None if ret != "vacuum" => {
            write!(&mut out, " → {ret}").expect("writing to String cannot fail");
        }
        None => {}
    }
    out
}

fn render_param(param: &InterfaceParam, name: &str, surface: &KeywordSurface) -> String {
    let mode = match param.mode {
        SemanticParamMode::Owned => "",
        SemanticParamMode::Ref => "de ",
        SemanticParamMode::MutRef => "in ",
        SemanticParamMode::Move => "ex ",
    };
    format!("{mode}{} {name}", render_type(&param.ty, surface))
}

fn render_struct(strukt: &InterfaceStructExport, param_names: &ParamNames, surface: &KeywordSurface) {
    println!(
        "{} {} {{",
        surface.contextual_keyword(radix_lexer::KeywordId::Genus),
        strukt.name
    );
    for field in &strukt.fields {
        let marker = if field.required {
            ""
        } else if field.optional {
            " ?"
        } else {
            " ← _"
        };
        println!("    {}{}", render_type(&field.ty, surface), marker);
    }
    for method in &strukt.methods {
        let names = param_names
            .get(&format!("{}.{}", strukt.name, method.name))
            .map_or(&[][..], Vec::as_slice);
        println!(
            "    {} {}{}",
            surface.contextual_keyword(radix_lexer::KeywordId::Functio),
            method.name,
            render_callable(&method.callable, names, surface)
        );
    }
    println!("}}");
}

fn render_interface(nominal: &InterfaceNominalExport, param_names: &ParamNames, surface: &KeywordSurface) {
    println!(
        "{} {} {{",
        surface.contextual_keyword(radix_lexer::KeywordId::Implendum),
        nominal.name
    );
    for method in &nominal.methods {
        let names = param_names
            .get(&format!("{}.{}", nominal.name, method.name))
            .map_or(&[][..], Vec::as_slice);
        println!(
            "    {} {}{}",
            surface.contextual_keyword(radix_lexer::KeywordId::Functio),
            method.name,
            render_callable(&method.callable, names, surface)
        );
    }
    println!("}}");
}

fn render_type(snapshot: &InterfaceTypeSnapshot, surface: &KeywordSurface) -> String {
    match snapshot {
        InterfaceTypeSnapshot::Primitive(prim) => surface
            .type_surface(TypeBindingKind::Primitive(*prim))
            .to_owned(),
        InterfaceTypeSnapshot::TensorEdgePolicy(policy) => policy.latin().to_owned(),
        InterfaceTypeSnapshot::Array(elem) => format!(
            "{}<{}>",
            surface.type_surface(TypeBindingKind::Collection(CollectionKind::List)),
            render_type(elem, surface)
        ),
        InterfaceTypeSnapshot::Map(key, value) => format!(
            "{}<{}, {}>",
            surface.type_surface(TypeBindingKind::Collection(CollectionKind::Map)),
            render_type(key, surface),
            render_type(value, surface)
        ),
        InterfaceTypeSnapshot::Ledger(key, value) => format!(
            "{}<{}, {}>",
            surface.type_surface(TypeBindingKind::Collection(CollectionKind::Ledger)),
            render_type(key, surface),
            render_type(value, surface)
        ),
        InterfaceTypeSnapshot::Record(fields) => {
            let members: Vec<String> = fields
                .iter()
                .map(|(name, ty)| format!("{name}: {}", render_type(ty, surface)))
                .collect();
            format!("{{ {} }}", members.join(", "))
        }
        InterfaceTypeSnapshot::Set(elem) => format!(
            "{}<{}>",
            surface.type_surface(TypeBindingKind::Collection(CollectionKind::Set)),
            render_type(elem, surface)
        ),
        InterfaceTypeSnapshot::Heap(element, capacity, direction) => {
            let mut out = format!(
                "{}<{}",
                surface.type_surface(TypeBindingKind::Collection(CollectionKind::Heap)),
                render_type(element, surface)
            );
            if let Some(capacity) = capacity {
                write!(
                    out,
                    ", {} {}",
                    surface.keyword(radix_module::lexer::TokenKind::Magnitudo),
                    render_index(capacity)
                )
                .unwrap();
            }
            if direction.canonical_name() != "asc" {
                write!(
                    out,
                    ", {} {}",
                    surface.keyword(radix_module::lexer::TokenKind::Via),
                    surface.contextual_keyword(radix_module::lexer::KeywordId::Descendens)
                )
                .unwrap();
            }
            out.push('>');
            out
        }
        InterfaceTypeSnapshot::BoundedArray(_, _)
        | InterfaceTypeSnapshot::RangedArray { .. }
        | InterfaceTypeSnapshot::Queue(_)
        | InterfaceTypeSnapshot::BoundedQueue(_, _)
        | InterfaceTypeSnapshot::Stack(_)
        | InterfaceTypeSnapshot::BoundedStack(_, _)
        | InterfaceTypeSnapshot::Pages(_)
        | InterfaceTypeSnapshot::RangedInt { .. } => {
            format!("{snapshot:?}")
        }
        InterfaceTypeSnapshot::Promissum(inner) => format!(
            "{}<{}>",
            surface.type_surface(TypeBindingKind::Collection(CollectionKind::Promise)),
            render_type(inner, surface)
        ),
        InterfaceTypeSnapshot::PromissumFailable(inner, err) => format!(
            "{}<{} ⇥ {}>",
            surface.type_surface(TypeBindingKind::Collection(CollectionKind::Promise)),
            render_type(inner, surface),
            render_type(err, surface)
        ),
        InterfaceTypeSnapshot::Cursor(inner) => format!(
            "{}<{}>",
            surface.type_surface(TypeBindingKind::Collection(CollectionKind::Cursor)),
            render_type(inner, surface)
        ),
        InterfaceTypeSnapshot::AsyncCursor(inner, err) => format!(
            "async {}<{} ⇥ {}>",
            surface.type_surface(TypeBindingKind::Collection(CollectionKind::Cursor)),
            render_type(inner, surface),
            render_type(err, surface)
        ),
        InterfaceTypeSnapshot::Tensor(elem, index) => {
            format!("tensor<{}, [{}]>", render_type(elem, surface), render_index(index))
        }
        InterfaceTypeSnapshot::Vector(elem, index) => {
            format!("vector<{}, [{}]>", render_type(elem, surface), render_index(index))
        }
        InterfaceTypeSnapshot::Matrix(elem, index) => {
            format!("matrix<{}, [{}]>", render_type(elem, surface), render_index(index))
        }
        InterfaceTypeSnapshot::Sparsa(elem, index) => {
            format!("sparsa<{}, [{}]>", render_type(elem, surface), render_index(index))
        }
        InterfaceTypeSnapshot::Atomic(inner) => format!("atomica<{}>", render_type(inner, surface)),
        InterfaceTypeSnapshot::Intervallum(inner) => {
            format!("intervallum<{}>", render_type(inner, surface))
        }
        InterfaceTypeSnapshot::SizedNumeric(prim, width) => format!(
            "{}<{:?}>",
            render_type(&InterfaceTypeSnapshot::Primitive(*prim), surface),
            width
        ),
        InterfaceTypeSnapshot::ModularWord(_width) => surface
            .type_surface(TypeBindingKind::ModularWord)
            .to_owned(),
        InterfaceTypeSnapshot::SaturatingWord(_width) => surface
            .type_surface(TypeBindingKind::SaturatingWord)
            .to_owned(),
        InterfaceTypeSnapshot::PolicyFloat(policy, width) => format!(
            "{}<{}>",
            surface.type_surface(match policy {
                radix_types::FloatPolicy::Trapping => TypeBindingKind::TrappingWord,
                radix_types::FloatPolicy::Saturating => TypeBindingKind::SaturatingWord,
            }),
            width.faber_marker()
        ),
        InterfaceTypeSnapshot::Bits(width) => width.faber_marker().into_owned(),
        InterfaceTypeSnapshot::SizedInstans(precision) => format!("instans<{precision:?}>"),
        InterfaceTypeSnapshot::Option(inner) => {
            // Nullable type: the null constituent is the null *type* (design note).
            format!(
                "{} ∪ {}",
                render_type(inner, surface),
                surface.type_surface(TypeBindingKind::Primitive(Primitive::None))
            )
        }
        InterfaceTypeSnapshot::Ref(mutability, inner) => {
            let prefix = match mutability {
                SemanticMutability::Mutable => "&mut ",
                SemanticMutability::Immutable => "&",
                SemanticMutability::Own | SemanticMutability::Copy => "",
            };
            format!("{prefix}{}", render_type(inner, surface))
        }
        InterfaceTypeSnapshot::Func(callable) => format!("({})", render_callable(callable, &[], surface)),
        InterfaceTypeSnapshot::Param(name) => name.clone(),
        InterfaceTypeSnapshot::Applied(base, args) => {
            let args: Vec<String> = args
                .iter()
                .map(|a| render_applied_arg(a, surface))
                .collect();
            format!("{}<{}>", render_type(base, surface), args.join(", "))
        }
        InterfaceTypeSnapshot::Union(members) => {
            let members: Vec<String> = members.iter().map(|m| render_type(m, surface)).collect();
            members.join(" ∪ ")
        }
        InterfaceTypeSnapshot::Intersection(members) => {
            let members: Vec<String> = members.iter().map(|m| render_type(m, surface)).collect();
            members.join(" ∩ ")
        }
        InterfaceTypeSnapshot::Tuple(members) => {
            let members: Vec<String> = members.iter().map(|m| render_type(m, surface)).collect();
            format!("iuncta<{}>", members.join(", "))
        }
        InterfaceTypeSnapshot::BuiltinNominal(builtin) => match builtin {
            InterfaceBuiltinNominal::Sermo => "sermo".to_owned(),
            InterfaceBuiltinNominal::Scrinium => "scrinium".to_owned(),
            InterfaceBuiltinNominal::Meus => "meus".to_owned(),
            InterfaceBuiltinNominal::Tuus => "tuus".to_owned(),
            InterfaceBuiltinNominal::Status => "status".to_owned(),
        },
        InterfaceTypeSnapshot::Complex(elem) => {
            format!("complexus<{}>", render_type(elem, surface))
        }
        InterfaceTypeSnapshot::Nominal(nominal) => nominal.name.clone(),
        InterfaceTypeSnapshot::Point(space) => {
            format!(
                "{}<{}>",
                surface.contextual_keyword(radix_lexer::KeywordId::Punctum),
                render_space_ref(space, surface),
            )
        }
        InterfaceTypeSnapshot::Field { domain, element, layout } => {
            let layout_s = match layout {
                radix_module::syntax::FieldLayout::Compact => "compact",
                radix_module::syntax::FieldLayout::Masked => "masked",
            };
            format!(
                "field<{}, {}, {layout_s}>",
                render_space_ref(domain, surface),
                render_type(element, surface),
            )
        }
    }
}

fn render_space_ref(space: &radix_module::file_interface::InterfaceSpaceRef, surface: &KeywordSurface) -> String {
    match space {
        radix_module::file_interface::InterfaceSpaceRef::Named(nominal) => nominal.name.clone(),
        radix_module::file_interface::InterfaceSpaceRef::Specialize { base, args } => {
            let args: Vec<String> = args
                .iter()
                .map(|a| render_applied_arg(a, surface))
                .collect();
            format!("{}<{}>", render_space_ref(base, surface), args.join(", "))
        }
        radix_module::file_interface::InterfaceSpaceRef::Refine { base, .. } => render_space_ref(base, surface),
        radix_module::file_interface::InterfaceSpaceRef::Mapping { domain, codomain } => format!(
            "({} → {})",
            render_space_ref(domain, surface),
            render_space_ref(codomain, surface)
        ),
        radix_module::file_interface::InterfaceSpaceRef::Binary { left, op, right } => {
            let op_s = match op {
                radix_module::syntax::SpaceBinOp::Product => "×",
                radix_module::syntax::SpaceBinOp::Intersection => "∩",
                radix_module::syntax::SpaceBinOp::Union => "∪",
                radix_module::syntax::SpaceBinOp::Difference => "∖",
            };
            format!(
                "{} {op_s} {}",
                render_space_ref(left, surface),
                render_space_ref(right, surface)
            )
        }
        radix_module::file_interface::InterfaceSpaceRef::Relation { left, right } => {
            format!("({} ↔ {})", render_space_ref(left, surface), render_space_ref(right, surface))
        }
        radix_module::file_interface::InterfaceSpaceRef::Param { index } => {
            format!("param({index})")
        }
        radix_module::file_interface::InterfaceSpaceRef::Binder { op, domain, body, .. } => {
            let op_s = match op {
                radix_module::syntax::SpaceBinderOp::Sum => "∑",
                radix_module::syntax::SpaceBinderOp::Product => "∏",
            };
            format!(
                "{op_s} ∈ {} {{ {} }}",
                render_space_ref(domain, surface),
                render_space_ref(body, surface)
            )
        }
        radix_module::file_interface::InterfaceSpaceRef::BinderVar { depth } => {
            format!("var({depth})")
        }
    }
}

fn render_applied_arg(arg: &InterfaceAppliedArg, surface: &KeywordSurface) -> String {
    match arg {
        InterfaceAppliedArg::Type(ty) => render_type(ty, surface),
        InterfaceAppliedArg::Size(index) => render_index(index),
        InterfaceAppliedArg::Via(policy) => match policy {
            radix_module::file_interface::InterfacePolicyArg::Policy(name)
            | radix_module::file_interface::InterfacePolicyArg::Param(name) => {
                format!("{} {name}", surface.keyword(radix_module::lexer::TokenKind::Via))
            }
        },
    }
}

fn render_index(index: &InterfaceIndexSnapshot) -> String {
    match index {
        InterfaceIndexSnapshot::Literal(value) => value.to_string(),
        InterfaceIndexSnapshot::Param(name) => name.clone(),
        InterfaceIndexSnapshot::LengthRange { min, max, inclusive } => {
            let glyph = if *inclusive { "…" } else { "‥" };
            let high = max.map_or_else(
                || "∞".to_owned(),
                |value| (if *inclusive { value } else { value + 1 }).to_string(),
            );
            format!("{min} {glyph} {high}")
        }
        InterfaceIndexSnapshot::Affine { base, offset } => {
            let base = render_index(base);
            if *offset < 0 {
                format!("{base} - {}", offset.unsigned_abs())
            } else {
                format!("{base} + {offset}")
            }
        }
        InterfaceIndexSnapshot::Scale { base, factor } => format!("({}) * {factor}", render_index(base)),
        InterfaceIndexSnapshot::Divide { numerator, divisor } => format!("({}) / {divisor}", render_index(numerator)),
        InterfaceIndexSnapshot::Add { lhs, rhs } => format!("{} + {}", render_index(lhs), render_index(rhs)),
        InterfaceIndexSnapshot::Subtract { lhs, rhs } => format!("{} - {}", render_index(lhs), render_index(rhs)),
        InterfaceIndexSnapshot::RuntimeTensorParameterAxis { .. }
        | InterfaceIndexSnapshot::RuntimeTensorParameterFieldAxis { .. }
        | InterfaceIndexSnapshot::RuntimeListElementParameterAxis { .. }
        | InterfaceIndexSnapshot::RuntimeScalarParameter { .. } => "_".to_owned(),
        InterfaceIndexSnapshot::Tuple(members) => {
            let members: Vec<String> = members.iter().map(render_index).collect();
            members.join(", ")
        }
        InterfaceIndexSnapshot::Unspecified => "_".to_owned(),
    }
}

#[cfg(test)]
mod heap_test {
    use super::*;

    #[test]
    fn heap_signature_preview_uses_localized_direction_and_capacity() {
        let source = "+++\nlocale = \"en\"\n+++\nfn f(heap<signed, size 8, via desc> h) → void {}";
        let session = Session::new(Config::default().with_dev_locale_root());
        let unit = analyze_source(&session, "heap.fab", source, AnalyzeRequest::default()).unwrap();
        let (interface, _) = extract_interface(&unit);
        let pack = LocalePack::from_toml_path(radix_module::locale::workspace_locale_pack_path("de")).unwrap();
        let surface = KeywordSurface::new(&pack);
        let export = interface
            .exports
            .values()
            .find(|export| export.name == "f")
            .unwrap();
        let FileExportKind::Function(callable) = &export.kind else {
            panic!("function")
        };
        assert_eq!(
            render_type(&callable.params[0].ty, &surface),
            "heap<ganzzahl, größe 8, über absteigend>"
        );
    }
}
