//! Portable interface snapshots must preserve compiler-recognized radix contract roles
//! (`ordering`, `closing`, `sinking`) after portable HIR s-expression decoding clears
//! `HirAnnotation::raw_args`, which `role_from_hir` reads. The extraction-refusal
//! cases at the bottom pin the E1754 facts: code, span, and named arguments.

use super::{extract_callable_contracts, extract_file_interface_with_identity};
use crate::diagnostics::{Diagnostic, DiagnosticId, parse_arg_value};
use crate::driver::{AnalyzeRequest, Config, Session, analyze_source};
use crate::file_interface::FileExportKind;
use crate::hir::artifact::load_package_unit_sexp;
use crate::hir::serialize::from_analyzed;
use crate::locale::latin_locale_pack;

#[test]
fn family_exports_serialize_witnesses_and_reject_unmodeled_compositions() {
    let source = "\
space Team { axis unsigned id ∈ exclusive 2 }\n\
space Worker<size N>(point<Team> team) { axis unsigned slot ∈ exclusive N }\n\
space Staff = Worker<size 8>\n\
space Mixed = Staff × Team\n\
space Generic<space T>(point<T> item) { axis unsigned slot ∈ exclusive 2 }\n";
    let pack = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let session = Session::new(Config::default().with_resolved_locale_pack(pack));
    let analyzed = analyze_source(&session, "family.fab", source, AnalyzeRequest::default()).expect("analyze");

    let exported = extract_file_interface_with_identity(
        &analyzed,
        &[
            "Team".to_owned(),
            "Worker".to_owned(),
            "Staff".to_owned(),
            "Generic".to_owned(),
        ],
        "family.fab",
        None,
    )
    .expect("family declarations with checked SpaceFamilySpec must export");

    let Some(FileExportKind::Space(worker)) = exported.exports.get("Worker").map(|e| &e.kind) else {
        panic!("expected Worker space export");
    };
    assert_eq!(worker.value_params.len(), 1);
    assert!(worker.family.is_some());

    let Some(FileExportKind::Space(staff)) = exported.exports.get("Staff").map(|e| &e.kind) else {
        panic!("expected Staff partial alias export");
    };
    let staff_family = staff.family.as_ref().expect("Staff family metadata");
    assert_eq!(staff_family.root.name, "Worker");
    assert_eq!(staff_family.partial_args.len(), 1);

    let Some(FileExportKind::Space(generic)) = exported.exports.get("Generic").map(|e| &e.kind) else {
        panic!("expected Generic space export");
    };
    assert_eq!(generic.witness_kinds, vec![Some(radix_syntax::SpaceParamKind::Space)]);
    assert_eq!(generic.value_params.len(), 1);
    assert!(
        matches!(
            &generic.value_params[0].ty,
            crate::file_interface::InterfaceTypeSnapshot::Point(space)
                if matches!(
                    space.as_ref(),
                    crate::file_interface::InterfaceSpaceRef::Param { index: 0 }
                )
        ),
        "generic `space T` witness must serialize as positional Param {{ index: 0 }}, got {:?}",
        generic.value_params[0].ty
    );

    let error = extract_file_interface_with_identity(&analyzed, &["Mixed".to_owned()], "family.fab", None).unwrap_err();
    assert_eq!(error.diagnostic_id, Some(DiagnosticId::InterfaceExportUnrepresentable));
    assert!(format!("{error:?}").contains("FamilyWitnessUnsupported"), "{error:?}");
}

fn roundtrip_interface_contract_role(source: &str, interface_name: &str) -> Option<String> {
    let config = Config::default().with_locale_pack(latin_locale_pack());
    let session = Session::new(config);
    let analyzed =
        analyze_source(&session, "contract.fab", source, AnalyzeRequest::default()).expect("analyze contract source");
    let artifact = from_analyzed(&analyzed, "contract-hash", "contract.fab");
    let encoded = radix_hir_fhir::encode_sexp(&artifact).expect("encode portable HIR");
    let decoded = load_package_unit_sexp(&encoded).expect("decode portable HIR");

    let export_names = decoded
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f) => Some(f.name),
            radix_hir::HirItemKind::Struct(s) => Some(s.name),
            radix_hir::HirItemKind::Enum(e) => Some(e.name),
            radix_hir::HirItemKind::Interface(i) => Some(i.name),
            radix_hir::HirItemKind::TypeAlias(t) => Some(t.name),
            radix_hir::HirItemKind::Constant(c) => Some(c.name),
            radix_hir::HirItemKind::Space(s) => Some(s.name),
            radix_hir::HirItemKind::Schema(s) => Some(s.name),
            radix_hir::HirItemKind::Import(_) => None,
        })
        .map(|symbol| decoded.interner.resolve(symbol).to_owned())
        .collect::<Vec<_>>();
    let interface = extract_file_interface_with_identity(&decoded, &export_names, "contract.fab", None)
        .expect("extract file interface from decoded portable HIR");
    let export = interface
        .exports
        .get(interface_name)
        .expect("exported interface");
    let FileExportKind::Interface(nominal) = &export.kind else {
        panic!("expected interface export for {interface_name}");
    };
    nominal.radix_contract.clone()
}

#[test]
fn portable_hir_interface_snapshot_preserves_sinking_contract_role() {
    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
@ radix contract "sinking"
interface Sink<T> {
    fn sink(T item) → void ⇥ string
    fn flush() → void ⇥ string
}
"#;
    assert_eq!(roundtrip_interface_contract_role(source, "Sink").as_deref(), Some("sinking"));
}

#[test]
fn portable_hir_interface_snapshot_preserves_ordering_contract_role() {
    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
@ radix contract "ordering"
interface Orderable<T> {
    fn compare(T other) → signed
}
"#;
    assert_eq!(
        roundtrip_interface_contract_role(source, "Orderable").as_deref(),
        Some("ordering")
    );
}

#[test]
fn portable_hir_interface_snapshot_preserves_closing_contract_role() {
    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
@ radix contract "closing"
interface Closeable {
    fn close() → bool ⇥ string
}
"#;
    assert_eq!(
        roundtrip_interface_contract_role(source, "Closeable").as_deref(),
        Some("closing")
    );
}

// UNREPRESENTABLE EXPORT FACTS (E1754)
//
// `extract_file_interface_with_identity` refuses an export whose signature cannot
// cross a module boundary. The refusal must carry the offending declaration's
// span and name the export plus the identified piece (parameter and type), so
// the tests below assert code, span, and named arguments — never rendered prose.

/// Analyze one module and extract every public export, returning the extraction
/// refusal. Extraction failure is the diagnostic under test; analysis itself
/// must succeed so a shape error here is a bug, not the fixture.
fn unrepresentable_export_error(source: &str) -> Diagnostic {
    let config = Config::default().with_locale_pack(latin_locale_pack());
    let session = Session::new(config);
    let analyzed =
        analyze_source(&session, "boundary.fab", source, AnalyzeRequest::default()).expect("analyze boundary source");
    let export_names = analyzed
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f) => Some(f.name),
            radix_hir::HirItemKind::Enum(e) => Some(e.name),
            radix_hir::HirItemKind::Interface(i) => Some(i.name),
            _ => None,
        })
        .map(|symbol| analyzed.interner.resolve(symbol).to_owned())
        .collect::<Vec<_>>();
    let error = extract_file_interface_with_identity(&analyzed, &export_names, "boundary.fab", None)
        .expect_err("unrepresentable export must refuse extraction");
    assert_eq!(error.diagnostic_id, Some(DiagnosticId::InterfaceExportUnrepresentable));
    assert_eq!(error.code, Some("E1754"));
    error
}

/// The first named argument with `name`.
fn fact(diagnostic: &Diagnostic, name: &str) -> String {
    parse_arg_value(&diagnostic.args, name)
        .unwrap_or_else(|| panic!("diagnostic should carry the `{name}` argument; args = {:?}", diagnostic.args))
}

/// The byte range `needle` occupies in the fixture body must lie inside `span`.
/// Extraction spans are relative to the Faber body after the frontmatter.
fn span_covers(diagnostic: &Diagnostic, source: &str, needle: &str) {
    let Some(span) = diagnostic.span else {
        panic!("diagnostic should carry a source span");
    };
    let body = source
        .split("+++ faber\n")
        .nth(1)
        .expect("fixture body section");
    let start = u32::try_from(body.find(needle).expect("needle present in fixture")).expect("offset");
    assert!(
        span.start <= start && start + u32::try_from(needle.len()).expect("length") <= span.end,
        "span {span:?} should cover {needle:?} at {start}"
    );
}

/// A bounded-text value parameter is unrepresentable; the refusal names the
/// export, the parameter, and the offending type, and points at the parameter.
#[test]
fn unrepresentable_parameter_names_export_param_and_type_with_span() {
    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
fn tag(string[8] label) → void {
    return
}
"#;
    let diagnostic = unrepresentable_export_error(source);
    assert_eq!(fact(&diagnostic, "export"), "tag");
    assert_eq!(fact(&diagnostic, "parameter"), "label");
    // The canonical display spelling of a bounded text type (capacity 8).
    assert_eq!(fact(&diagnostic, "type"), "textus<size 8>");
    assert_eq!(parse_arg_value(&diagnostic.args, "field_default"), None);
    assert!(!fact(&diagnostic, "reason").is_empty(), "reason argument");
    span_covers(&diagnostic, source, "string[8] label");
}

/// An unrepresentable return type has no parameter fact; the refusal still
/// names the export and the offending type from the declaration's span.
#[test]
fn unrepresentable_return_type_names_export_and_type_from_declaration_span() {
    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
fn label() → string[8] {
    return "abcdefgh"
}
"#;
    let diagnostic = unrepresentable_export_error(source);
    assert_eq!(fact(&diagnostic, "export"), "label");
    assert_eq!(parse_arg_value(&diagnostic.args, "parameter"), None);
    assert_eq!(fact(&diagnostic, "type"), "textus<size 8>");
    span_covers(&diagnostic, source, "fn label");
}

/// An `implet` bound on a public generic names the type parameter and the
/// contract the bound requires.
#[test]
fn unrepresentable_generic_bound_names_type_parameter_and_contract() {
    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
interface Closeable {
    fn close() → void
}

@ public
fn shut<T implements Closeable>(T door) → void {
    return
}
"#;
    let diagnostic = unrepresentable_export_error(source);
    assert_eq!(fact(&diagnostic, "export"), "shut");
    assert_eq!(fact(&diagnostic, "parameter"), "T");
    assert!(fact(&diagnostic, "type").contains("Closeable"));
    span_covers(&diagnostic, source, "fn shut");
}

/// An unrepresentable enum payload type names the carrying enum as the export
/// and the variant as the member — never the variant alone as the export —
/// while the span stays on the enum declaration.
#[test]
fn unrepresentable_enum_payload_names_export_and_variant_member() {
    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
union Order {
    Pending { string[8] reference },
    Paid
}
"#;
    let diagnostic = unrepresentable_export_error(source);
    assert_eq!(fact(&diagnostic, "export"), "Order");
    assert_eq!(fact(&diagnostic, "member"), "Pending");
    span_covers(&diagnostic, source, "union Order");
}

/// A OneOf constraint whose option refuses the type snapshot refuses the
/// generic-parameter probe before any value parameter; the refusal names the
/// type parameter and the offending option instead of falling through to the
/// representable signature pieces.
#[test]
fn unrepresentable_oneof_constraint_names_type_parameter_and_option() {
    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
@ radix { param = T, allowed = string, allowed = string[8] }
fn pick<T>(T x) → T {
    return x
}
"#;
    let diagnostic = unrepresentable_export_error(source);
    assert_eq!(fact(&diagnostic, "export"), "pick");
    assert_eq!(fact(&diagnostic, "parameter"), "T");
    // The canonical display spelling of the refusing OneOf option.
    assert_eq!(fact(&diagnostic, "type"), "textus<size 8>");
    span_covers(&diagnostic, source, "fn pick");
}

/// A type default that refuses the portable snapshot names the default's type
/// when the constraint itself passes; an unconstrained parameter has no
/// constraint display to fall back on.
#[test]
fn unrepresentable_type_default_names_type_parameter_and_default() {
    let source = r#"+++ toml
locale = "en"

+++ faber
@ public
fn pick<T = string[8]>(T x) → T {
    return x
}
"#;
    let diagnostic = unrepresentable_export_error(source);
    assert_eq!(fact(&diagnostic, "export"), "pick");
    assert_eq!(fact(&diagnostic, "parameter"), "T");
    assert_eq!(fact(&diagnostic, "type"), "textus<size 8>");
    span_covers(&diagnostic, source, "fn pick");
}

/// A representable export still extracts cleanly, so the refusal stays tied to
/// the unrepresentable signature rather than the extraction machinery.
#[test]
fn representable_exports_still_extract() {
    let config = Config::default().with_locale_pack(latin_locale_pack());
    let session = Session::new(config);
    let analyzed = analyze_source(
        &session,
        "clean.fab",
        r#"+++ toml
locale = "en"

+++ faber
@ public
class Sandbox {
    mut string workdir = ""
}

@ public
fn close_sandbox(mut Sandbox box) → void {
    box.workdir ← ""
}
"#,
        AnalyzeRequest::default(),
    )
    .expect("analyze clean source");
    let export_names = analyzed
        .hir
        .items
        .iter()
        .filter_map(|item| match &item.kind {
            radix_hir::HirItemKind::Function(f) => Some(f.name),
            radix_hir::HirItemKind::Struct(s) => Some(s.name),
            _ => None,
        })
        .map(|symbol| analyzed.interner.resolve(symbol).to_owned())
        .collect::<Vec<_>>();
    let interface = extract_file_interface_with_identity(&analyzed, &export_names, "clean.fab", None)
        .expect("representable exports extract");
    assert!(interface.exports.contains_key("close_sandbox"));
    assert!(interface.exports.contains_key("Sandbox"));
    let contracts = extract_callable_contracts(&analyzed, &["close_sandbox".to_owned()], "clean.fab")
        .expect("callable contracts extract");
    assert_eq!(contracts.len(), 1);
    assert_eq!(contracts[0].name, "close_sandbox");
}

fn unrepresentable_route_error(source: &str) -> Diagnostic {
    let config = Config::default().with_locale_pack(latin_locale_pack());
    let session = Session::new(config);
    let analyzed =
        analyze_source(&session, "boundary.fab", source, AnalyzeRequest::default()).expect("analyze route source");
    let error = extract_file_interface_with_identity(&analyzed, &[], "boundary.fab", None)
        .expect_err("unrepresentable route must refuse extraction");
    assert_eq!(error.diagnostic_id, Some(DiagnosticId::InterfaceExportUnrepresentable));
    assert_eq!(error.code, Some("E1754"));
    error
}

#[test]
fn interface_snapshot_private_route_opener_refusal() {
    let source = r#"+++ toml
locale = "la"

+++ faber
@ ad '@demo/clock:now'
functio nunc() → signatus { redde 1 }
@ ad '@demo/log:write'
functio scribe(textus[8] s) { }
"#;
    let diagnostic = unrepresentable_route_error(source);
    assert_eq!(fact(&diagnostic, "export"), "@demo/log:write");
    assert_eq!(fact(&diagnostic, "member"), "scribe");
    assert_eq!(fact(&diagnostic, "parameter"), "s");
    assert_eq!(fact(&diagnostic, "type"), "textus<size 8>");
    span_covers(&diagnostic, source, "textus[8] s");
}

#[test]
fn interface_snapshot_private_route_reply_refusal() {
    let source = r#"+++ toml
locale = "la"

+++ faber
@ ad '@demo/clock:now'
functio nunc() → signatus { redde 1 }
@ ad '@demo/log:read'
functio lege() → textus[8] { redde "abcdefgh" }
"#;
    let diagnostic = unrepresentable_route_error(source);
    assert_eq!(fact(&diagnostic, "export"), "@demo/log:read");
    assert_eq!(fact(&diagnostic, "member"), "lege");
    assert_eq!(parse_arg_value(&diagnostic.args, "parameter"), None);
    assert_eq!(fact(&diagnostic, "type"), "textus<size 8>");
    span_covers(&diagnostic, source, "functio lege");
}

#[test]
fn sorted_map_portable_hir_preserves_generic_defaults_and_policy_sites() {
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../native/norma/src/sorted_map.fab");
    let source = std::fs::read_to_string(path).unwrap();
    let english = crate::locale::LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en")).unwrap();
    let session = Session::new(Config::default().with_resolved_locale_pack(english));
    let analyzed =
        analyze_source(&session, "sorted_map.fab", &source, AnalyzeRequest::default()).expect("analyze sorted_map");
    let names = vec!["SortedMap".to_owned()];
    let source_interface = extract_file_interface_with_identity(&analyzed, &names, "sorted_map.fab", None).unwrap();
    let params = |interface: &crate::file_interface::FileInterface| {
        let FileExportKind::Struct(item) = &interface.exports["SortedMap"].kind else {
            panic!("expected class")
        };
        item.params.clone()
    };
    let source_params = params(&source_interface);
    assert_eq!(source_params.len(), 3);
    assert_eq!(
        source_params[2].domain.as_deref(),
        Some(["asc".to_owned(), "desc".to_owned()].as_slice())
    );
    assert_eq!(
        source_params[2].default,
        Some(crate::file_interface::InterfaceGenericParamDefault::Via("asc".to_owned()))
    );
    assert!(!analyzed.types.forwarded_builtin_policy_words.is_empty());
    let encoded =
        radix_hir_fhir::sexp::encode_type_table_snapshot(&analyzed.types.snapshot(), &analyzed.interner).unwrap();
    let restored = radix_hir_fhir::sexp::decode_type_table(&encoded, &mut analyzed.interner.clone()).unwrap();
    assert_eq!(
        analyzed.types.forwarded_builtin_policy_words,
        restored.forwarded_builtin_policy_words
    );
    let simple =
        "+++ toml\nlocale = \"en\"\n+++ faber\n@ public\nclass SortedMap<K, V, via Dir ∈ [asc, desc] = asc> {}\n";
    let analyzed = analyze_source(&session, "simple.fab", simple, AnalyzeRequest::default()).unwrap();
    let artifact = from_analyzed(&analyzed, "hash", "simple.fab");
    let decoded = load_package_unit_sexp(&radix_hir_fhir::encode_sexp(&artifact).unwrap()).unwrap();
    let decoded_interface = extract_file_interface_with_identity(&decoded, &names, "simple.fab", None).unwrap();
    assert_eq!(source_params, params(&decoded_interface));
}

// SAME-MODULE LITERAL INTEGER CONSTANT FIELD DEFAULTS (#4013)

fn fhir_session() -> Session {
    let config = Config::default()
        .with_locale_pack(latin_locale_pack())
        .with_target(crate::codegen::Target::HirFhir);
    Session::new(config)
}

fn analyze_fhir(source: &str, name: &str) -> crate::driver::AnalyzedModule {
    analyze_source(&fhir_session(), name, source, AnalyzeRequest::default())
        .unwrap_or_else(|err| panic!("analyze {name} failed: {err:?}"))
}

fn analyze_consumer(
    source: &str,
    name: &str,
    file_interfaces: std::collections::BTreeMap<String, crate::file_interface::FileInterface>,
) -> crate::driver::AnalyzedModule {
    let session = Session::new(Config::default().with_locale_pack(latin_locale_pack()));
    analyze_source(
        &session,
        name,
        source,
        AnalyzeRequest {
            cli_program: None,
            contract: crate::driver::ModuleImportContract {
                file_interfaces,
                ..crate::driver::ModuleImportContract::default()
            },
        },
    )
    .unwrap_or_else(|err| panic!("analyze {name} failed: {err:?}"))
}

fn imported_field_default(
    interface: &crate::file_interface::FileInterface,
    class_name: &str,
    field_name: &str,
) -> (radix_hir::HirExpression, crate::semantic::TypeTable) {
    let FileExportKind::Struct(export) = &interface.exports[class_name].kind else {
        panic!("expected struct export `{class_name}`");
    };
    let field = export
        .fields
        .iter()
        .find(|f| f.name == field_name)
        .unwrap_or_else(|| panic!("expected field `{field_name}` on `{class_name}`"));
    let default = field
        .default
        .as_ref()
        .unwrap_or_else(|| panic!("expected default on `{class_name}.{field_name}`"));
    let mut types = crate::semantic::TypeTable::new();
    let mut interner = crate::lexer::Interner::new();
    let expr = default
        .import(&mut types, &mut interner, &crate::semantic::Resolver::new())
        .expect("import definition-free field default");
    (expr, types)
}

fn field_init_expr<'a>(
    analyzed: &'a crate::driver::AnalyzedModule,
    class_name: &str,
    field_name: &str,
) -> &'a radix_hir::HirExpression {
    analyzed
        .hir
        .items
        .iter()
        .find_map(|item| match &item.kind {
            radix_hir::HirItemKind::Struct(s) if analyzed.interner.resolve(s.name) == class_name => s
                .fields
                .iter()
                .find(|f| analyzed.interner.resolve(f.name) == field_name)
                .and_then(|f| f.init.as_ref()),
            _ => None,
        })
        .expect("class field initializer present")
}

fn field_init_expr_mut<'a>(
    analyzed: &'a mut crate::driver::AnalyzedModule,
    class_name: &str,
    field_name: &str,
) -> &'a mut radix_hir::HirExpression {
    let interner = &analyzed.interner;
    analyzed
        .hir
        .items
        .iter_mut()
        .find_map(|item| match &mut item.kind {
            radix_hir::HirItemKind::Struct(s) if interner.resolve(s.name) == class_name => s
                .fields
                .iter_mut()
                .find(|f| interner.resolve(f.name) == field_name)
                .and_then(|f| f.init.as_mut()),
            _ => None,
        })
        .expect("class field initializer present")
}

fn const_item_mut<'a>(
    analyzed: &'a mut crate::driver::AnalyzedModule,
    const_name: &str,
) -> (radix_hir::DefId, &'a mut radix_hir::HirConst) {
    let interner = &analyzed.interner;
    analyzed
        .hir
        .items
        .iter_mut()
        .find_map(|item| match &mut item.kind {
            radix_hir::HirItemKind::Constant(c) if interner.resolve(c.name) == const_name => Some((item.def_id, c)),
            _ => None,
        })
        .expect("const item present")
}

fn assert_tile_extraction_refused(analyzed: &crate::driver::AnalyzedModule, label: &str) -> Diagnostic {
    let error = match extract_file_interface_with_identity(analyzed, &["Tile".to_owned()], "types.fab", None) {
        Err(error) => error,
        Ok(_) => panic!("{label}: expected E1754 refusal"),
    };
    assert_eq!(
        error.diagnostic_id,
        Some(DiagnosticId::InterfaceExportUnrepresentable),
        "{label}"
    );
    assert_eq!(error.code, Some("E1754"), "{label}");
    assert_eq!(fact(&error, "export"), "Tile", "{label}");
    assert_eq!(fact(&error, "member"), "width", "{label}");
    assert_eq!(
        parse_arg_value(&error.args, "field_default").as_deref(),
        Some(""),
        "{label}: expected field_default cause marker; args = {:?}",
        error.args
    );
    assert_eq!(parse_arg_value(&error.args, "parameter"), None, "{label}");
    assert!(
        !error.message.contains("FieldDefaultUnsupported"),
        "{label}: raw Debug reason leaked into message: {}",
        error.message
    );
    error
}

/// An unsupported struct field default reports E1754 with the class export,
/// field member name, `field_default` cause marker, and field span, without
/// leaking raw `FileInterfaceError` `Debug` output into its message.
#[test]
fn unrepresentable_field_default_names_export_member_default_cause_and_span() {
    let source = r#"+++ toml
locale = "en"

+++ faber
fn initializer() → signed { return 16 }

@ public
class Tile {
    let signed width = initializer()
}
"#;
    let analyzed = analyze_fhir(source, "types.fab");
    let diagnostic = assert_tile_extraction_refused(&analyzed, "call field default");
    assert_eq!(fact(&diagnostic, "reason"), "FieldDefaultUnsupported");
    assert!(
        diagnostic.message.contains("Tile")
            && diagnostic.message.contains("width")
            && diagnostic.message.contains("default"),
        "expected class, member, and default cause in fallback message: {}",
        diagnostic.message
    );
    span_covers(&diagnostic, source, "let signed width = initializer()");

    // Verify callable-signature E1754 stays free of `field_default`.
    let callable_source = r#"+++ toml
locale = "en"

+++ faber
@ public
fn tag(string[8] label) → void {
    return
}
"#;
    let callable_diag = unrepresentable_export_error(callable_source);
    assert_eq!(fact(&callable_diag, "export"), "tag");
    assert_eq!(fact(&callable_diag, "parameter"), "label");
    assert_eq!(parse_arg_value(&callable_diag.args, "field_default"), None);
}

#[test]
fn same_module_int_const_field_default_snapshots_for_direct_and_indirect_consumers() {
    let producer_source = r#"+++ toml
locale = "en"

+++ faber
@ public
const signed DEFAULT_WIDTH = 16

@ public
const signed NEG_OFFSET = -4

@ public
class Tile {
    let signed width = DEFAULT_WIDTH
    let signed offset = NEG_OFFSET
}
"#;
    let analyzed = analyze_fhir(producer_source, "types.fab");
    let width_init = field_init_expr(&analyzed, "Tile", "width");
    let offset_init = field_init_expr(&analyzed, "Tile", "offset");
    assert!(
        matches!(width_init.kind, radix_hir::HirExpressionKind::Path(_)),
        "source-preserving FHIR keeps DEFAULT_WIDTH as Path"
    );
    assert!(
        matches!(offset_init.kind, radix_hir::HirExpressionKind::Path(_)),
        "source-preserving FHIR keeps NEG_OFFSET as Path"
    );
    let expected_id = width_init.id;
    let expected_span = width_init.span;
    let expected_offset_id = offset_init.id;
    let expected_offset_span = offset_init.span;

    let interface = extract_file_interface_with_identity(
        &analyzed,
        &["DEFAULT_WIDTH".to_owned(), "NEG_OFFSET".to_owned(), "Tile".to_owned()],
        "types.fab",
        None,
    )
    .expect("snapshot same-module literal int const defaults");

    let (width_expr, width_types) = imported_field_default(&interface, "Tile", "width");
    assert_eq!(width_expr.id, expected_id);
    assert_eq!(width_expr.span, expected_span);
    assert_eq!(
        width_expr.kind,
        radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(16))
    );
    assert!(matches!(
        width_expr.ty.map(|ty| width_types.get(ty)),
        Some(crate::semantic::Type::Primitive(
            crate::semantic::Primitive::Signed | crate::semantic::Primitive::Int
        ))
    ));

    let (offset_expr, _) = imported_field_default(&interface, "Tile", "offset");
    assert_eq!(offset_expr.id, expected_offset_id);
    assert_eq!(offset_expr.span, expected_offset_span);
    assert!(matches!(
        &offset_expr.kind,
        radix_hir::HirExpressionKind::Unary(radix_hir::HirUnOp::Neg, inner)
            if inner.kind == radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(4))
    ));

    // Indirect consumer only reads the exported constant.
    let draw = analyze_consumer(
        r#"+++ toml
locale = "en"

+++ faber
import from "./types" let shapes

@ public
fn width() → signed {
    return shapes.DEFAULT_WIDTH
}
"#,
        "draw.fab",
        std::collections::BTreeMap::from([("shapes".to_owned(), interface.clone())]),
    );
    let draw_dump = crate::mir::dump_analyzed_unit(draw.application_view()).expect("lower indirect consumer");
    assert!(draw_dump.contains("16"), "expected 16 in draw MIR:\n{draw_dump}");

    // Direct consumers construct defaulted and overridden Tiles while defining
    // a same-spelled local constant `DEFAULT_WIDTH = 99` that must never shadow
    // the producer's `16`.
    let consumer_dump = |body: &str, name: &str| {
        let unit = analyze_consumer(
            body,
            name,
            std::collections::BTreeMap::from([("shapes".to_owned(), interface.clone())]),
        );
        crate::mir::dump_analyzed_unit(unit.application_view())
            .unwrap_or_else(|err| panic!("lower {name} failed: {err:?}"))
    };
    let defaulted_dump = consumer_dump(
        r#"+++ toml
locale = "en"

+++ faber
import from "./types" let shapes

const signed DEFAULT_WIDTH = 99

fn defaulted_width() → signed {
    let shapes.Tile tile ← shapes.Tile {}
    return tile.width
}
"#,
        "defaulted_width.fab",
    );
    assert!(
        defaulted_dump.contains("const signed 16") && !defaulted_dump.contains("const signed 99"),
        "defaulted_width must use producer's 16, never consumer's 99:\n{defaulted_dump}"
    );
    let offset_dump = consumer_dump(
        r#"+++ toml
locale = "en"

+++ faber
import from "./types" let shapes

fn defaulted_offset() → signed {
    let shapes.Tile tile ← shapes.Tile {}
    return tile.offset
}
"#,
        "defaulted_offset.fab",
    );
    assert!(
        offset_dump.contains("const signed -4"),
        "defaulted_offset must use producer's -4:\n{offset_dump}"
    );
    let overridden_dump = consumer_dump(
        r#"+++ toml
locale = "en"

+++ faber
import from "./types" let shapes

const signed DEFAULT_WIDTH = 99

fn overridden_width() → signed {
    let shapes.Tile tile ← shapes.Tile { width ← 42 }
    return tile.width
}
"#,
        "overridden_width.fab",
    );
    assert!(
        overridden_dump.contains("const signed 42") && !overridden_dump.contains("const signed 99"),
        "overridden_width must use explicit 42:\n{overridden_dump}"
    );
}

#[test]
fn same_module_int_const_field_default_keeps_refusals() {
    let base = r#"+++ toml
locale = "en"

+++ faber
@ public
const signed DEFAULT_WIDTH = 16

@ public
class Tile {
    let signed width = DEFAULT_WIDTH
}
"#;

    // 1. Call expression in field default.
    let call_src = r#"+++ toml
locale = "en"

+++ faber
fn compute() → signed {
    return 16
}

@ public
class Tile {
    let signed width = compute()
}
"#;
    assert_tile_extraction_refused(&analyze_fhir(call_src, "types.fab"), "call field default");

    // 2. Non-literal / unfolded constant initializer.
    let mut non_literal = analyze_fhir(base, "types.fab");
    {
        let (_, konst) = const_item_mut(&mut non_literal, "DEFAULT_WIDTH");
        konst.value.kind = radix_hir::HirExpressionKind::Binary(
            radix_hir::HirBinOp::Add,
            Box::new(konst.value.clone()),
            Box::new(konst.value.clone()),
        );
    }
    assert_tile_extraction_refused(&non_literal, "non-literal constant initializer");

    // 3. Mutable constant.
    let mut mutable = analyze_fhir(base, "types.fab");
    let (_, konst) = const_item_mut(&mut mutable, "DEFAULT_WIDTH");
    konst.mutable = true;
    assert_tile_extraction_refused(&mutable, "mutable constant");

    // 4. Unchecked constant (missing konst.ty, value.ty, statica, or init.ty).
    let mut no_const_ty = analyze_fhir(base, "types.fab");
    const_item_mut(&mut no_const_ty, "DEFAULT_WIDTH").1.ty = None;
    assert_tile_extraction_refused(&no_const_ty, "missing constant type");

    let mut no_value_ty = analyze_fhir(base, "types.fab");
    const_item_mut(&mut no_value_ty, "DEFAULT_WIDTH").1.value.ty = None;
    assert_tile_extraction_refused(&no_value_ty, "missing constant value type");

    let mut no_statica = analyze_fhir(base, "types.fab");
    const_item_mut(&mut no_statica, "DEFAULT_WIDTH").1.statica = None;
    assert_tile_extraction_refused(&no_statica, "missing statica witness");

    let mut no_init_ty = analyze_fhir(base, "types.fab");
    field_init_expr_mut(&mut no_init_ty, "Tile", "width").ty = None;
    assert_tile_extraction_refused(&no_init_ty, "missing field init type");

    // 5. Mismatched / non-signed-integer constant types.
    let unsigned_src = r#"+++ toml
locale = "en"

+++ faber
@ public
const unsigned DEFAULT_WIDTH = 16

@ public
class Tile {
    let unsigned width = DEFAULT_WIDTH
}
"#;
    assert_tile_extraction_refused(&analyze_fhir(unsigned_src, "types.fab"), "unsigned constant");

    let mut mismatched = analyze_fhir(base, "types.fab");
    let i32_ty = mismatched
        .types
        .sized_numeric(crate::semantic::Primitive::Int, crate::semantic::NumericWidth::I32);
    const_item_mut(&mut mismatched, "DEFAULT_WIDTH").1.ty = Some(i32_ty);
    assert_tile_extraction_refused(&mismatched, "mismatched constant width");

    // 6. Unmapped path / cross-module DefId.
    let mut unmapped = analyze_fhir(base, "types.fab");
    field_init_expr_mut(&mut unmapped, "Tile", "width").kind =
        radix_hir::HirExpressionKind::Path(radix_hir::DefId(9999));
    assert_tile_extraction_refused(&unmapped, "unmapped DefId path");
}

#[test]
fn same_module_int_const_field_default_updates_on_producer_rebuild() {
    let producer_template = |width: i64| {
        format!(
            r#"+++ toml
locale = "en"

+++ faber
@ public
const signed DEFAULT_WIDTH = {width}

@ public
class Tile {{
    let signed width = DEFAULT_WIDTH
}}
"#
        )
    };
    let consumer_src = r#"+++ toml
locale = "en"

+++ faber
import from "./types" let shapes

fn make_width() → signed {
    let shapes.Tile tile ← shapes.Tile {}
    return tile.width
}
"#;

    let v1 = analyze_fhir(&producer_template(16), "types.fab");
    let iface_v1 =
        extract_file_interface_with_identity(&v1, &["DEFAULT_WIDTH".to_owned(), "Tile".to_owned()], "types.fab", None)
            .expect("snapshot v1");
    let digest_v1 = crate::driver::portable_hir_interface_digest("./types", &iface_v1);
    let (expr_v1, _) = imported_field_default(&iface_v1, "Tile", "width");
    assert_eq!(
        expr_v1.kind,
        radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(16))
    );
    let consumer_v1 = analyze_consumer(
        consumer_src,
        "main.fab",
        std::collections::BTreeMap::from([("shapes".to_owned(), iface_v1)]),
    );
    let dump_v1 = crate::mir::dump_analyzed_unit(consumer_v1.application_view()).expect("lower consumer v1");
    assert!(
        dump_v1.contains("const signed 16"),
        "expected const signed 16 in v1 consumer MIR:\n{dump_v1}"
    );

    let v2 = analyze_fhir(&producer_template(24), "types.fab");
    let iface_v2 =
        extract_file_interface_with_identity(&v2, &["DEFAULT_WIDTH".to_owned(), "Tile".to_owned()], "types.fab", None)
            .expect("snapshot v2");
    let digest_v2 = crate::driver::portable_hir_interface_digest("./types", &iface_v2);
    let (expr_v2, _) = imported_field_default(&iface_v2, "Tile", "width");
    assert_eq!(
        expr_v2.kind,
        radix_hir::HirExpressionKind::Literal(radix_hir::HirLiteral::Int(24))
    );
    assert_ne!(digest_v1, digest_v2, "interface digest must change from 16 to 24");

    let consumer_v2 = analyze_consumer(
        consumer_src,
        "main.fab",
        std::collections::BTreeMap::from([("shapes".to_owned(), iface_v2)]),
    );
    let dump_v2 = crate::mir::dump_analyzed_unit(consumer_v2.application_view()).expect("lower consumer v2");
    assert!(
        dump_v2.contains("const signed 24"),
        "expected const signed 24 in v2 consumer MIR:\n{dump_v2}"
    );
}
