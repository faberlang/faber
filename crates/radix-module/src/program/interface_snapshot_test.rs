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

#[test]
fn interface_snapshot_local_integer_default() {
    let config = Config::default()
        .with_locale_pack(latin_locale_pack())
        .with_target(crate::codegen::Target::HirFhir);
    let session = Session::new(config);
    for value in [16, 24] {
        let source = format!(
            "+++ toml\nlocale = \"en\"\n\n+++ faber\nconst signed NOISE = 77\nconst signed DEFAULT_WIDTH = {value}\n@ public\nclass Tile {{\n let signed width = DEFAULT_WIDTH\n}}\n"
        );
        let analyzed =
            analyze_source(&session, "types.fab", &source, AnalyzeRequest::default()).expect("analyze producer");
        let interface = extract_file_interface_with_identity(&analyzed, &["Tile".to_owned()], "types.fab", None)
            .expect("snapshot default");
        let FileExportKind::Struct(tile) = &interface.exports["Tile"].kind else {
            panic!("expected struct")
        };
        let default = tile.fields[0].default.as_ref().expect("default");
        let text = format!("{default:?}");
        assert!(text.contains(&format!("Int({value})")), "{text}");
    }
}
