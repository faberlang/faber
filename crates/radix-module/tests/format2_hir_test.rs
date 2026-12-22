#![cfg(feature = "hir-fhir")]

//! Format 2 HIR encoder integration tests for analyzed standalone fixtures.

use radix_hir_fhir::HirArtifactError;
use radix_module::codegen::Target;
use radix_module::driver::{AnalyzeRequest, Config, Session, analyze_source};
use radix_module::hir::serialize::from_analyzed;
use radix_sexp::sexp::Sexp;

const PLAIN_FIXTURE: &str = include_str!("fixtures/hir_artifact/format2/plain.fab");
const RATIONAL_FIXTURE: &str = include_str!("fixtures/hir_artifact/format2/rational.fab");

const FIXTURE_ROOT_SECTIONS: &[&str] = &[
    "analysis-stamp",
    "callable-discipline",
    "function-facts",
    "gpu-builtins",
    "interner",
    "kernel-eligibility",
    "module",
    "presentation",
    "provenance",
    "resolved-uses",
    "resolver",
    "source",
    "type-table",
];

fn analyze_fixture(name: &str, source: &str) -> radix_hir_fhir::HirArtifact {
    let session = Session::new(Config::default().with_target(Target::HirFhir));
    let unit = analyze_source(&session, name, source, AnalyzeRequest::default())
        .unwrap_or_else(|errors| panic!("fixture {name} must analyze: {errors:?}"));
    let relative_path = format!("fixtures/hir_artifact/format2/{name}");
    from_analyzed(&unit, "fixture-hash", &relative_path)
}

fn parse_root(text: &str) -> Vec<Sexp> {
    match radix_hir_fhir::sexp::parse_text(text).expect("format 2 output parses") {
        Sexp::List(items) => items,
        other => panic!("expected root list, got {other:?}"),
    }
}

fn root_section<'a>(root: &'a [Sexp], tag: &str) -> &'a Sexp {
    root.iter()
        .skip(3)
        .find(|section| {
            matches!(
                section,
                Sexp::List(items)
                    if matches!(items.first(), Some(Sexp::Symbol(head)) if head == tag)
            )
        })
        .unwrap_or_else(|| panic!("missing root section {tag}"))
}

fn field<'a>(record: &'a Sexp, key: &str) -> Option<&'a Sexp> {
    let Sexp::List(items) = record else {
        panic!("expected record list");
    };
    items.iter().skip(1).find_map(|entry| {
        let Sexp::List(pair) = entry else {
            panic!("expected key/value entry");
        };
        match pair.as_slice() {
            [Sexp::Symbol(actual), value] if actual == key => Some(value),
            _ => None,
        }
    })
}

fn field_keys(record: &Sexp) -> Vec<&str> {
    let Sexp::List(items) = record else {
        panic!("expected record list");
    };
    items
        .iter()
        .skip(1)
        .map(|entry| {
            let Sexp::List(pair) = entry else {
                panic!("expected key/value entry");
            };
            match pair.first() {
                Some(Sexp::Symbol(key)) => key.as_str(),
                other => panic!("expected symbol key, got {other:?}"),
            }
        })
        .collect()
}

fn list_items_for<'a>(record: &'a Sexp, key: &str) -> &'a [Sexp] {
    let Some(Sexp::List(items)) = field(record, key) else {
        panic!("missing list field {key}");
    };
    items
}

fn node_args(node: &Sexp) -> &[Sexp] {
    match node {
        Sexp::List(items) => &items[1..],
        other => panic!("expected node list, got {other:?}"),
    }
}

fn find_node<'a>(value: &'a Sexp, tag: &str) -> Option<&'a Sexp> {
    match value {
        Sexp::List(items) => {
            if matches!(items.first(), Some(Sexp::Symbol(head)) if head == tag) {
                return Some(value);
            }
            items.iter().find_map(|item| find_node(item, tag))
        }
        _ => None,
    }
}

fn sorted_unique(keys: &[&str]) -> bool {
    keys.windows(2)
        .all(|pair| pair[0].as_bytes() < pair[1].as_bytes())
}

fn assert_sorted_record_keys(value: &Sexp, path: &str) {
    if let Sexp::List(items) = value {
        if matches!(items.first(), Some(Sexp::Symbol(_))) && items.len() > 1 {
            let pairs = &items[1..];
            let all_pairs = pairs.iter().all(|entry| {
                matches!(
                    entry,
                    Sexp::List(pair)
                        if pair.len() == 2 && matches!(pair.first(), Some(Sexp::Symbol(_)))
                )
            });
            if all_pairs {
                let keys: Vec<&str> = pairs
                    .iter()
                    .map(|entry| match entry {
                        Sexp::List(pair) => match pair.first() {
                            Some(Sexp::Symbol(key)) => key.as_str(),
                            _ => panic!("expected symbol key"),
                        },
                        _ => panic!("expected key/value entry"),
                    })
                    .collect();
                assert!(
                    sorted_unique(&keys),
                    "record keys must be strictly ascending at {path}: {keys:?}"
                );
            }
        }
        for (index, item) in items.iter().enumerate() {
            assert_sorted_record_keys(item, &format!("{path}/{index}"));
        }
    }
}

fn assert_no_meta(value: &Sexp) {
    if let Sexp::List(items) = value {
        assert!(
            !matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "meta"),
            "format 2 must not emit a (meta ...) node"
        );
        for item in items {
            assert_no_meta(item);
        }
    }
}

fn root_section_tags(root: &[Sexp]) -> Vec<&str> {
    root[3..]
        .iter()
        .map(|section| match section {
            Sexp::List(items) => match items.first() {
                Some(Sexp::Symbol(tag)) => tag.as_str(),
                other => panic!("missing section tag, got {other:?}"),
            },
            other => panic!("expected section record, got {other:?}"),
        })
        .collect()
}

fn assert_header(root: &[Sexp], requires: &[&str]) {
    assert!(matches!(root.first(), Some(Sexp::Symbol(head)) if head == "hir"));
    assert!(matches!(
        root.get(1),
        Some(Sexp::List(format)) if format.as_slice() == [
            Sexp::Symbol("format".into()),
            Sexp::Uint(2),
            Sexp::Uint(0),
        ]
    ));
    assert!(matches!(
        root.get(2),
        Some(Sexp::List(requires_row)) if requires_row.len() == 2
            && matches!(requires_row.first(), Some(Sexp::Symbol(head)) if head == "requires")
            && matches!(requires_row.get(1), Some(Sexp::List(tags))
                if tags.len() == requires.len()
                    && tags.iter().zip(requires).all(|(tag, expected)| matches!(tag, Sexp::Symbol(symbol) if symbol == expected)))
    ));
}

#[test]
fn plain_fixture_encodes_format2_header_and_keyed_records() {
    let artifact = analyze_fixture("plain.fab", PLAIN_FIXTURE);
    let text = radix_hir_fhir::encode_format2_sexp(&artifact).expect("plain fixture encodes");
    assert!(text.contains("(format 2 0)"));
    assert!(text.contains("(requires ())"));
    assert!(!text.contains("(meta"));
    let parsed = radix_hir_fhir::sexp::parse_text(&text).expect("parses");
    assert_sorted_record_keys(&parsed, "hir");
    assert_no_meta(&parsed);
    assert!(!text.contains("(display-tokens"), "default English display tokens stay omitted");
    assert!(
        !text.contains("(resolved-generic-calls"),
        "empty generic call tables stay omitted"
    );

    let root = parse_root(&text);
    assert_header(&root, &[]);
    let tags = root_section_tags(&root);
    assert_eq!(tags, FIXTURE_ROOT_SECTIONS);
    assert!(sorted_unique(&tags));

    let stamp = root_section(&root, "analysis-stamp");
    assert_eq!(field_keys(stamp), vec!["value"]);
    assert!(matches!(field(stamp, "value"), Some(Sexp::Uint(value)) if *value > 0));

    let source = root_section(&root, "source");
    assert_eq!(field_keys(source), vec!["content-hash", "path"]);

    let module = root_section(&root, "module");
    assert_eq!(field_keys(module), vec!["items"]);
    let item = &list_items_for(module, "items")[0];
    assert_eq!(field_keys(item), vec!["def", "id", "kind", "span"]);
    let function = field(item, "kind").expect("function item kind");
    assert_eq!(field_keys(function), vec!["body", "name", "parameters", "ret-ty"]);
    assert!(matches!(field(function, "name"), Some(Sexp::Str(name)) if name == "add"));
    let parameter = &list_items_for(function, "parameters")[0];
    assert_eq!(field_keys(parameter), vec!["def", "name", "span", "ty"]);
    assert!(matches!(field(parameter, "name"), Some(Sexp::Str(name)) if name == "a"));

    let block = field(function, "body").expect("function body");
    let statements = list_items_for(block, "statements");
    assert_eq!(field_keys(&statements[0]), vec!["id", "kind", "span"]);
    let local = field(&statements[0], "kind").expect("local statement kind");
    assert_eq!(field_keys(local), vec!["def", "init", "name", "ty"]);
    assert!(matches!(field(local, "name"), Some(Sexp::Str(name)) if name == "sum"));
    let init = field(local, "init").expect("local init");
    assert_eq!(field_keys(init), vec!["id", "kind", "span", "ty"]);
    let conversion = field(init, "kind").expect("conversion kind");
    assert!(
        matches!(conversion, Sexp::List(items) if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "conversion"))
    );
    let binary = find_node(&parsed, "binary").expect("binary expression kind");
    assert!(matches!(
        node_args(binary).first(),
        Some(Sexp::Symbol(op)) if op == "add"
    ));
    assert!(find_node(&parsed, "path").is_some());

    let presentation = root_section(&root, "presentation");
    let trivia = field(presentation, "trivia").expect("trivia record");
    assert_eq!(field_keys(trivia), vec!["attachments", "block-ends", "owners", "program-end"]);
    let owner = &list_items_for(trivia, "owners")[0];
    assert_eq!(field_keys(owner), vec!["id", "kind", "semantic"]);
    assert!(matches!(
        field(owner, "semantic"),
        Some(Sexp::List(items)) if matches!(items.as_slice(), [Sexp::Symbol(tag), Sexp::Uint(0)] if tag == "hir-id")
    ));
    let end_owner = &list_items_for(trivia, "owners")[2];
    assert_eq!(field_keys(end_owner), vec!["id", "kind"]);
    let attachment = &list_items_for(trivia, "attachments")[0];
    assert_eq!(field_keys(attachment), vec!["anchor", "leading"]);
    let leading = list_items_for(attachment, "leading");
    assert!(matches!(
        leading[0],
        Sexp::List(ref items) if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "newline")
    ));
    let block_end = &list_items_for(trivia, "block-ends")[0];
    assert_eq!(field_keys(block_end), vec!["id", "span"]);
    let program_end = field(trivia, "program-end").expect("program end");
    assert_eq!(field_keys(program_end), vec!["id", "span"]);
    let authored = &list_items_for(presentation, "authored-types")[0];
    assert_eq!(field_keys(authored), vec!["form", "site"]);
    let form = field(authored, "form").expect("authored form");
    assert_eq!(field_keys(form), vec!["head", "ty"]);
    assert!(matches!(
        field(form, "head"),
        Some(Sexp::List(items)) if matches!(items.as_slice(), [Sexp::Symbol(tag), Sexp::Uint(0)] if tag == "semantic")
    ));
    let site = field(authored, "site").expect("authored site");
    assert_eq!(field_keys(site), vec!["owner", "slot"]);
    let slot = field(site, "slot").expect("type slot");
    assert_eq!(field_keys(slot), vec!["kind", "ordinal"]);
    assert!(matches!(
        field(slot, "kind"),
        Some(Sexp::Symbol(kind)) if kind == "parameter"
    ));

    let facts = root_section(&root, "function-facts");
    let entry = &list_items_for(facts, "entries")[0];
    assert_eq!(field_keys(entry), vec!["def", "fact"]);
    let fact = field(entry, "fact").expect("fact record");
    assert_eq!(field_keys(fact), vec!["parameters"]);
    let param_mode = &list_items_for(fact, "parameters")[0];
    assert_eq!(field_keys(param_mode), vec!["def", "mode"]);
    assert!(matches!(
        field(param_mode, "mode"),
        Some(Sexp::Symbol(mode)) if mode == "owned"
    ));

    let uses = root_section(&root, "resolved-uses");
    let use_row = &list_items_for(uses, "uses")[0];
    assert_eq!(field_keys(use_row), vec!["enclosing", "key", "kind", "local"]);
    assert!(matches!(
        field(use_row, "kind"),
        Some(Sexp::Symbol(kind)) if kind == "path"
    ));

    let eligibility = root_section(&root, "kernel-eligibility");
    let elig = &list_items_for(eligibility, "functions")[0];
    assert_eq!(field_keys(elig), vec!["def", "reasons", "status"]);
    assert!(matches!(
        field(elig, "status"),
        Some(Sexp::Symbol(status)) if status == "rejected"
    ));
    assert!(find_node(&parsed, "outside").is_some());
    assert!(find_node(&parsed, "legality").is_some());
    let diag = find_node(&parsed, "diag").expect("legality diagnostic");
    assert_eq!(field_keys(diag), vec!["args", "code", "span"]);
    assert!(find_node(&parsed, "arg").is_some());

    let gpu = root_section(&root, "gpu-builtins");
    let builtin = &list_items_for(gpu, "builtins")[0];
    assert_eq!(field_keys(builtin), vec!["def", "name"]);

    let provenance = root_section(&root, "provenance");
    let row = &list_items_for(provenance, "functions")[0];
    assert_eq!(field_keys(row), vec!["function", "returned-borrow"]);
    assert!(matches!(
        field(row, "returned-borrow"),
        Some(Sexp::List(items)) if matches!(items.as_slice(), [Sexp::Symbol(tag)] if tag == "borrow-none")
    ));

    let discipline = root_section(&root, "callable-discipline");
    let row = &list_items_for(discipline, "rows")[0];
    assert_eq!(field_keys(row), vec!["key", "settled-pure", "settled-static"]);

    let resolver = root_section(&root, "resolver");
    let conversions = list_items_for(resolver, "conversions");
    assert_eq!(conversions.len(), 2);
    assert_eq!(field_keys(&conversions[0]), vec!["builtin", "destination", "source", "span"]);
}

#[test]
fn rational_fixture_encodes_requires_and_rational_records() {
    let artifact = analyze_fixture("rational.fab", RATIONAL_FIXTURE);
    let text = radix_hir_fhir::encode_format2_sexp(&artifact).expect("rational fixture encodes");
    assert!(text.contains("(format 2 0)"));
    assert!(text.contains("(requires (rational-v1))"));
    assert!(!text.contains("(meta"));
    let parsed = radix_hir_fhir::sexp::parse_text(&text).expect("parses");
    assert_sorted_record_keys(&parsed, "hir");
    assert_no_meta(&parsed);

    let root = parse_root(&text);
    assert_header(&root, &["rational-v1"]);
    assert_eq!(root_section_tags(&root), FIXTURE_ROOT_SECTIONS);

    let table = root_section(&root, "type-table");
    let types = list_items_for(table, "types");
    assert!(
        types
            .iter()
            .any(|node| matches!(node, Sexp::List(items) if matches!(items.as_slice(), [Sexp::Symbol(tag)] if tag == "rational"))),
        "rational type constructor must travel compactly"
    );

    let module = root_section(&root, "module");
    let item = &list_items_for(module, "items")[0];
    let function = field(item, "kind").expect("function item kind");
    assert_eq!(field_keys(function), vec!["body", "name", "ret-ty"]);
    assert!(matches!(field(function, "name"), Some(Sexp::Str(name)) if name == "tenth"));
    let block = field(function, "body").expect("body");
    let local = field(&list_items_for(block, "statements")[0], "kind").expect("local");
    assert_eq!(field_keys(local), vec!["def", "init", "name", "ty"]);
    let init = field(local, "init").expect("init");
    let literal = field(init, "kind").expect("literal kind");
    assert!(matches!(
        literal,
        Sexp::List(items) if matches!(items.first(), Some(Sexp::Symbol(tag)) if tag == "literal")
    ));
    assert!(find_node(&parsed, "float-text").is_some());

    let facts = root_section(&root, "function-facts");
    let fact = field(&list_items_for(facts, "entries")[0], "fact").expect("fact");
    assert_eq!(field_keys(fact), [] as [&str; 0]);

    let discipline = root_section(&root, "callable-discipline");
    let row = &list_items_for(discipline, "rows")[0];
    assert_eq!(field_keys(row), vec!["key", "settled-pure"]);
}

#[test]
fn repeated_format2_serialization_is_byte_identical() {
    for (name, source) in [("plain.fab", PLAIN_FIXTURE), ("rational.fab", RATIONAL_FIXTURE)] {
        let artifact = analyze_fixture(name, source);
        let first = radix_hir_fhir::encode_format2_sexp(&artifact).expect("encodes");
        let second = radix_hir_fhir::encode_format2_sexp(&artifact).expect("encodes again");
        let third = radix_hir_fhir::encode_format2_sexp(&artifact).expect("encodes third time");
        assert_eq!(first, second, "{name}: repeated encodes differ");
        assert_eq!(first, third, "{name}: repeated encodes differ");
    }
}

fn assert_unsupported_source(name: &str, source: &str, fragments: &[&str]) {
    let artifact = analyze_fixture(name, source);
    let error =
        radix_hir_fhir::encode_format2_sexp(&artifact).expect_err("unsupported source must fail without fallback");
    assert!(
        matches!(error, HirArtifactError::MalformedSnapshot { kind: "format2", .. }),
        "{name}: expected format2 error, got {error:?}"
    );
    let message = error.to_string();
    assert!(message.contains("format 2 at "), "{message}");
    for fragment in fragments {
        assert!(message.contains(fragment), "{message}");
    }
    assert!(
        !message.contains("(artifact"),
        "no positional-record fallback may be emitted: {message}"
    );
}

#[test]
fn unsupported_sources_return_path_qualified_format2_errors() {
    assert_unsupported_source(
        "if.fab",
        "fn choose(signed a, signed b) → signed {\n\
         if a ≻ b {\n\
         return a\n\
         }\n\
         return b\n\
         }\n",
        &["hir/module/items[0]", "unsupported expression kind `if`"],
    );
    assert_unsupported_source(
        "loop.fab",
        "fn total() → signed {\n\
         mut signed sum ← 0\n\
         for exclusive 5 let i {\n\
         sum ← sum + i\n\
         }\n\
         return sum\n\
         }\n",
        &["hir/module/items[0]", "unsupported expression kind `for`"],
    );
    assert_unsupported_source(
        "struct.fab",
        "class Point {\n\
         let signed x\n\
         }\n\
         fn unused() → signed { return 0 }\n",
        &["hir/module/items[0]/kind", "unsupported item kind `struct`"],
    );
    assert_unsupported_source(
        "enum.fab",
        "union Color {\n\
         Red,\n\
         Blue\n\
         }\n\
         fn unused() → signed { return 0 }\n",
        &["hir/module/items[0]/kind", "unsupported item kind `enum`"],
    );
    assert_unsupported_source(
        "console.fab",
        "import from \"norma:console\" let { out }\n\
         fn unused() → signed { return 0 }\n",
        &["hir/module/items[0]/kind", "unsupported item kind `import`"],
    );
}
