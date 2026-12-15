//! `faber format` writes the canonical import binding clauses: a bare
//! `"path" name` import becomes the bare sugar when the name equals the
//! path-derived default, `let name` when it does not; `name as alias` and
//! `* as alias` become `let alias`; a `const a, b as c` member selector
//! becomes the braced `let { a, b as c }` pattern; and an explicit `let name`
//! that equals the default name is dropped. These run the exact in-process
//! canonical pipeline (`format_session` + `reemit_faber` +
//! `formatted_source_for_write`), so they need no built binary. The retired
//! tails stay parseable for the migration window, so the session must accept
//! the input while emitting the canonical forms.

#![cfg(feature = "hir-faber")]

use super::format::{format_session, formatted_source_for_write};
use radix::module::driver::reemit_faber;
use std::path::Path;

/// Format `source` once through the canonical CLI pipeline.
fn format_once(source: &str) -> String {
    let path = Path::new("import-clauses-probe.fab");
    let session = format_session(path, None, source).expect("format session");
    let result = reemit_faber(
        &session,
        session
            .config
            .locale_pack
            .as_ref()
            .expect("format emission locale pack"),
        "import-clauses-probe.fab",
        source,
    );
    assert!(
        result.success(),
        "canonical format failed: {:?}",
        result.diagnostics
    );
    formatted_source_for_write(path, source, &result.output.expect("output").code)
        .expect("format write pipeline")
}

/// Format `source` twice and require the second pass to change nothing.
fn format_idempotent(source: &str) -> String {
    let once = format_once(source);
    let twice = format_once(&once);
    assert_eq!(once, twice, "format(format(x)) must equal format(x)");
    once
}

#[test]
fn format_rewrites_retired_import_tails_to_the_canonical_clauses() {
    let retired = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "import from \"norma:text\" text\n",
        "import from \"norma:console\" console as cons\n",
        "import from \"norma:json\" * as data\n",
        "import from \"norma:toml\" const parse, stringify as render\n",
        "import from \"norma:math\" let math\n",
        "import from \"norma:time\" let { render as clock }\n",
        "\n",
        "main {\n",
        "}\n",
    );
    let expected = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "import from \"norma:text\"\n",
        "\n",
        "import from \"norma:console\" let cons\n",
        "\n",
        "import from \"norma:json\" let data\n",
        "\n",
        "import from \"norma:toml\" let { parse, stringify as render }\n",
        "\n",
        "import from \"norma:math\"\n",
        "\n",
        "import from \"norma:time\" let { render as clock }\n",
        "\n",
        "main {\n",
        "}\n",
    );
    assert_eq!(format_idempotent(retired), expected);
}

#[test]
fn format_keeps_a_chosen_binding_and_rewrites_the_record_form_to_sugar() {
    // A chosen name that differs from the default stays `let`; the braced
    // record form is a reader surface and is emitted as the sugar tail.
    let authored = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "import from \"norma:text\"\n",
        "import from \"norma:json\" let decoder\n",
        "import { from = \"norma:time\" }\n",
        "\n",
        "main {\n",
        "}\n",
    );
    let expected = concat!(
        "+++ toml\n",
        "locale = \"en\"\n",
        "\n",
        "+++ faber\n",
        "import from \"norma:text\"\n",
        "\n",
        "import from \"norma:json\" let decoder\n",
        "\n",
        "import from \"norma:time\"\n",
        "\n",
        "main {\n",
        "}\n",
    );
    assert_eq!(format_idempotent(authored), expected);
}
