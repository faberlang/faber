use crate::diagnostics::inspect_document;
use crate::semantic_tokens::{
    SemanticTokenModifiers, SemanticTokenType, encode_lsp_semantic_tokens,
    semantic_tokens_for_document,
};
use crate::source::LineIndex;
use radix_module::driver::Config;

fn token_at<'a>(
    source: &'a str,
    tokens: &[crate::semantic_tokens::SemanticToken],
    needle: &str,
    occurrence: usize,
) -> Option<crate::semantic_tokens::SemanticToken> {
    let mut search_from = 0usize;
    let mut found = None;
    for _ in 0..=occurrence {
        let rel = source[search_from..].find(needle)?;
        let abs = search_from + rel;
        found = Some(abs);
        search_from = abs + needle.len();
    }
    let start = found?;
    let end = start + needle.len();
    tokens
        .iter()
        .copied()
        .find(|t| t.span.start == start && t.span.end == end)
}

#[test]
fn highlights_en_dual_section_with_toml_comments_decorators_semantics_and_glyphs() {
    let source = "\
+++ toml
locale = \"en\"

+++ faber
# Compute area.
@ public
class Box {
    let signed width
}

@ public
fn double(signed input) → signed {
    return input * 2
}

+++ faber test
test \"checks double\" {
    let signed n ← double(21)
    assert n ≡ 42
}

+++ sexp hir
(artifact (header 1))
";
    let config = Config::default();
    let analysis = inspect_document("box.fab", source, &config, None);
    let tokens = semantic_tokens_for_document("box.fab", source, Some(&analysis.index), &config);

    // Section headers highlighted as Macro.
    assert_eq!(
        token_at(source, &tokens, "+++ toml", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Macro)
    );
    assert_eq!(
        token_at(source, &tokens, "+++ faber test", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Macro)
    );
    assert_eq!(
        token_at(source, &tokens, "+++ sexp hir", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Macro)
    );

    // TOML frontmatter key/value.
    assert_eq!(
        token_at(source, &tokens, "locale", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Property)
    );
    assert_eq!(
        token_at(source, &tokens, "\"en\"", 0).map(|t| t.token_type),
        Some(SemanticTokenType::String)
    );

    // Comment, decorator, keyword, class declaration, field, function, parameter, operator.
    assert_eq!(
        token_at(source, &tokens, "# Compute area.", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Comment)
    );
    assert_eq!(
        token_at(source, &tokens, "public", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Decorator)
    );
    assert_eq!(
        token_at(source, &tokens, "class", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Keyword)
    );
    let box_tok = token_at(source, &tokens, "Box", 0).expect("Box token");
    assert_eq!(box_tok.token_type, SemanticTokenType::Class);
    assert_eq!(box_tok.modifiers, SemanticTokenModifiers::DECLARATION);

    let width_tok = token_at(source, &tokens, "width", 0).expect("width token");
    assert_eq!(width_tok.token_type, SemanticTokenType::Property);
    assert_eq!(width_tok.modifiers, SemanticTokenModifiers::DECLARATION);

    let double_decl = token_at(source, &tokens, "double", 0).expect("double decl");
    assert_eq!(double_decl.token_type, SemanticTokenType::Function);
    assert_eq!(double_decl.modifiers, SemanticTokenModifiers::DECLARATION);

    // Parameter `input` classified as Parameter at both declaration and reference sites.
    let param_decl = token_at(source, &tokens, "input", 0).expect("param input decl");
    assert_eq!(param_decl.token_type, SemanticTokenType::Parameter);
    assert_eq!(param_decl.modifiers, SemanticTokenModifiers::DECLARATION);
    let param_ref = token_at(source, &tokens, "input", 1).expect("param input ref");
    assert_eq!(param_ref.token_type, SemanticTokenType::Parameter);
    assert_eq!(param_ref.modifiers, SemanticTokenModifiers::NONE);

    // Built-in type `signed` carries defaultLibrary modifier.
    let int_tok = token_at(source, &tokens, "signed", 0).expect("signed type");
    assert_eq!(int_tok.token_type, SemanticTokenType::Type);
    assert_eq!(int_tok.modifiers, SemanticTokenModifiers::DEFAULT_LIBRARY);

    // Faber Unicode glyphs (`→`, `←`, `≡`) highlight as Operator.
    assert_eq!(
        token_at(source, &tokens, "→", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Operator)
    );
    assert_eq!(
        token_at(source, &tokens, "←", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Operator)
    );
    assert_eq!(
        token_at(source, &tokens, "≡", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Operator)
    );

    // Call to `double` inside `+++ faber test` resolves semantically as Function (not declaration).
    let double_call = token_at(source, &tokens, "double", 2).expect("double call in test");
    assert_eq!(double_call.token_type, SemanticTokenType::Function);
    assert_eq!(double_call.modifiers, SemanticTokenModifiers::NONE);

    // Embedded `+++ sexp hir` head form `artifact` highlights as Keyword, number `1` as Number.
    assert_eq!(
        token_at(source, &tokens, "artifact", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Keyword)
    );

    // LSP delta encoding produces valid 5-integer tuples with UTF-16 lengths.
    let lines = LineIndex::new(source);
    let encoded = encode_lsp_semantic_tokens(&lines, &tokens);
    assert_eq!(encoded.len() % 5, 0);
    assert!(!encoded.is_empty());
}

#[test]
fn highlights_latin_locale_and_broken_code_without_flickering() {
    let latin_source = "\
+++ toml
locale = \"la\"

+++ faber
functio summa(signatus a, signatus b) → signatus {
    redde a + b
}
";
    let config = Config::default();
    let tokens = semantic_tokens_for_document("summa.fab", latin_source, None, &config);
    assert_eq!(
        token_at(latin_source, &tokens, "functio", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Keyword)
    );
    assert_eq!(
        token_at(latin_source, &tokens, "redde", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Keyword)
    );
    assert_eq!(
        token_at(latin_source, &tokens, "numerus", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Type)
    );

    // Broken / mid-keystroke code (no DocumentIndex) still highlights keywords, strings, numbers.
    let broken =
        "fn unfinished(signed x) → signed {\n    let string s ← \"hello\n    return 42 +\n";
    let broken_tokens = semantic_tokens_for_document("broken.fab", broken, None, &config);
    assert_eq!(
        token_at(broken, &broken_tokens, "fn", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Keyword)
    );
    assert_eq!(
        token_at(broken, &broken_tokens, "42", 0).map(|t| t.token_type),
        Some(SemanticTokenType::Number)
    );
}

#[test]
fn highlights_constants_width_sugars_and_imported_namespaces() {
    use crate::workspace::WorkspaceSession;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "radix-ide-semantic-tokens-{}-{stamp}",
        std::process::id()
    ));
    let src_dir = dir.join("src");
    fs::create_dir_all(&src_dir).expect("create src dir");
    fs::write(
        dir.join("faber.toml"),
        "[package]\nname = \"demo\"\nversion = \"0.1.0\"\n\n[paths]\nsource = \"src\"\n",
    )
    .expect("write manifest");

    let math_path = src_dir.join("math.fab");
    fs::write(
        &math_path,
        "@ public\nfn scale(f32 x) → f32 {\n    return x * 2.0\n}\n",
    )
    .expect("write math.fab");

    let main_path = src_dir.join("main.fab");
    let main_source = "\
import from \"./math\" let math

const f32 FACTOR = 2.0

@ public
fn compute(f32 input) → f32 {
    let f32 scaled ← math.scale(input)
    return scaled * FACTOR
}
";
    fs::write(&main_path, main_source).expect("write main.fab");

    let config = Config::default();
    let mut workspace = WorkspaceSession::new(config.clone(), None);
    let (_, doc) = workspace
        .analyze_file(&main_path)
        .expect("analyze main.fab");
    assert!(
        doc.diagnostics.is_empty(),
        "unexpected diagnostics: {:?}",
        doc.diagnostics
    );
    let tokens = semantic_tokens_for_document(
        &main_path.display().to_string(),
        main_source,
        Some(&doc.index),
        &config,
    );

    // Width sugar `f32` carries DEFAULT_LIBRARY.
    let f32_tok = token_at(main_source, &tokens, "f32", 0).expect("f32 type");
    assert_eq!(f32_tok.token_type, SemanticTokenType::Type);
    assert_eq!(f32_tok.modifiers, SemanticTokenModifiers::DEFAULT_LIBRARY);

    // `const FACTOR` has Variable + DECLARATION | READONLY; usage has READONLY.
    let const_decl = token_at(main_source, &tokens, "FACTOR", 0).expect("FACTOR decl");
    assert_eq!(const_decl.token_type, SemanticTokenType::Variable);
    assert_eq!(
        const_decl.modifiers,
        SemanticTokenModifiers::DECLARATION.union(SemanticTokenModifiers::READONLY)
    );
    let const_ref = token_at(main_source, &tokens, "FACTOR", 1).expect("FACTOR ref");
    assert_eq!(const_ref.token_type, SemanticTokenType::Variable);
    assert_eq!(const_ref.modifiers, SemanticTokenModifiers::READONLY);

    // Local `scaled` is Variable (distinct from Parameter `input`).
    let local_decl = token_at(main_source, &tokens, "scaled", 0).expect("scaled decl");
    assert_eq!(local_decl.token_type, SemanticTokenType::Variable);
    assert_eq!(local_decl.modifiers, SemanticTokenModifiers::DECLARATION);

    // Imported namespace `math` and member call `scale`.
    let ns_ref = token_at(main_source, &tokens, "math", 2).expect("math namespace ref");
    assert_eq!(ns_ref.token_type, SemanticTokenType::Namespace);
    let member_ref = token_at(main_source, &tokens, "scale", 1).expect("math.scale ref");
    assert_eq!(member_ref.token_type, SemanticTokenType::Function);

    // Width-prefixed tensor sugar (`tf32`, `bf16`) also highlights as built-in Type.
    let tensor_snippet = "fn step(tf32<4> weights, bf16 lr) → f32 {\n    return 0.0\n}\n";
    let tensor_tokens = semantic_tokens_for_document("step.fab", tensor_snippet, None, &config);
    assert_eq!(
        token_at(tensor_snippet, &tensor_tokens, "tf32", 0),
        Some(crate::semantic_tokens::SemanticToken {
            span: crate::source::TextSpan { start: 8, end: 12 },
            token_type: SemanticTokenType::Type,
            modifiers: SemanticTokenModifiers::DEFAULT_LIBRARY,
        })
    );
    assert_eq!(
        token_at(tensor_snippet, &tensor_tokens, "bf16", 0).map(|t| (t.token_type, t.modifiers)),
        Some((
            SemanticTokenType::Type,
            SemanticTokenModifiers::DEFAULT_LIBRARY
        ))
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn encoding_reuses_prefixes_and_preserves_boundary_deltas() {
    use crate::semantic_tokens::SemanticToken;
    use crate::source::{TextSpan, UTF16_VISITS};

    fn run(n: usize) -> (usize, usize) {
        let source = format!("{}\r\n😀z\rfinish\n", "a😀 ".repeat(n));
        let index = LineIndex::new(&source);
        let mut tokens: Vec<_> = (0..n)
            .map(|i| SemanticToken {
                span: TextSpan {
                    start: i * 6,
                    end: i * 6 + 5,
                },
                token_type: SemanticTokenType::Variable,
                modifiers: SemanticTokenModifiers::READONLY,
            })
            .collect();
        let end = n * 6;
        for (start, finish) in [
            (end, end + 1),
            (end + 1, end + 2),
            (end + 2, end + 6),
            (end + 3, end + 7),
            (end + 7, usize::MAX),
            (0, 5),
            (4, 2),
            (usize::MAX, usize::MAX),
        ] {
            tokens.push(SemanticToken {
                span: TextSpan { start, end: finish },
                token_type: SemanticTokenType::Keyword,
                modifiers: SemanticTokenModifiers::NONE,
            });
        }
        let mut expected = Vec::new();
        let (mut prev_line, mut prev_start) = (0u32, 0u32);
        let mut baseline_visits = 0;
        for token in &tokens {
            let start = index.utf16_position_at_byte(token.span.start);
            let end = index.utf16_position_at_byte(token.span.end);
            // The old implementation visits each scalar in both line prefixes.
            for offset in [token.span.start, token.span.end] {
                let pos = index.utf16_position_at_byte(offset);
                let line_start = index.line_start_byte(pos.line as usize).unwrap();
                let text = index.line_text(pos.line as usize).unwrap();
                let mut effective = offset.min(source.len());
                while !source.is_char_boundary(effective) {
                    effective -= 1;
                }
                effective = effective.min(line_start + text.len());
                baseline_visits += source[line_start..effective].chars().count();
            }
            if start.line != end.line || end.character <= start.character {
                continue;
            }
            let delta_line = start.line.saturating_sub(prev_line);
            expected.extend([
                delta_line,
                if delta_line == 0 {
                    start.character.saturating_sub(prev_start)
                } else {
                    start.character
                },
                end.character - start.character,
                token.token_type.index(),
                token.modifiers.bits(),
            ]);
            (prev_line, prev_start) = (start.line, start.character);
        }
        UTF16_VISITS.with(|count| count.set(0));
        assert_eq!(encode_lsp_semantic_tokens(&index, &tokens), expected);
        let visits = UTF16_VISITS.with(|count| count.get());
        (visits, baseline_visits)
    }
    let (small, old_small) = run(256);
    let (large, old_large) = run(512);
    assert!(large <= small * 2 + 20, "{small} -> {large}");
    assert!(old_large > old_small * 3, "{old_small} -> {old_large}");
    assert!(large * 20 < old_large);
}
