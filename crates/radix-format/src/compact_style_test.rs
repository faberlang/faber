//! End-to-end re-emission, revalidation, idempotence, and canonical-dual tests
//! for `FormatStyle::Compact`.

use crate::driver::{Config, FormatStyle, Session, reemit_faber};
use crate::locale::{LocalePack, workspace_locale_pack_path};

fn format_with_style_once(source: &str, locale: &str, style: FormatStyle) -> String {
    let pack =
        LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("load locale pack");
    let config = Config::default()
        .with_resolved_locale_pack(pack.clone())
        .with_format_style(style);
    let session = Session::new(config);
    let result = reemit_faber(&session, &pack, "compact-style-probe.fab", source);
    assert!(
        result.success(),
        "{} format failed for {locale}: {:?}\n--- source ---\n{source}",
        style.as_str(),
        result.diagnostics
    );
    result.output.expect("formatted output").code
}

fn format_compact_idempotent(source: &str, locale: &str) -> String {
    let once = format_with_style_once(source, locale, FormatStyle::Compact);
    let twice = format_with_style_once(&once, locale, FormatStyle::Compact);
    assert_eq!(
        once, twice,
        "compact format must be idempotent\n--- once ---\n{once}\n--- twice ---\n{twice}"
    );
    once
}

#[test]
fn compact_latin_full_module_transforms_and_is_idempotent() {
    let source = r#"@ publica {}
genus Mensura {
    varia f32 x

    varia f32 y # vertical axis

    functio norma() → f32 {
        redde (ego.x * ego.x + ego.y * ego.y).sqrt()
    }
}

@ publica {}
@ nucleum
functio pondera(tensor<f32, [4, 2]> m, tensor<f32, [4]> v) → f32 {
    sit tensor<f32, [2, 4]> mt ← m.transpose()
    sit f32 r ← (v[0].sqrt() + v[1].sin()).floor() ↦ f32 # clamp below
    sit f32 c ← r.maximus(0.0).minimus(1.0)
    si c ≅ 0.0 {
        redde 0.0
    }
    secus {
        redde c
    }
}

functio nuntius(f32 c) → textus {
    sit textus titulus ← "dixit \"salve\""
    redde scriptum("§: §", titulus, c)
}
"#;
    let expected = r#"@ publica
genus Mensura {
    varia f32 x
    varia f32 y # vertical axis

    functio norma() → f32 ∴ √ (ego.x * ego.x + ego.y * ego.y)
}

@ publica
nucleum pondera(tf32[4, 2] m, tf32[4] v) → f32 {
    sit tf32[2, 4] mt ← m ⊺
    sit f32 r ↤ ⌊√ v[0] + sin v[1]⌋ # clamp below
    sit f32 c ← r ⊔ 0.0 ⊓ 1.0
    si c ≅ 0.0 ∴ 0.0
    secus ∴ c
}

functio nuntius(f32 c) → textus {
    sit textus titulus ← «dixit "salve"»
    redde "§: §"(titulus, c)
}
"#;
    assert_eq!(format_compact_idempotent(source, "la"), expected);
}

#[test]
fn compact_fuses_container_complex_and_bits_types_while_preserving_aliases_and_ranges() {
    let source = r#"typus Scalaris = f32

functio typi(
    tensor<f32, [4, 2]> t,
    vector<f32, [4]> v,
    matrix<f32, [2, 2]> m,
    sparsa<f32, [4, 4]> s,
    complexus<f32> z,
    lista<b8> raw,
    lista<f32> xs,
    bits[8] byte,
    tensor<Scalaris, [2, 2]> aliased,
    lista<f32, [0 … 8]> bounded
) → i32 {
    sit _ ? ← t
    sit _ ? ← v
    sit _ ? ← m
    sit _ ? ← s
    sit _ ? ← z
    sit _ ? ← raw
    sit _ ? ← xs
    sit _ ? ← byte
    sit _ ? ← aliased
    sit _ ? ← bounded
    redde 1
}
"#;
    let output = format_compact_idempotent(source, "la");
    assert!(output.contains("tf32[4, 2] t"), "got:\n{output}");
    assert!(output.contains("vf32[4] v"), "got:\n{output}");
    assert!(output.contains("mf32[2, 2] m"), "got:\n{output}");
    assert!(output.contains("sf32[4, 4] s"), "got:\n{output}");
    assert!(output.contains("cf32 z"), "got:\n{output}");
    assert!(output.contains("lb8 raw"), "got:\n{output}");
    assert!(output.contains("lf32 xs"), "got:\n{output}");
    assert!(output.contains("b8 byte"), "got:\n{output}");
    assert!(
        output.contains("tensor<Scalaris, [2, 2]> aliased"),
        "got:\n{output}"
    );
    assert!(
        output.contains("lista<f32, [0 … 8]> bounded"),
        "got:\n{output}"
    );
}

#[test]
fn compact_collapses_functions_match_arms_closures_and_respects_trivia() {
    let source = r#"functio duplex(i32 x) → i32 {
    redde x * 2
}

functio nomen(i32 n) → textus {
    elige n {
        casu 1 {
            redde "unus"
        }
        casu 2 {
            # keep braced when commented
            redde "duo"
        }
        ceterum {
            redde "aliud"
        }
    }
}

functio summa_quadratorum(tensor<signatus, [4]> xs) → signatus {
    sit (signatus) → signatus f ← functio (signatus x) → signatus {
        redde x * x
    }
    sit signatus s ← ∑ ex xs sit x {
        redde x * x
    }
    redde f(s)
}
"#;
    let expected = r#"functio duplex(i32 x) → i32 ∴ x * 2

functio nomen(i32 n) → textus {
    elige n {
        casu 1 ∴ "unus"
        casu 2 {
            # keep braced when commented
            redde "duo"
        }
        ceterum ∴ "aliud"
    }
}

functio summa_quadratorum(tensor<signatus, [4]> xs) → signatus {
    sit (signatus) → signatus f ← functio (signatus x) → signatus ∴ x * x
    sit signatus s ← ∑ ex xs sit x ∴ x * x
    redde f(s)
}
"#;
    assert_eq!(format_compact_idempotent(source, "la"), expected);
}

#[test]
fn compact_math_prefix_words_handle_nesting_parens_shadowing_and_user_types() {
    let source = r#"genus Unda {
    sit f32 x

    functio sin() → f32 {
        redde ego.x
    }

    functio gradus() → f32 {
        redde ego.x.sin()
    }
}

functio calculat(f32 a, f32 b, i32 n, Unda u) → f32 {
    sit f32 nested ← a.cos().sin()
    sit f32 grouped ← (a + b).exp()
    sit i32 mag ← n.abs()
    sit f32 custom ← u.sin()
    redde nested + grouped + (mag ↦ f32) + custom
}
"#;
    let expected = r#"genus Unda {
    sit f32 x

    functio sin() → f32 ∴ ego.x

    functio gradus() → f32 ∴ sin(ego.x)
}

functio calculat(f32 a, f32 b, i32 n, Unda u) → f32 {
    sit f32 nested ← sin cos a
    sit f32 grouped ← exp(a + b)
    sit i32 mag ← abs n
    sit f32 custom ← u.sin()
    redde nested + grouped + (mag ↦ f32) + custom
}
"#;
    assert_eq!(format_compact_idempotent(source, "la"), expected);
}

#[test]
fn compact_math_prefix_does_not_emit_when_name_is_shadowed_in_module() {
    let source = r#"functio umbra(f32 sin, f32 x) → f32 {
    redde sin + x.sin() + x.cos()
}
"#;
    let expected = r#"functio umbra(f32 sin, f32 x) → f32 ∴ sin + x.sin() + cos x
"#;
    assert_eq!(format_compact_idempotent(source, "la"), expected);
}

#[test]
fn compact_shorthand_await_and_inc_dec() {
    let source = r#"functio pete() fiet → textus {
    redde "ok"
}

functio curre(bivalens flag) fiet → textus {
    sit textus a ← exspecta pete()
    sit textus ? ← exspecta pete()
    varia i32 i ← 0
    i ← i + 1
    si flag {
        i ← i - 1
    }
    sit _ ? ← i
    redde a
}
"#;
    let expected = r#"functio pete() fiet → textus ∴ "ok"

functio curre(bivalens flag) fiet → textus {
    sit textus a ↢ pete()
    sit textus ? ↢ pete()
    varia i32 i ← 0
    i ↑
    si flag ergo i ↓
    sit _ ? ← i
    redde a
}
"#;
    assert_eq!(format_compact_idempotent(source, "la"), expected);
}

#[test]
fn canonical_and_compact_are_lossless_duals() {
    let source = r#"@ publica
genus Mensura {
    varia f32 x
    varia f32 y

    functio norma() → f32 {
        redde (ego.x * ego.x + ego.y * ego.y).sqrt()
    }
}

@ publica
nucleum pondera(tensor<f32, [4, 2]> m, tensor<f32, [4]> v) → f32 {
    sit tensor<f32, [2, 4]> mt ← m.transpose()
    sit f32 r ← (v[0].sqrt() + v[1].sin()).floor() ↦ f32
    sit f32 c ← r.maximus(0.0).minimus(1.0)
    si c ≅ 0.0 {
        redde 0.0
    }
    secus {
        redde c
    }
}
"#;
    let canonical = format_with_style_once(source, "la", FormatStyle::Canonical);
    let compact = format_with_style_once(source, "la", FormatStyle::Compact);
    let canonical_from_compact = format_with_style_once(&compact, "la", FormatStyle::Canonical);
    let compact_from_canonical = format_with_style_once(&canonical, "la", FormatStyle::Compact);

    assert_eq!(canonical, canonical_from_compact);
    assert_eq!(compact, compact_from_canonical);
}

#[test]
fn compact_preserves_inline_comments_with_collapsed_closures_and_groups_called_closures() {
    let source = r#"functio quadra(signatus n) → signatus {
    sit (signatus) → signatus f ← functio (signatus x) → signatus {
        redde x * x
    } # square helper
    sit signatus direct ← (functio (signatus x) → signatus {
        redde x + 1
    })(n) # invoke immediately
    redde f(direct)
}
"#;
    let expected = r#"functio quadra(signatus n) → signatus {
    sit (signatus) → signatus f ← functio (signatus x) → signatus ∴ x * x # square helper
    sit signatus direct ← (functio (signatus x) → signatus ∴ x + 1)(n) # invoke immediately
    redde f(direct)
}
"#;
    assert_eq!(format_compact_idempotent(source, "la"), expected);
}

#[test]
fn compact_groups_immediately_called_ergo_return_closure() {
    let source = r#"functio elige_signum(signatus n) → signatus {
    redde (functio (signatus x) → signatus {
        redde ubi x ≻ 0 ergo 1 secus -1
    })(n)
}
"#;
    let expected_compact = r#"functio elige_signum(signatus n) → signatus ∴ (functio (signatus x) → signatus ergo redde ubi x ≻ 0 ergo 1 secus -1)(n)
"#;
    let compact = format_compact_idempotent(source, "la");
    assert_eq!(compact, expected_compact);

    let canonical = format_with_style_once(source, "la", FormatStyle::Canonical);
    assert_eq!(
        format_with_style_once(&compact, "la", FormatStyle::Canonical),
        canonical
    );
    assert_eq!(
        format_with_style_once(&canonical, "la", FormatStyle::Compact),
        compact
    );
}

#[test]
fn compact_english_collapses_empty_and_pass_only_blocks_and_duals_with_canonical() {
    let source = r#"class Marker {
    fn touch() {
        pass
    }
}

fn empty_fn() {
}

fn pass_fn() {
    pass
}

fn commented_empty() {
    # intentionally empty
}

fn commented_pass() {
    # explicit no-op
    pass
}

fn opener_comment() { # keep opener
}

fn control_blocks(bool a, bool b, signed n) {
    let signed marker ← 1 # inline note
    let _ ? ← marker
    if a {
        pass
    }
    elif b then pass
    else {
    }
    if a {
        pass
    }
    # continuation comment keeps else pass anchored
    else {
        pass
    }
    switch n {
        case 1 {
            pass
        }
        default {
        }
    }
    guard {
        if a {
            pass
        }
    }
    for exclusive 3 {
        pass
    }
    do {
        pass
    }
    catch err {
        pass
    }
    {
        pass
    }
    let () → void cb ← fn () {
        pass
    }
    let () → void cb2 ← fn () then pass
    cb()
    cb2()
}

main exit 0 {
    pass
}
"#;
    let expected_compact = r#"class Marker {
    fn touch() → void {}
}

fn empty_fn() → void {}

fn pass_fn() → void {}

fn commented_empty() → void {
    # intentionally empty
}

fn commented_pass() → void {
    # explicit no-op
    pass
}

fn opener_comment() → void { # keep opener
}

fn control_blocks(bool a, bool b, signed n) → void {
    let signed marker ← 1 # inline note
    let _ ? ← marker
    if a {}
    elif b {}
    else {}
    if a {}

    # continuation comment keeps else pass anchored
    else {
        pass
    }
    switch n {
        case 1 {}
        default {}
    }
    guard {
        if a {}
    }
    for exclusive 3 {}
    do {}
    catch err {}
    {}
    let () → void cb ← fn () {}
    let () → void cb2 ← fn () {}
    cb()
    cb2()
}

main exit 0 {}
"#;
    let compact = format_compact_idempotent(source, "en");
    assert_eq!(compact, expected_compact);

    let canonical = format_with_style_once(source, "en", FormatStyle::Canonical);
    let compact_from_canonical = format_with_style_once(&canonical, "en", FormatStyle::Compact);
    let canonical_from_compact =
        format_with_style_once(&compact_from_canonical, "en", FormatStyle::Canonical);
    assert_eq!(canonical_from_compact, canonical);
}

#[test]
fn compact_latin_collapses_empty_and_tacet_blocks_while_preserve_keeps_authored_forms() {
    let source = r#"functio vacua() → vacuum {
}

functio tacet_fn() → vacuum {
    tacet
}

functio rami(bivalens c) → vacuum {
    si c ergo tacet
    secus {
        tacet
    }
    fac {
        tacet
    }
    cape err {
    }
}

incipit {
    tacet
}
"#;
    let expected_compact = r#"functio vacua() → vacuum {}

functio tacet_fn() → vacuum {}

functio rami(bivalens c) → vacuum {
    si c {}
    secus {}
    fac {}
    cape err {}
}

incipit {}
"#;
    let compact = format_compact_idempotent(source, "la");
    assert_eq!(compact, expected_compact);

    let canonical = format_with_style_once(source, "la", FormatStyle::Canonical);
    assert_eq!(
        format_with_style_once(&compact, "la", FormatStyle::Canonical),
        canonical
    );
    assert_eq!(
        format_with_style_once(&canonical, "la", FormatStyle::Compact),
        compact
    );

    // Preserve mode keeps authored empty braces, explicit `tacet`, and `ergo tacet`.
    let preserved = format_with_style_once(source, "la", FormatStyle::Preserve);
    assert_eq!(preserved, source);
}
