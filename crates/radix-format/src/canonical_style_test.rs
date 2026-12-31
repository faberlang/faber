//! End-to-end re-emission, revalidation, idempotence, and whitespace-irrelevance tests
//! for `FormatStyle::Canonical`.

use crate::driver::{Config, FormatStyle, Session, reemit_faber};
use crate::locale::{LocalePack, workspace_locale_pack_path};

fn format_canonical_once(source: &str, locale: &str) -> String {
    let pack =
        LocalePack::from_toml_path(workspace_locale_pack_path(locale)).expect("load locale pack");
    let config = Config::default()
        .with_resolved_locale_pack(pack.clone())
        .with_format_style(FormatStyle::Canonical);
    let session = Session::new(config);
    let result = reemit_faber(&session, &pack, "canonical-style-probe.fab", source);
    assert!(
        result.success(),
        "canonical format failed for {locale}: {:?}\n--- source ---\n{source}",
        result.diagnostics
    );
    result.output.expect("canonical output").code
}

fn format_canonical_idempotent(source: &str, locale: &str) -> String {
    let once = format_canonical_once(source, locale);
    let twice = format_canonical_once(&once, locale);
    assert_eq!(
        once, twice,
        "canonical format must be idempotent\n--- once ---\n{once}\n--- twice ---\n{twice}"
    );
    once
}

#[test]
fn canonical_latin_full_module_transforms_and_is_idempotent() {
    let source = r#"@ publica
genus Mensura {
    varia f32 x

    varia f32 y # vertical axis

    functio norma() → f32 ∴ (ego.x * ego.x + ego.y * ego.y).sqrt()
}

@ publica
@ nucleum
functio pondera(tf32[4, 2] m, tf32[4] v) → f32 {
    sit tf32[2, 4] mt ← m.transpose()
    sit f32 r ← (v[0].sqrt() + sin v[1]).floor() ↦ f32 # clamp below
    sit f32 c ← r.maximus(0.0).minimus(1.0)
    si c ≅ 0.0 ∴ 0.0
    secus ∴ c
}

functio nuntius(f32 c) → textus {
    sit textus titulus ← "dixit \"salve\""
    redde scriptum("§: §", titulus, c)
}
"#;
    let expected = r#"@ publica {}
genus Mensura {
    varia f32 x

    # vertical axis
    varia f32 y

    functio norma() → f32 {
        redde √ (ego.x * ego.x + ego.y * ego.y)
    }
}

@ publica {}
nucleum pondera(tensor<f32, [4, 2]> m, tensor<f32, [4]> v) → f32 {
    sit tensor<f32, [2, 4]> mt ← m ⊺

    # clamp below
    sit f32 r ↤ ⌊√ v[0] + v[1].sin()⌋
    sit f32 c ← r ⊔ 0.0 ⊓ 1.0
    si c ≅ 0.0 {
        redde 0.0
    }
    secus {
        redde c
    }
}

functio nuntius(f32 c) → textus {
    sit textus titulus ← «dixit "salve"»
    redde "§: §"(titulus, c)
}
"#;
    assert_eq!(format_canonical_idempotent(source, "la"), expected);
}

#[test]
fn canonical_braces_closures_reductions_and_annotations() {
    let source = r#"@ publica
discretio Eventus {
    @ commune
    signatus id

    Initium,

    Finis {
        textus causa
    }
}

functio summa_quadratorum(tensor<signatus, [4]> xs) → signatus {
    sit (signatus) → signatus f ← functio (signatus x) → signatus ∴ x * x
    sit signatus s ← reducta via summa ex xs sit x ∴ x * x
    redde f(s)
}

@ conversio
functio to_text(signatus n) → textus ∴ "§"(n)
"#;
    let expected = r#"@ publica {}
discretio Eventus {
    @ commune {}
    signatus id

    Initium,
    Finis {
        textus causa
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

@ conversio {}
functio to_text(signatus n) → textus {
    redde "§"(n)
}
"#;
    assert_eq!(format_canonical_idempotent(source, "la"), expected);
}

#[test]
fn canonical_glyphs_inclusion_shaped_compare_and_user_method_safety() {
    let source = r#"genus Custos {
    sit f32 v

    functio sqrt() → f32 {
        redde ego.v
    }

    functio transpose() → f32 {
        redde ego.v
    }

    functio maximus(f32 o) → f32 {
        redde ego.v
    }
}

functio opera(copia<signatus> a, copia<signatus> b, tf32[4] t, tf32[4] u, Custos k) → bivalens {
    sit f32 q ← k.sqrt() + k.transpose() + k.maximus(1.0)
    sit f32 root4 ← (q.sqrt()).sqrt()
    sit f32 cube ← root4.cbrt()
    sit _ ? ← cube
    redde a.subseteq(b) et t.beloweq(u)
}
"#;
    let expected = r#"genus Custos {
    sit f32 v

    functio sqrt() → f32 {
        redde ego.v
    }

    functio transpose() → f32 {
        redde ego.v
    }

    functio maximus(f32 o) → f32 {
        redde ego.v
    }
}

functio opera(copia<signatus> a, copia<signatus> b, tensor<f32, [4]> t, tensor<f32, [4]> u, Custos k) → bivalens {
    sit f32 q ← k.sqrt() + k.transpose() + k.maximus(1.0)
    sit f32 root4 ← ∜ q
    sit f32 cube ← ∛ root4
    sit _ ? ← cube
    redde a ⊆ b et t ⊑ u
}
"#;
    assert_eq!(format_canonical_idempotent(source, "la"), expected);
}

#[test]
fn canonical_expands_container_and_complex_types_and_keeps_type_hole_conversion() {
    let source = r#"functio typi(vf32[4] v, mf32[2, 2] m, cf32 z, lb8 raw, i32 k) → f32 {
    sit _ inferred ← k ↦ f32
    varia f32 acc ← 0.0
    acc ← k ↦ f32
    sit _ ? ← v
    sit _ ? ← m
    sit _ ? ← z
    sit _ ? ← raw
    redde inferred + acc
}
"#;
    let expected = r#"functio typi(vector<f32, [4]> v, matrix<f32, [2, 2]> m, complexus<f32> z, lista<b8> raw, i32 k) → f32 {
    sit _ inferred ← k ↦ f32
    varia f32 acc ← 0.0
    acc ↤ k
    sit _ ? ← v
    sit _ ? ← m
    sit _ ? ← z
    sit _ ? ← raw
    redde inferred + acc
}
"#;
    assert_eq!(format_canonical_idempotent(source, "la"), expected);
}

#[test]
fn canonical_keeps_explicit_await_and_safe_guillemets_only() {
    let source = r#"functio pete() fiet → textus {
    redde "ok"
}

functio usa() fiet → textus {
    sit textus a ↢ pete()
    sit textus b ← "cum \"quote\"\nlinea"
    sit textus c ← "simplex \"quote\""
    redde a + b + c
}
"#;
    let expected = r#"functio pete() fiet → textus {
    redde "ok"
}

functio usa() fiet → textus {
    sit textus a ← exspecta pete()
    sit textus b ← "cum \"quote\"\nlinea"
    sit textus c ← «simplex "quote"»
    redde a + b + c
}
"#;
    assert_eq!(format_canonical_idempotent(source, "la"), expected);
}

#[test]
fn canonical_output_is_whitespace_irrelevant_when_newlines_collapse_to_spaces() {
    let source = r#"@ publica
genus Mensura {
    varia f32 x
    varia f32 y

    functio norma() → f32 ∴ (ego.x * ego.x + ego.y * ego.y).sqrt()
}

@ publica
@ nucleum
functio pondera(tf32[4, 2] m, tf32[4] v) → f32 {
    sit tf32[2, 4] mt ← m.transpose()
    sit f32 r ← (v[0].sqrt() + sin v[1]).floor() ↦ f32
    sit f32 c ← r.maximus(0.0).minimus(1.0)
    si c ≅ 0.0 ∴ 0.0
    secus ∴ c
}

@ conversio
functio to_text(signatus n) → textus ∴ "§"(n)
"#;
    let canonical = format_canonical_idempotent(source, "la");
    // Strip all physical newlines into single spaces; canonical output must still
    // parse, typecheck, and re-emit to the exact same canonical text.
    let single_line = canonical.replace('\n', " ");
    let reformatted = format_canonical_once(&single_line, "la");
    assert_eq!(
        reformatted, canonical,
        "canonical output must survive collapsing all newlines to spaces"
    );
}

#[test]
fn canonical_promotes_inline_comment_with_therefore_closure() {
    let source = r#"functio quadra(signatus n) → signatus {
    sit (signatus) → signatus f ← functio (signatus x) → signatus ∴ x * x # square helper
    redde f(n) # apply
}
"#;
    let expected = r#"functio quadra(signatus n) → signatus {
    # square helper
    sit (signatus) → signatus f ← functio (signatus x) → signatus {
        redde x * x
    }

    # apply
    redde f(n)
}
"#;
    assert_eq!(format_canonical_idempotent(source, "la"), expected);
}

#[test]
fn canonical_english_inserts_pass_in_empty_blocks_and_preserves_comment_only_blocks() {
    let source = r#"class Marker {
    fn touch() {}
}

fn empty_fn() {}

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

fn control_blocks(bool a, bool b, signed n, list<signed> xs) {
    let signed marker ← 1 # inline note
    let _ ? ← marker
    if a {}
    elif b then pass
    else {}
    switch n {
        case 1 {}
        default {}
    }
    guard {
        if a {}
    }
    for from xs let x {
        let _ ? ← x
    }
    for exclusive 3 let ? {}
    do {}
    catch err {
        let _ ? ← err
    }
    do {}
    catch err {}
    {}
    let () → void cb ← fn () {}
    let () → void cb2 ← fn () then pass
    cb()
    cb2()
}

main exit 0 {}
"#;
    let expected = r#"class Marker {
    fn touch() → void {
        pass
    }
}

fn empty_fn() → void {
    pass
}

fn pass_fn() → void {
    pass
}

fn commented_empty() → void {
    # intentionally empty
}

fn commented_pass() → void {
    # explicit no-op
    pass
}

fn control_blocks(bool a, bool b, signed n, list<signed> xs) → void {
    # inline note
    let signed marker ← 1
    let _ ? ← marker
    if a {
        pass
    }
    elif b {
        pass
    }
    else {
        pass
    }
    switch n {
        case 1 {
            pass
        }
        default {
            pass
        }
    }
    guard {
        if a {
            pass
        }
    }
    for from xs let x {
        let _ ? ← x
    }
    for exclusive 3 {
        pass
    }
    do {
        pass
    }
    catch err {
        let _ ? ← err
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
    let () → void cb2 ← fn () {
        pass
    }
    cb()
    cb2()
}

main exit 0 {
    pass
}
"#;
    assert_eq!(format_canonical_idempotent(source, "en"), expected);
}

#[test]
fn canonical_latin_inserts_tacet_in_empty_blocks_and_survives_whitespace_collapse() {
    let source = r#"functio vacua() {}

functio rami(bivalens c) {
    si c {}
    secus {}
    fac {}
    cape err {}
    itera ante 2 {}
}

incipit {}
"#;
    let expected = r#"functio vacua() → vacuum {
    tacet
}

functio rami(bivalens c) → vacuum {
    si c {
        tacet
    }
    secus {
        tacet
    }
    fac {
        tacet
    }
    cape err {
        tacet
    }
    itera ante 2 {
        tacet
    }
}

incipit {
    tacet
}
"#;
    let canonical = format_canonical_idempotent(source, "la");
    assert_eq!(canonical, expected);
    let single_line = canonical.replace('\n', " ");
    assert_eq!(format_canonical_once(&single_line, "la"), canonical);
}
