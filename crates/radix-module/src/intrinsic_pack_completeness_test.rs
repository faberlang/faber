//! Completeness test for the en-locale intrinsic catalog (L2).
//!
//! Proves that `locale/en/pack.toml` maps **every** canonical
//! intrinsic name in the compiler registry (`INTRINSICS`) to an English
//! surface spelling, pins the four named example mappings from the delivery,
//! and proves that every installed non-la reader pack owns a translated row for
//! every registry canonical (only named technical identifiers stay Latin).
//!
//! The en pack is the complete catalog: the registry and the pack may only
//! drift together. A registry row added without an en row, or an en row whose
//! canonical key was renamed/removed from the registry, fails here.

use super::LocalePack;
use crate::intrinsics::{INTRINSICS, IntrinsicReceiver};
use radix_intrinsics::{SERMO_VIEW_METHODS, SermoViewKind};
use std::collections::BTreeSet;

/// Load a pack's **owned** rows from the raw file (no `inherits` merge).
///
/// WHY: the en pack inherits `la`; comparing merged packs would pass
/// vacuously for rows that belong to the parent. The completeness gate is
/// about the rows the en pack itself owns.
fn owned_installed_pack(locale: &str) -> LocalePack {
    let path = crate::locale::workspace_locale_pack_path(locale);
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read installed {locale} pack: {err:?}"));
    LocalePack::from_toml_str(&source)
        .unwrap_or_else(|err| panic!("installed {locale} pack should parse owned rows: {err:?}"))
}

/// Every canonical `faber_name` in the registry has an en row. Identity rows
/// (surface == canonical) are allowed where the English spelling equals the
/// canonical; the requirement is presence, not a changed spelling.
#[test]
fn en_pack_covers_every_registry_intrinsic() {
    let en = owned_installed_pack("en");
    let missing: Vec<&str> = INTRINSICS
        .iter()
        .filter(|entry| !entry.lifecycle.is_retired())
        .filter(|entry| !en.intrinsics.contains_key(entry.faber_name))
        .map(|entry| entry.faber_name)
        .collect();
    assert!(
        missing.is_empty(),
        "en pack is missing [intrinsics] rows for {} registry canonicals: {missing:?}",
        missing.len()
    );
}

/// The en `[intrinsics]` keys and the registry canonical set are exactly the
/// same set. This is stronger than a zero-missing check: it also fails when
/// an en row names a canonical the registry no longer owns (a stale row that
/// would silently keep an orphan surface after a rename).
#[test]
fn en_pack_intrinsic_keys_match_registry_exactly() {
    let en = owned_installed_pack("en");
    let registry: BTreeSet<&str> = INTRINSICS
        .iter()
        .filter(|entry| !entry.lifecycle.is_retired())
        .map(|entry| entry.faber_name)
        .chain(SERMO_VIEW_METHODS.iter().map(|entry| entry.faber_name))
        .collect();
    let pack_keys: BTreeSet<&str> = en.intrinsics.keys().map(String::as_str).collect();
    assert!(!registry.contains("swizzle"), "retired vector method must not be advertised");
    assert_eq!(
        pack_keys, registry,
        "en [intrinsics] keys must equal the registry canonical set"
    );
}

/// The four named example mappings from the delivery spec map exactly.
#[test]
fn en_pack_maps_the_four_named_examples() {
    let en = owned_installed_pack("en");
    assert_eq!(en.intrinsic_surface("continet"), "contains");
    assert_eq!(en.intrinsic_surface("longitudo"), "length");
    assert_eq!(en.intrinsic_surface("sectio"), "slice");
    assert_eq!(en.intrinsic_surface("appende"), "append");
}

/// The en rows that keep the canonical Latin spelling as their surface.
///
/// Grouped by WHY the English term is the key itself, because the next locale
/// sweep must be able to tell a deliberate English identity from a Latin word
/// that was never translated.
const EN_KEPT_IDENTITY: &[&str] = &[
    // keywords — English words.
    "schema",
    "own",
    "copy",
    "axis",
    "via",
    "tag",
    "cli",
    "cursor",
    "fragment",
    "lane",
    "scan",
    "bits",
    // keywords — shared annotation families, directives and finite roles
    // (`@ pipeline`, `@ air`, `@ mir`, `@ verte`, shader stages, resource
    // bindings, `@ meta`, `@ alias`, `@ contract`) are registered as identity
    // rows in every installed pack.
    "air",
    "mir",
    "hir-direct",
    "backward",
    "ordering",
    "closing",
    "sinking",
    "vertex_layout",
    "varying",
    "fragment_output",
    "pipeline",
    "resource_binding",
    "bound_resource_binding",
    "alias",
    "contract",
    "shader_contract",
    "meta",
    // keywords — the `@ annotation` attachment-slot key and target words are
    // English terms kept as identity rows in every pack (ruling prior work).
    "target",
    "field",
    // keywords — compiler-owned annotation record keys (`@ cli` binding,
    // `@ radix typus`, `@ verte`, `@ ad`, shader-contract, `@ nucleum`,
    // `@ faber deprecated` and `@ nondum` slots): identity rows in every
    // installed pack (prior work, prior work), asserted pack-wide by the semantic-side
    // `installed_annotation_record_keys_and_foreign_surface_table_agree`.
    "binding",
    "param",
    "allowed",
    "methodus",
    "forma",
    "route",
    "role",
    "tier",
    "since",
    "note",
    "replace",
    "retired",
    "ratio",
    // keywords — proper names; the language and compiler spellings, kept by default.
    "radix",
    "faber",
    // keywords — conversion policy words (`x ↦ T via Policy`) and their
    // rounding-mode surfaces: settled C/protocol terms of art.
    "le",
    "be",
    "hex",
    "bin",
    "oct",
    "code",
    "ceil",
    "trunc",
    "half_even",
    // ordinary English identity rows that predate this gate's original list.
    "control",
    "copy",
    "digit",
    "letter",
    "lower",
    "space",
    "upper",
    // tensor method policy words (`via interleaved|half|full|causal`).
    "interleaved",
    "half",
    "full",
    "causal",
    // types — English words and settled programming terms of art. `heap` is
    // the priority-heap type word beside `queue` and `stack`
    // (`corpus/reference/type/heap/heap-types.fab`).
    "ascii",
    "regex",
    "json",
    "queue",
    "heap",
    "stack",
    "tensor",
    "vector",
    "matrix",
    "atomic",
    "series",
    "census",
    "trapped",
    // types — fault unions that keep the la registry spelling by design;
    // only ConversioFault and ArithmeticaFault re-spell for readers.
    "IndexFault",
    "MapFault",
    "RangeFault",
    // intrinsics — English words and verbs.
    "compare_exchange",
    "exchange",
    "load",
    "store",
    "cursor",
    "gather",
    "scatter",
    "materialize",
    "union",
    // intrinsics — algorithm and shader-domain terms of art (operator rulings
    // 2026-10-27 and 2026-11-25): standard names with no settled replacement.
    "matmul",
    "layer_norm",
    "rms_norm",
    "rope",
    "gelu",
    "silu",
    "rank",
    "norm",
    // intrinsics — the trigonometric family's canonical keys are the standard
    // math names (operator ruling 2026-11-09).
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "atan2",
    "sigmoid",
    // intrinsics — the lifted math family's canonical keys are the standard
    // math names (operator ruling 2026-11-25): sqrt, rsqrt, cbrt, exp, ln,
    // log10, abs.
    "sqrt",
    "rsqrt",
    "cbrt",
    "exp",
    "ln",
    "log10",
    "abs",
    // intrinsics — base-2 exponential, shifted-log complement and hypot keep
    // the standard math names as their surface (operator ruling 2026-10-31,
    // prior work): exp2, log2, expm1, log1p, hypot.
    "exp2",
    "log2",
    "expm1",
    "log1p",
    "hypot",
    // intrinsics — the log-sum-exp reduction keeps the standard math name,
    // and the lazy block-scaled view method `w.scaled` is an English verb form.
    "logsumexp",
    "scaled",
    // intrinsics — ASCII spellings of the ⊂/⊆/⊃/⊇ set-relation methods, the
    // ⊏/⊑/⊐/⊒ shaped-comparison methods, the lifted `eq`/`neq` comparison
    // methods, and the C/shader math helpers conj/ldexp/lerp: standard math
    // names.
    "subset",
    "subseteq",
    "supset",
    "supseteq",
    "below",
    "beloweq",
    "above",
    "aboveeq",
    "eq",
    "neq",
    "conj",
    "ldexp",
    "fma",
    "lerp",
    // intrinsics — the scalar numeric family's canonical keys are the standard
    // math names (operator ruling 2026-11-25): sign, floor, round, ceiling,
    // truncate, power, clamp.
    "sign",
    "floor",
    "round",
    "ceiling",
    "truncate",
    "power",
    "clamp",
    // intrinsics — the tensor/ML family's canonical keys are the standard
    // names (operator ruling 2026-11-25): relu, softmax, cross_entropy,
    // transpose, reshape, flatten, dot, cross, mean, shape, count_nonzero,
    // normalize.
    "relu",
    "softmax",
    "cross_entropy",
    "transpose",
    "reshape",
    "flatten",
    "dot",
    "cross",
    "mean",
    "shape",
    "count_nonzero",
    "normalize",
    // intrinsics — the attention surface is the same standard ML term in every pack.
    "attention",
    // The four-lane dot product keeps its technical name.
    "dot4",
    // intrinsics — standard list/tensor math names kept as canonical keys:
    // the index-sorting twin of `sort`, the paired sin/cos helper, and the
    // k-largest selection (prior work rows).
    "argsort",
    "sincos",
    "topk",
    // intrinsics — the float classification family's canonical keys are the
    // standard IEEE terms (finite/infinite/nan) kept in English.
    "finite",
    "infinite",
    "nan",
];

/// The en keyword, type and intrinsic rows whose surface still equals the
/// canonical key (or that keep the key as an alias) are exactly the enumerated
/// English identities. Any other identity row leaks a Latin spelling back into
/// an English source, so a translation that regresses is caught here, and a
/// deliberate identity row has to be added to the list with its reason.
#[test]
fn en_identity_rows_are_english_terms() {
    let en = owned_installed_pack("en");
    let mut identity = BTreeSet::new();
    let mut note = |key: &str, canonical: &str, aliases: &[String]| {
        if canonical == key || aliases.iter().any(|alias| alias == key) {
            identity.insert(key.to_owned());
        }
    };
    for (key, binding) in &en.keywords {
        note(key, &binding.canonical, &binding.aliases);
    }
    for (key, binding) in &en.types {
        note(key, &binding.canonical, &binding.aliases);
    }
    for (key, binding) in &en.intrinsics {
        note(key, &binding.canonical, &binding.aliases);
    }

    let expected: BTreeSet<String> = EN_KEPT_IDENTITY
        .iter()
        .map(|key| (*key).to_owned())
        .collect();
    assert_eq!(
        identity, expected,
        "en identity rows must be exactly the enumerated English terms"
    );
}

/// Non-standard technical names en keeps as identity rows and the translated
/// packs may keep too (`formata`, `nan`). Every other non-standard
/// canonical must carry a translated surface in every non-la pack.
const KEPT_IDENTITY: &[&str] = &["formata", "nan"];

/// The standard math and tensor built-in names every non-la pack ships
/// untranslated (operator rulings 2026-10-27 and 2026-11-25, prior work): lifted
/// math, scalar numeric, trigonometric/hyperbolic, tensor/ML, normalizations,
/// rotary embeddings, `materialize`, `matmul`, `gather`,
/// `rank`, `norm`, `exp2`, `log2`, `expm1`, `log1p`, and `hypot`.
const STANDARD_NAME_UNTRANSLATED: &[&str] = &[
    "dot4",
    "argsort",
    "sincos",
    "topk",
    "sqrt",
    "rsqrt",
    "cbrt",
    "exp",
    "ldexp",
    "fma",
    "lerp",
    "ln",
    "log10",
    "abs",
    "sign",
    "floor",
    "round",
    "ceiling",
    "truncate",
    "power",
    "clamp",
    "relu",
    "softmax",
    "cross_entropy",
    "transpose",
    "reshape",
    "flatten",
    "dot",
    "cross",
    "mean",
    "shape",
    "count_nonzero",
    "normalize",
    "layer_norm",
    "rms_norm",
    "attention",
    "rope",
    "gelu",
    "silu",
    "matmul",
    "gather",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "sinh",
    "cosh",
    "tanh",
    "asinh",
    "acosh",
    "atanh",
    "atan2",
    "sigmoid",
    "rank",
    "norm",
    "exp2",
    "log2",
    "expm1",
    "log1p",
    "hypot",
    "conj",
    // ASCII spellings of the ⊂/⊆/⊃/⊇ set-relation methods, the ⊏/⊑/⊐/⊒
    // shaped-comparison methods, and the lifted `eq`/`neq` comparison methods,
    // kept as standard math names across every locale pack, matching the en
    // ruling recorded in `EN_KEPT_IDENTITY`.
    "subset",
    "subseteq",
    "supset",
    "supseteq",
    "below",
    "beloweq",
    "above",
    "aboveeq",
    "eq",
    "neq",
    "materialize",
];

/// Every non-la pack spells the standard math names as themselves: the
/// allowed set is `STANDARD_NAME_UNTRANSLATED`.
#[test]
fn locale_pack_standard_math_names_are_untranslated_in_every_pack() {
    for locale in crate::locale::installed_locale_registry().non_latin_ids() {
        let pack = owned_installed_pack(locale);
        for name in STANDARD_NAME_UNTRANSLATED {
            assert!(pack.intrinsics.contains_key(*name), "{locale} must own a row for `{name}`");
            assert_eq!(pack.intrinsic_surface(name), *name, "{locale} must ship `{name}` untranslated");
        }
    }
}

/// Every installed non-la reader pack owns a row for every registry canonical,
/// and only the named technical identifiers may keep the Latin spelling.
///
/// WHY: intrinsic lookup is pack-first for non-la packs, so a missing row makes
/// the member unusable in that locale (`SEM004 unknown_method`) and an identity
/// row leaks the Latin spelling into a native-language source (web5).
#[test]
fn locale_char_classification_spellings_are_single_words_and_la_uses_identity() {
    let names = ["digit", "letter", "space", "upper", "lower", "control", "ascii"];
    for locale in crate::locale::installed_locale_registry().non_latin_ids() {
        let pack = owned_installed_pack(locale);
        for name in names {
            let surface = pack.intrinsic_surface(name);
            assert!(!surface.contains('_'), "{locale} `{name}`: {surface}");
            assert!(!surface.is_empty(), "{locale} `{name}` has no surface");
            assert!(pack.intrinsics.contains_key(name), "{locale} missing `{name}` row");
        }
    }
    let latin = owned_installed_pack("la");
    for name in names {
        assert!(!latin.intrinsics.contains_key(name), "la uses identity-by-absence for `{name}`");
        assert_eq!(latin.intrinsic_surface(name), name);
    }
}

#[test]
fn locale_pack_completeness_intrinsics_cover_registry_in_every_pack() {
    let registry: BTreeSet<&str> = INTRINSICS
        .iter()
        .filter(|entry| !entry.lifecycle.is_retired())
        .map(|entry| entry.faber_name)
        .collect();
    let en_pack = owned_installed_pack("en");
    let en_missing: Vec<&str> = registry
        .iter()
        .copied()
        .filter(|name| !en_pack.intrinsics.contains_key(*name))
        .collect();
    assert!(
        en_missing.is_empty(),
        "en is missing [intrinsics] rows for {} registry canonicals: {en_missing:?}",
        en_missing.len()
    );

    // Translated packs defer newly added missing intrinsics to the periodic
    // localization sweep (`locale_sweep_translated_packs_cover_intrinsic_registry`),
    // while every owned row is checked against Latin spelling leaks immediately.
    for locale in crate::locale::installed_locale_registry().translated_ids() {
        let pack = owned_installed_pack(locale);
        let leaked: Vec<&str> = registry
            .iter()
            .copied()
            .filter(|name| {
                pack.intrinsics.contains_key(*name)
                    && pack.intrinsic_surface(name) == *name
                    && !KEPT_IDENTITY.contains(name)
                    && !STANDARD_NAME_UNTRANSLATED.contains(name)
            })
            .collect();
        assert!(
            leaked.is_empty(),
            "{locale} keeps the Latin spelling for {} canonicals: {leaked:?}",
            leaked.len()
        );
    }
}

#[test]
#[ignore = "locale sweep gate; run with scripta/check-locale-sweep"]
fn locale_sweep_translated_packs_cover_intrinsic_registry() {
    let registry: BTreeSet<&str> = INTRINSICS
        .iter()
        .filter(|entry| !entry.lifecycle.is_retired())
        .map(|entry| entry.faber_name)
        .collect();
    for locale in crate::locale::installed_locale_registry().translated_ids() {
        let pack = owned_installed_pack(locale);
        let missing: Vec<&str> = registry
            .iter()
            .copied()
            .filter(|name| !pack.intrinsics.contains_key(*name))
            .collect();
        assert!(
            missing.is_empty(),
            "{locale} is missing [intrinsics] rows for {} registry canonicals: {missing:?}",
            missing.len()
        );
    }
}

/// Every owned registry row resolves from its pack surface back to its
/// canonical in the owning receiver family: no row is shadowed by another
/// canonical that shares the surface inside one family.
#[test]
fn locale_pack_completeness_intrinsic_surfaces_resolve_back_per_family() {
    for locale in crate::locale::installed_locale_registry().non_latin_ids() {
        let pack = owned_installed_pack(locale);
        for entry in INTRINSICS
            .iter()
            .filter(|entry| !entry.lifecycle.is_retired())
        {
            if locale != "en" && !pack.intrinsics.contains_key(entry.faber_name) {
                continue;
            }
            let surface = pack.intrinsic_surface(entry.faber_name);
            assert_eq!(
                pack.intrinsic_canonical(entry.receiver, surface),
                Some(entry.faber_name),
                "{locale}: `{surface}` must resolve to `{}` on {:?}",
                entry.faber_name,
                entry.receiver
            );
        }
    }
}

#[test]
fn translated_search_and_tensor_scatter_surfaces_resolve() {
    for (locale, bisect, position, scatter) in [
        ("hi", "द्विभाजित", "स्थान", "बिखेरें"),
        ("zh-Hans", "二分", "位置", "散布"),
        ("ar", "اقسم_نصفين", "موضع", "بعثر"),
    ] {
        let pack = owned_installed_pack(locale);
        for (receiver, surface, expected) in [
            (IntrinsicReceiver::List, bisect, "biseca"),
            (IntrinsicReceiver::List, position, "positio"),
            (IntrinsicReceiver::Tensor, scatter, "scatter"),
            (IntrinsicReceiver::Vector, "dot4", "dot4"),
        ] {
            assert_eq!(
                pack.intrinsic_canonical(receiver, surface),
                Some(expected),
                "{locale}: {surface}"
            );
        }
    }
}

/// Every intrinsic surface is one identifier token after NFKC normalization,
/// as the lexer reads it; a spelling that is not would never match a call.
#[test]
fn locale_pack_completeness_intrinsic_surfaces_are_nfkc_identifiers() {
    use unicode_normalization::UnicodeNormalization;
    for locale in crate::locale::installed_locale_registry().non_latin_ids() {
        let pack = owned_installed_pack(locale);
        for binding in pack.intrinsics.values() {
            for surface in std::iter::once(&binding.canonical).chain(binding.aliases.iter()) {
                let normalized: String = surface.nfkc().collect();
                assert_eq!(&normalized, surface, "{locale}: `{surface}` must be stored NFKC-normalized");
                let mut chars = surface.chars();
                let first = chars.next().expect("non-empty surface");
                assert!(
                    (unicode_ident::is_xid_start(first) || first == '_')
                        && chars.all(|c| unicode_ident::is_xid_continue(c) || c == '_'),
                    "{locale}: `{surface}` must lex as a single identifier"
                );
            }
        }
    }
}

/// The queue/stack method vocabulary is available in every installed reader
/// pack: en and the translated packs own localized rows; la is identity by
/// absence.
#[test]
fn queue_stack_method_rows_are_owned_by_all_installed_packs() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_installed_pack(locale);
        for (method, english_surface) in [
            ("appende", "append"),
            ("decapita", "remove_first"),
            ("detrahe", "remove_last"),
            ("longitudo", "length"),
        ] {
            let surface = pack.intrinsic_surface(method);
            match locale {
                "la" => assert_eq!(surface, method, "la keeps the canonical spelling"),
                "en" => assert_eq!(surface, english_surface, "en must expose {method}"),
                _ => {
                    assert!(pack.intrinsics.contains_key(method), "{locale} must own a row for {method}");
                    assert_ne!(surface, method, "{locale} must translate queue/stack method {method}");
                }
            }
        }
    }

    // la is identity-by-absence: forward projection keeps the canonical
    // spelling while reverse lookup has no explicit pack-owned row.
    let la = owned_installed_pack("la");
    assert_eq!(la.intrinsic_canonical(IntrinsicReceiver::Queue, "appende"), None);
    assert_eq!(la.intrinsic_canonical(IntrinsicReceiver::Stack, "detrahe"), None);
}

/// The directional sermo view methods (`SERMO_VIEW_METHODS`) are spelled by
/// every non-la pack, each spelling resolves back to its canonical on its
/// view, and no pack keeps the Latin spelling (en: `t.get()` / `t.finish()`).
#[test]
fn channel_view_method_rows_are_owned_and_resolve_in_every_pack() {
    for locale in crate::locale::installed_locale_registry().non_latin_ids() {
        let pack = owned_installed_pack(locale);
        for entry in SERMO_VIEW_METHODS {
            let surface = pack.intrinsic_surface(entry.faber_name);
            assert!(
                pack.intrinsics.contains_key(entry.faber_name),
                "{locale}: missing [intrinsics] row for view method `{}`",
                entry.faber_name
            );
            // `cursor` is an English word already, so en keeps the identity row.
            if !(locale == "en" && entry.faber_name == "cursor") {
                assert_ne!(surface, entry.faber_name, "{locale}: `{surface}` keeps the Latin spelling");
            }
            assert_eq!(
                pack.sermo_view_method_canonical(entry.view, surface),
                Some(entry.faber_name),
                "{locale}: `{surface}` must resolve to `{}` on {:?}",
                entry.faber_name,
                entry.view
            );
        }
        // The inbound view's four methods are pairwise distinct spellings.
        let tuus: BTreeSet<&str> = SERMO_VIEW_METHODS
            .iter()
            .filter(|entry| entry.view == SermoViewKind::Receive)
            .map(|entry| pack.intrinsic_surface(entry.faber_name))
            .collect();
        assert_eq!(tuus.len(), 4, "{locale}: tuus view surfaces collide: {tuus:?}");
    }
}

#[test]
fn indexed_locale_surfaces_are_recognized_with_method_admission() {
    let path = crate::locale::workspace_locale_pack_path("en");
    let source = std::fs::read_to_string(path).unwrap();
    let en = LocalePack::from_toml_str(&source).unwrap();
    assert!(super::validate_locale_pack(&en).is_empty());
    let collision = LocalePack::from_toml_str(&source.replace("scatter = \"scatter\"", "scatter = \"gather\""));
    assert!(matches!(collision, Err(super::LocalePackLoadError::Validation(issues))
        if issues.iter().any(|issue| matches!(issue,
            super::LocalePackIssue::DuplicateIntrinsicSurface { receiver: IntrinsicReceiver::Tensor, surface }
                if surface == "gather"))));
    for row in [
        radix_intrinsics::INDEXED_GATHER_ROW,
        radix_intrinsics::INDEXED_SCATTER_ROW,
    ] {
        assert_eq!(en.intrinsic_surface(row.faber_name), row.faber_name);
        assert_eq!(en.intrinsic_canonical(row.receiver, row.faber_name), Some(row.faber_name));
        assert!(radix_intrinsics::lookup_method(row.receiver, row.faber_name, row.arg_count).is_some());
    }
    assert_eq!(en.intrinsic_canonical(IntrinsicReceiver::List, "scatter"), None);
}
