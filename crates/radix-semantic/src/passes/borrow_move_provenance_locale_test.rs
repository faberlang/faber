//! Move provenance across the three use-after-move codes (`E1528`, `E1529`, `E1574`).
//!
//! One dead-source pattern reports a different flat code depending on how the source was
//! initialized and given away: an `own` source is really moved (`E1528`, blamed on the later
//! use), while an unmarked source is only tentatively given away and the earlier `own`
//! argument (`E1529`) or `own` bind (`E1574`) is blamed once a later use disproves the
//! transfer. Each shape drives the real borrow pass, pins its blame site and args, and
//! renders the emitted diagnostic through the installed `en` and `la` packs so the help
//! text names that shape's provenance rather than the generic one.

use crate::PassConfig;
use crate::locale::LocalePack;
use crate::test_support::analyze_source_with_config;
use radix_diagnostics::{Diagnostic, DiagnosticArg, DiagnosticId, Span};
use radix_target::Target;

const DEFS: &str = "fn eat(own list<signed> xs) → void { print xs.length() }\n";

struct Finding {
    id: DiagnosticId,
    args: Vec<DiagnosticArg>,
    span: Span,
}

/// Errors of the real borrow pass over `main` with `DEFS`, in emission order.
fn findings(body: &str) -> (String, Vec<Finding>) {
    let source = format!("{DEFS}main {{\n{body}\n}}\n");
    let mut config = PassConfig::for_target(Target::HirRust);
    config.locale_pack = Some(
        LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path("en"))
            .expect("load English locale pack"),
    );
    let found = analyze_source_with_config(&source, config)
        .diagnostics
        .iter()
        .filter(|d| d.is_error())
        .map(|d| Finding {
            id: d
                .diagnostic_id
                .expect("borrow findings carry a registry id"),
            args: d.args.clone(),
            span: d.span,
        })
        .collect();
    (source, found)
}

/// The single error of a shape, with its blamed source text pinned to `blamed`.
fn one_error(body: &str, id: DiagnosticId, blame: &str) -> Finding {
    let (source, found) = findings(body);
    assert_eq!(
        found.iter().map(|f| f.id).collect::<Vec<_>>(),
        [id],
        "{body}: {:?}",
        found
            .iter()
            .map(|f| (
                f.id,
                f.span,
                &source[f.span.start as usize..f.span.end as usize]
            ))
            .collect::<Vec<_>>()
    );
    let finding = &found[0];
    assert_eq!(
        &source[finding.span.start as usize..finding.span.end as usize],
        "a",
        "{body}: blame must sit on the name"
    );
    assert!(
        source[..finding.span.start as usize].ends_with(blame),
        "{body}: blame must follow `{blame}`, got offset {}",
        finding.span.start
    );
    Finding {
        id: finding.id,
        args: finding.args.clone(),
        span: finding.span,
    }
}

/// Render a pass finding through an installed pack, keeping the pass's args.
fn render(locale: &str, finding: &Finding) -> (String, Option<String>) {
    let pack = LocalePack::from_toml_path(crate::locale::workspace_locale_pack_path(locale))
        .expect("installed pack should load");
    let mut diagnostic = Diagnostic::from_id_bridged(finding.id);
    for arg in &finding.args {
        diagnostic = diagnostic.with_arg(arg.name, arg.value.clone());
    }
    let rendered = pack
        .render_diagnostic_text(&diagnostic)
        .expect("template renders")
        .expect("pack owns the row");
    (rendered.message, rendered.help)
}

#[test]
fn own_source_moved_by_a_bind_reports_use_after_move_on_the_later_use() {
    let body = "    let list<signed> a ← own [1, 2, 3]\n    let list<signed> b ← own a\n    print a.length()";
    let finding = one_error(body, DiagnosticId::SemanticUseAfterMove050, "print ");
    assert!(finding.args.is_empty(), "{:?}", finding.args);
    // `own` source + `own` bind: a real move, so the help names both taking-over forms.
    for (locale, message, help) in [
        (
            "en",
            "use after move",
            "an `own` source is moved for good by the earlier `← own` bind or `own` argument that took it over; avoid using a value after it has been moved",
        ),
        (
            "la",
            "usus post translationem",
            "fons `penes` ligatura `← penes` aut argumento `penes` quod eum accepit in perpetuum transfertur; vita usum valoris postquam translatus est",
        ),
    ] {
        assert_eq!(
            render(locale, &finding),
            (message.to_owned(), Some(help.to_owned())),
            "{locale}"
        );
    }
}

#[test]
fn unmarked_source_given_as_an_own_argument_reports_use_after_own_on_the_call() {
    let body = "    mut list<signed> a ← [1, 2, 3]\n    eat(own a)\n    print a.length()";
    let finding = one_error(body, DiagnosticId::UseAfterOwn, "eat(own ");
    assert!(
        finding
            .args
            .iter()
            .any(|arg| arg.name == "suggestion" && arg.value == "copy"),
        "{:?}",
        finding.args
    );
    // Unmarked source + `own` argument: the help blames this call as the name's final use.
    for (locale, message, help) in [
        (
            "en",
            "this name was given away as `own` and is used later",
            "an unmarked name passed as `own` is dead after this call; make a copy before passing the value as `own` if you need the original afterward",
        ),
        (
            "la",
            "hoc nomen ut `penes` cessum est et postea adhibetur",
            "nomen sine nota ut `penes` traditum post hanc vocationem mortuum est; exemplar fac antequam valorem ut `penes` tradas si originali postea opus est",
        ),
    ] {
        assert_eq!(
            render(locale, &finding),
            (message.to_owned(), Some(help.to_owned())),
            "{locale}"
        );
    }
}

#[test]
fn unmarked_source_bound_into_own_reports_unmarked_into_own_on_the_bind() {
    let body =
        "    let list<signed> a ← [1, 2, 3]\n    let list<signed> b ← own a\n    print a.length()";
    let finding = one_error(body, DiagnosticId::UnmarkedIntoOwn, "← own ");
    assert!(
        finding
            .args
            .iter()
            .any(|arg| arg.name == "suggestion" && arg.value == "copy"),
        "{:?}",
        finding.args
    );
    // Unmarked source + `own` bind: the same tentative transfer as `E1529`, blamed on
    // the bind, so the help says the name is dead after this bind and offers `copy`.
    for (locale, message, help) in [
        (
            "en",
            "cannot bind an unmarked value into `own`",
            "an unmarked name bound into `own` here is dead after this bind; bind through `copy` to duplicate the source",
        ),
        (
            "la",
            "valor sine nota in `penes` ligari non potest",
            "nomen sine nota hic in `penes` ligata post hanc ligationem mortua est; per `exemplum` liga ut fontem duplices",
        ),
    ] {
        assert_eq!(
            render(locale, &finding),
            (message.to_owned(), Some(help.to_owned())),
            "{locale}"
        );
    }
}

#[test]
fn a_dead_unmarked_source_is_not_a_move_in_either_shape() {
    let argument = "    mut list<signed> a ← [1, 2, 3]\n    eat(own a)";
    assert!(findings(argument).1.is_empty(), "{argument}");
    let bind =
        "    let list<signed> a ← [1, 2, 3]\n    let list<signed> b ← own a\n    print b.length()";
    assert!(findings(bind).1.is_empty(), "{bind}");
}
