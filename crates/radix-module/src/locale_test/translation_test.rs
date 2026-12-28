use super::*;

/// Packs the identical-to-en gate treats as real translations (every installed
/// pack except the `en` comparison source and the canonical `la`).

fn translated_packs() -> Vec<&'static str> {
    crate::locale::installed_locale_registry().translated_ids()
}

/// Per-pack exact ceilings across `locale/identical-to-en/<pack>.toml`.
///
/// Each translated pack owns its own exact shrink-only ceiling: adding an entry
/// fails as growth, deleting an entry fails until that pack's ceiling is lowered
/// (down to `0` once its last exemption is removed), and untranslated-debt must
/// remain `0` in every pack. `identical_to_en_entries_are_unique` closes the
/// duplicate route into the same budget.
const IDENTICAL_TO_EN_PACK_BUDGETS: &[(&str, usize)] = &[
    ("ar", 1),
    ("de", 1),
    ("es", 1),
    ("fr", 1),
    ("he", 2),
    ("hi", 1),
    ("pt-BR", 1),
    ("ru", 1),
    ("th-TH", 1),
    ("vi", 1),
    ("zh-Hans", 1),
    ("zh-Hant", 1),
];
const IDENTICAL_TO_EN_UNTRANSLATED_DEBT_PER_PACK_BUDGET: usize = 0;

/// `locale/identical-to-en/`, holding one shrink-only exemption list per pack.
fn identical_to_en_dir() -> PathBuf {
    crate::locale::workspace_locale_root().join("identical-to-en")
}

/// `locale/identical-to-en/<pack>.toml`, one pack's shrink-only exemption list.
fn identical_to_en_path(pack: &str) -> PathBuf {
    identical_to_en_dir().join(format!("{pack}.toml"))
}

/// `locale/absent-rows-budget.toml`, one shrink-only absent-row budget per pack.
fn absent_rows_budget_path() -> PathBuf {
    crate::locale::workspace_locale_root().join("absent-rows-budget.toml")
}

#[derive(serde::Deserialize)]
struct IdenticalToEnFile {
    #[serde(default)]
    entry: Vec<IdenticalToEnEntry>,
}

#[derive(serde::Deserialize)]
struct IdenticalToEnEntry {
    pack: String,
    code: String,
    /// `message` or `help` — every text field the row type has.
    field: String,
    reason: String,
}

fn load_identical_to_en_entries() -> Vec<IdenticalToEnEntry> {
    let mut entries = Vec::new();
    for pack in translated_packs() {
        let path = identical_to_en_path(pack);
        let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err:?}", path.display()));
        let parsed: IdenticalToEnFile =
            toml::from_str(&source).unwrap_or_else(|err| panic!("parse {}: {err:?}", path.display()));
        for entry in parsed.entry {
            assert!(
                entry.pack == pack,
                "{}: entry {} names pack {:?}, expected {:?}",
                path.display(),
                entry.code,
                entry.pack,
                pack
            );
            entries.push(entry);
        }
    }
    entries
}

/// The verdict for the identical-to-en exemption list length against its
/// budget. The list may only shrink, so fewer entries is fine and more is
/// growth the gate must refuse.
fn growth_verdict(entries: usize, budget: usize) -> Result<(), String> {
    if entries > budget {
        return Err(format!(
            "identical-to-en list grew to {entries} entries against a budget of {budget}"
        ));
    }
    Ok(())
}

#[test]
fn identical_to_en_growth_equal_is_ok() {
    assert_eq!(growth_verdict(6, 6), Ok(()));
}

#[test]
fn identical_to_en_growth_one_more_is_err() {
    let err = growth_verdict(7, 6).expect_err("growth must be an error");
    assert!(
        err.contains('7') && err.contains('6'),
        "error should name both numbers: {err:?}"
    );
}

#[test]
fn identical_to_en_growth_fewer_is_ok() {
    assert_eq!(growth_verdict(5, 6), Ok(()));
}

/// Per-pack exact shrink-only budget check: every translated pack must carry an
/// explicit ceiling, keep `untranslated-debt` at or below `untranslated_budget`
/// (zero), and match its per-pack total ceiling exactly (so removing an entry
/// requires lowering that pack's ceiling — including to `0` — preventing
/// subsequent re-addition).
fn per_pack_exact_budget_verdict(
    packs: &[&str],
    entries: &[IdenticalToEnEntry],
    budgets: &[(&str, usize)],
    untranslated_budget: usize,
) -> Result<(), String> {
    let budget_map: BTreeMap<&str, usize> = budgets.iter().copied().collect();
    let mut violations = Vec::new();
    for &pack in packs {
        let Some(&expected_total) = budget_map.get(pack) else {
            violations.push(format!("{pack}: missing per-pack identical-to-en budget entry"));
            continue;
        };
        let mut total = 0usize;
        let mut untranslated = 0usize;
        for entry in entries.iter().filter(|e| e.pack == pack) {
            total += 1;
            if entry.reason != "language-neutral" {
                untranslated += 1;
            }
        }
        if let Err(err) = growth_verdict(untranslated, untranslated_budget) {
            violations.push(format!("{pack} (untranslated-debt): {err}"));
        }
        if total > expected_total {
            violations.push(format!(
                "{pack}: identical-to-en list grew to {total} entries against a per-pack budget of {expected_total}"
            ));
        } else if total < expected_total {
            violations.push(format!(
                "{pack}: identical-to-en list shrank to {total} entries against a per-pack budget of {expected_total}; lower its budget"
            ));
        }
    }
    let pack_set: BTreeSet<&str> = packs.iter().copied().collect();
    for &(pack, _) in budgets {
        if !pack_set.contains(pack) {
            violations.push(format!("{pack}: stale per-pack identical-to-en budget entry"));
        }
    }
    if violations.is_empty() {
        Ok(())
    } else {
        Err(violations.join("\n  "))
    }
}

#[test]
fn per_pack_identical_to_en_growth_enforces_each_pack_separately() {
    let neutral = |pack: &str, code: &str| IdenticalToEnEntry {
        pack: pack.to_owned(),
        code: code.to_owned(),
        field: "message".to_owned(),
        reason: "language-neutral".to_owned(),
    };
    let debt = |pack: &str, code: &str| IdenticalToEnEntry {
        pack: pack.to_owned(),
        code: code.to_owned(),
        field: "message".to_owned(),
        reason: "untranslated-debt".to_owned(),
    };
    assert_eq!(
        per_pack_exact_budget_verdict(
            &["ar", "es"],
            &[neutral("ar", "E0576"), neutral("es", "E0576")],
            &[("ar", 1), ("es", 1)],
            0,
        ),
        Ok(())
    );
    let under = per_pack_exact_budget_verdict(&["ar", "es"], &[neutral("ar", "E0576")], &[("ar", 1), ("es", 1)], 0)
        .expect_err("dropping an entry must require lowering that pack's budget");
    assert!(under.contains("lower its budget"), "got: {under}");
    let regrow = per_pack_exact_budget_verdict(
        &["ar", "es"],
        &[neutral("ar", "E0576"), neutral("es", "E0576")],
        &[("ar", 1), ("es", 0)],
        0,
    )
    .expect_err("adding an entry back to a zero-budget pack must fail");
    assert!(regrow.contains("grew to 1"), "got: {regrow}");
    let err = per_pack_exact_budget_verdict(
        &["ar", "es"],
        &[neutral("ar", "E0576"), debt("es", "E0503")],
        &[("ar", 1), ("es", 1)],
        0,
    )
    .expect_err("untranslated debt must fail");
    assert!(err.contains("es (untranslated-debt)"), "got: {err}");
}

/// Every translated pack's exemption list is budgeted per pack with exact
/// shrink-only ceilings: untranslated English debt must remain zero, and
/// lowering a pack's entries requires lowering its recorded ceiling.
#[test]
fn locale_pack_completeness_identical_to_en_list_does_not_grow() {
    let packs = translated_packs();
    let entries = load_identical_to_en_entries();
    per_pack_exact_budget_verdict(
        &packs,
        &entries,
        IDENTICAL_TO_EN_PACK_BUDGETS,
        IDENTICAL_TO_EN_UNTRANSLATED_DEBT_PER_PACK_BUDGET,
    )
    .unwrap_or_else(|err| panic!("{err}"));
}

/// Two entries naming the same (pack, code, field) are growth by
/// another route: the second can never exempt a row the first does not, so a
/// duplicate is dead weight that must fail before it lands.
#[test]
fn identical_to_en_entries_are_unique() {
    let mut seen = BTreeSet::new();
    let mut duplicates = Vec::new();
    for entry in load_identical_to_en_entries() {
        let name = format!("{} {} {}", entry.pack, entry.code, entry.field);
        let key = (entry.pack, entry.code, entry.field);
        if !seen.insert(key) {
            duplicates.push(name);
        }
    }
    assert!(
        duplicates.is_empty(),
        "identical-to-en entries repeat a (pack, code, field): {}",
        duplicates.join(", ")
    );
}

/// The two sanctioned reason classes for exemption entries.
fn reason_class_is_sanctioned(reason: &str) -> bool {
    reason == "language-neutral" || reason.starts_with("untranslated-debt:")
}

/// A field is exempt when an entry names the exact (pack, code, field).
fn is_exempt(exemptions: &[IdenticalToEnEntry], pack: &str, code: &str, field: &str) -> bool {
    exemptions
        .iter()
        .any(|entry| entry.pack == pack && entry.code == code && entry.field == field)
}

/// Every text field of `pack` whose value equals the `en` pack's value for the
/// same flat code and field, as `(code, field)` pairs.
///
/// Rows missing from `en` are skipped: their absence is the scaffold key-set
/// gate's business, not an equality fact. A translated row missing only `help`
/// compares `message` alone.
fn fields_identical_to_en(pack: &LocalePack, en_pack: &LocalePack) -> Vec<(String, String)> {
    let mut identical = Vec::new();
    for (code, template) in &pack.diagnostics {
        let Some(en_template) = en_pack.diagnostics.get(code) else {
            continue;
        };
        for (field, ours, theirs) in [
            ("message", Some(template.message.as_str()), Some(en_template.message.as_str())),
            ("help", template.help.as_deref(), en_template.help.as_deref()),
        ] {
            if ours.is_some() && ours == theirs {
                identical.push((code.clone(), field.to_string()));
            }
        }
    }
    identical
}

/// Every diagnostics text field of `en_pack` that `pack` does not have, as
/// `(code, field)` pairs, sorted for a deterministic report.
///
/// A missing flat code row reports its `message` (and `help` when `en` has
/// one). A row that exists but drops `help` reports only that field: `message`
/// is not optional in the pack shape, so a present row never lacks it.
fn fields_absent_from_pack(pack: &LocalePack, en_pack: &LocalePack) -> Vec<(String, String)> {
    let mut absent = Vec::new();
    for (code, en_template) in &en_pack.diagnostics {
        let Some(template) = pack.diagnostics.get(code) else {
            absent.push((code.clone(), "message".to_string()));
            if en_template.help.is_some() {
                absent.push((code.clone(), "help".to_string()));
            }
            continue;
        };
        if en_template.help.is_some() && template.help.is_none() {
            absent.push((code.clone(), "help".to_string()));
        }
    }
    absent.sort();
    absent
}

#[test]
fn fields_absent_from_pack_reports_missing_row_and_missing_help() {
    let en_pack = LocalePack::from_toml_str(
        r#"
[pack]
id = "en"
fallback = ["la"]

[diagnostics.E0326]
message = "expected function name"
help = "add a function name"

[diagnostics.E0327]
message = "row without help"

[diagnostics.E0328]
message = "row with help"
help = "row help text"

[llm]
system_prompt_snippet = "emit English reader-locale Faber"
exemplars = ["./exemplars/salve-munde.en.fab"]
"#,
    )
    .expect("en fixture pack should validate");

    // The translated pack keeps the complete E0326 row and only E0328's
    // message: exactly two absences (E0327.message and E0328.help).
    let translated = LocalePack::from_toml_str(
        r#"
[pack]
id = "th-TH"
fallback = ["la"]

[diagnostics.E0326]
message = "ข้อความหลัก"
help = "ความช่วยเหลือหลัก"

[diagnostics.E0328]
message = "ข้อความปัญหา"

[llm]
system_prompt_snippet = "emit Thai reader-locale Faber"
exemplars = ["./exemplars/salve-munde.th-TH.fab"]
"#,
    )
    .expect("translated fixture pack should validate");

    assert_eq!(
        fields_absent_from_pack(&translated, &en_pack),
        vec![
            ("E0327".to_string(), "message".to_string()),
            ("E0328".to_string(), "help".to_string()),
        ]
    );

    let complete = LocalePack::from_toml_str(
        r#"
[pack]
id = "vi"
fallback = ["la"]

[diagnostics.E0326]
message = "thông báo chính"
help = "trợ giúp chính"

[diagnostics.E0327]
message = "hàng vấn đề không có trợ giúp"

[diagnostics.E0328]
message = "hàng vấn đề có trợ giúp"
help = "trợ giúp vấn đề"

[llm]
system_prompt_snippet = "emit Vietnamese reader-locale Faber"
exemplars = ["./exemplars/salve-munde.vi.fab"]
"#,
    )
    .expect("complete fixture pack should validate");

    assert_eq!(fields_absent_from_pack(&complete, &en_pack), Vec::new());
}

/// The verdict for a pack's absent-row count against its exact budget.
///
/// The budget is exact: it may only go down, and it must be lowered in the
/// same change that translates rows. Under budget is therefore an error too,
/// not harmless slack.
fn budget_verdict(actual: usize, budget: usize) -> Result<(), String> {
    match actual.cmp(&budget) {
        std::cmp::Ordering::Equal => Ok(()),
        std::cmp::Ordering::Greater => Err(format!(
            "pack is over its absent-rows budget: {actual} absent rows against a budget of {budget}"
        )),
        std::cmp::Ordering::Less => Err(format!("lower the budget to {actual}")),
    }
}

#[test]
fn absent_rows_budget_equal_is_ok() {
    assert_eq!(budget_verdict(7, 7), Ok(()));
}

#[test]
fn absent_rows_budget_actual_over_budget_is_err() {
    let err = budget_verdict(6, 5).expect_err("over budget must be an error");
    assert!(
        err.contains('6') && err.contains('5'),
        "error should name both numbers: {err:?}"
    );
    assert!(err.contains("over"), "error should say the pack is over budget: {err:?}");
}

#[test]
fn absent_rows_budget_actual_under_budget_is_err() {
    let err = budget_verdict(3, 5).expect_err("under budget must be an error");
    // The budget is exact: it may only go down, and the fix is to lower it.
    assert!(err.contains("lower the budget to 3"), "error should say how to fix it: {err:?}");
}

/// A translated pack must not carry diagnostics text copied from `en`.
///
/// Equality with `en` is tolerated only through `locale/identical-to-en/<pack>.toml`,
/// so copied English is always a recorded, reviewable decision. The list may
/// only shrink: a translation must delete its entry.
#[test]
fn locale_pack_completeness_translated_packs_do_not_ship_english_rows_unless_exempt() {
    let en_pack = owned_pack("en");
    let exemptions = load_identical_to_en_entries();
    let mut failures = Vec::new();
    for locale in translated_packs() {
        let pack = owned_pack(locale);
        for (code, field) in fields_identical_to_en(&pack, &en_pack) {
            if !is_exempt(&exemptions, locale, &code, &field) {
                failures.push(format!("{locale} ships English text for {code}.{field}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "translated packs ship diagnostics text byte-equal to en without an exemption in {}:\n  {}",
        identical_to_en_dir().display(),
        failures.join("\n  ")
    );
}

/// An exemption entry must name a live field that still equals `en`.
///
/// The list cannot rot: a deleted row, a deleted field, or a field that HAS
/// been translated makes the entry stale, and the test fails until the entry
/// is removed (or corrected). Unknown packs, unknown fields, and
/// off-vocabulary reasons are stale too.
#[test]
fn locale_pack_completeness_identical_to_en_exemptions_must_stay_live() {
    let en_pack = owned_pack("en");
    let exemptions = load_identical_to_en_entries();
    let packs: HashMap<&str, LocalePack> = translated_packs()
        .into_iter()
        .map(|locale| (locale, owned_pack(locale)))
        .collect();
    let mut stale = Vec::new();
    for entry in &exemptions {
        let name = format!("{} {} {}", entry.pack, entry.code, entry.field);
        let Some(pack) = packs.get(entry.pack.as_str()) else {
            stale.push(format!("{name}: pack is not one of the translated packs this gate covers"));
            continue;
        };
        let Some(row) = pack.diagnostics.get(&entry.code) else {
            stale.push(format!("{name}: row no longer exists; delete the entry"));
            continue;
        };
        let ours = match entry.field.as_str() {
            "message" => Some(row.message.as_str()),
            "help" => row.help.as_deref(),
            _ => None,
        };
        let Some(ours) = ours else {
            stale.push(format!("{name}: field no longer exists; delete the entry"));
            continue;
        };
        let Some(theirs) = english_field_text(&en_pack, &entry.code, &entry.field) else {
            stale.push(format!("{name}: the en side of the field no longer exists; delete the entry"));
            continue;
        };
        if ours != theirs {
            stale.push(format!(
                "{name}: translated ({ours:?} != {theirs:?}); delete the entry — the list may only shrink"
            ));
        }
        if !reason_class_is_sanctioned(&entry.reason) {
            stale.push(format!(
                "{name}: reason {:?} is not one of the two sanctioned classes (language-neutral, untranslated-debt)",
                entry.reason
            ));
        }
    }
    assert!(
        stale.is_empty(),
        "stale exemptions in {}:\n  {}",
        identical_to_en_dir().display(),
        stale.join("\n  ")
    );
}

/// `locale/absent-rows-budget.toml`.
#[derive(serde::Deserialize)]
struct AbsentRowsBudgetFile {
    budget: BTreeMap<String, usize>,
}

/// `locale/absent-rows-budget.toml` stays retired at zero for every translated pack.
/// Missing diagnostic rows in translated packs are deferred to the periodic
/// localization sweep (`locale_sweep_translated_packs_have_zero_absent_rows`).
#[test]
fn locale_pack_completeness_translated_packs_have_no_unbudgeted_absent_rows() {
    let path = absent_rows_budget_path();
    let source = std::fs::read_to_string(&path).unwrap_or_else(|err| panic!("read {}: {err:?}", path.display()));
    let parsed: AbsentRowsBudgetFile =
        toml::from_str(&source).unwrap_or_else(|err| panic!("parse {}: {err:?}", path.display()));
    let mut failures = Vec::new();
    for locale in translated_packs() {
        let Some(&budget) = parsed.budget.get(locale) else {
            panic!("{} has no budget entry for {locale}", path.display());
        };
        if budget != 0 {
            failures.push(format!(
                "{locale}: non-zero absent-rows budget {budget} (debt retired; must be 0)"
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "translated pack absent-rows budgets must remain 0 in {}:\n  {}",
        path.display(),
        failures.join("\n  ")
    );
}

/// Sweep/release gate: every translated pack owns 100% of `en`'s diagnostic rows.
#[test]
#[ignore = "locale sweep gate; run with scripta/check-locale-sweep"]
fn locale_sweep_translated_packs_have_zero_absent_rows() {
    let en_pack = owned_pack("en");
    let mut failures = Vec::new();
    for locale in translated_packs() {
        let pack = owned_pack(locale);
        let absent = fields_absent_from_pack(&pack, &en_pack);
        let actual = absent.len();
        if let Err(err) = budget_verdict(actual, 0) {
            let mut failure = format!("{locale}: {err}");
            if actual > 0 {
                let keys: Vec<String> = absent
                    .iter()
                    .take(20)
                    .map(|(code, field)| format!("{code}.{field}"))
                    .collect();
                failure.push_str(&format!("\n    {}", keys.join("\n    ")));
            }
            failures.push(failure);
        }
    }
    assert!(
        failures.is_empty(),
        "translated packs have pending absent diagnostic rows (run `python3 scripta/locale-pack-tool.py pending --all`):\n  {}",
        failures.join("\n  ")
    );
}

/// The `en` pack's text for one exempted field, if the row and field exist.
fn english_field_text<'a>(en_pack: &'a LocalePack, code: &str, field: &str) -> Option<&'a str> {
    let row = en_pack.diagnostics.get(code)?;
    match field {
        "message" => Some(row.message.as_str()),
        "help" => row.help.as_deref(),
        _ => None,
    }
}

/// The brace-bearing pack rows (corpus coverage I3, template escaping) must
/// render their literal braces instead of being read as placeholders. `{{` is
/// the renderer's literal-brace escape, so a pack doubles the
/// opening brace of a quoted braced form.
#[test]
fn installed_packs_render_braced_templates_literally() {
    const PLAIN_ROWS: &[(DiagnosticId, &[(&str, &str)])] = &[
        (DiagnosticId::ConstructionSpreadRemoved, &[("sparge", "…"), ("ex", "…")]),
        (DiagnosticId::RecordConversionRequiresReconstruction, &[]),
        (DiagnosticId::InferredConstructorAmbiguousUnion, &[]),
        (DiagnosticId::InferredConstructorEntriesNeedMap, &[]),
        (DiagnosticId::InferredConstructorFieldsForMap, &[]),
    ];
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);

        let escape = diagnostic_with_id(DiagnosticId::UnknownEscape, vec![diagnostic_arg("escape", "q")]);
        let rendered = pack
            .render_diagnostic_text(&escape)
            .unwrap_or_else(|err| panic!("{locale} UnknownEscape should render: {err:?}"))
            .unwrap_or_else(|| panic!("{locale} UnknownEscape row should exist"));
        assert!(
            rendered.message.contains("u{...}"),
            "{locale} UnknownEscape must render `u{{{{...}}` as `u{{...}}`: {}",
            rendered.message
        );
        assert!(
            !rendered
                .message
                .contains("locale pack template missing placeholder"),
            "{locale} UnknownEscape must not miss a template placeholder: {}",
            rendered.message
        );

        let no_expected = diagnostic_with_id(DiagnosticId::InferredConstructorNoExpectedType, vec![]);
        let rendered = pack
            .render_diagnostic_text(&no_expected)
            .unwrap_or_else(|err| panic!("{locale} InferredConstructorNoExpectedType should render: {err:?}"))
            .unwrap_or_else(|| panic!("{locale} InferredConstructorNoExpectedType row should render"));
        assert!(
            !rendered
                .message
                .contains("locale pack template missing placeholder"),
            "{locale} InferredConstructorNoExpectedType must not miss a template placeholder: {}",
            rendered.message
        );
        // The row is owned by en/la and translated packs carrying E1371; other
        // packs preserve fallback prose with a missing-row marker, so only owning
        // packs prove the literal brace.
        if pack
            .diagnostics
            .contains_key(crate::diagnostics::DiagnosticId::InferredConstructorNoExpectedType.code())
        {
            assert!(
                rendered.message.contains("{ … }"),
                "{locale} InferredConstructorNoExpectedType must render its literal braces: {}",
                rendered.message
            );
        }

        for &(id, args) in PLAIN_ROWS {
            let code = id.code();
            let diagnostic_args: Vec<_> = args
                .iter()
                .map(|(name, value)| diagnostic_arg(name, *value))
                .collect();
            let diagnostic = diagnostic_with_id(id, diagnostic_args);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .unwrap_or_else(|err| panic!("{locale} {code} ({id:?}) should render: {err:?}"))
                .unwrap_or_else(|| panic!("{locale} {code} ({id:?}) row should render"));
            assert!(
                !rendered
                    .message
                    .contains("locale pack template missing placeholder")
                    && !rendered
                        .help
                        .as_deref()
                        .is_some_and(|help| help.contains("locale pack template missing placeholder")),
                "{locale} {code} ({id:?}) must not miss a template placeholder: {} / {:?}",
                rendered.message,
                rendered.help
            );
        }
    }
}

#[test]
fn evm_refusal_templates_accept_the_structured_backend_facts() {
    let diagnostic = crate::Diagnostic::codegen_error("experimental backend refusal")
        .with_bridged_id(DiagnosticId::EvmUnsupported)
        .with_arg("target", "evm")
        .with_arg("reason", "unsupported_type")
        .with_arg("shape", "f64");
    for locale in ["en", "la"] {
        let pack = installed_pack(locale);
        assert!(
            pack.diagnostics
                .contains_key(crate::diagnostics::DiagnosticId::EvmUnsupported.code())
        );
        assert!(
            pack.render_diagnostic_text(&diagnostic)
                .expect("structured arguments render")
                .is_some()
        );
    }
}

#[test]
fn attention_issue_templates_render_in_all_installed_packs() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        for id in [
            DiagnosticId::AttentionPolicyUnknown,
            DiagnosticId::AttentionShapeUnsupported,
            DiagnosticId::AttentionElementUnsupported,
            DiagnosticId::AttentionCachedPending,
        ] {
            assert_diagnostic_template(&pack, id);
            let diagnostic = diagnostic_with_id(id, vec![]);
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("attention diagnostic template should render")
                .expect("attention diagnostic row should exist");
            assert!(!rendered.message.is_empty(), "{locale}.{id:?}");
            assert!(rendered.help.is_some(), "{locale}.{id:?}");
        }
    }
}

#[test]
fn tensor_lockstep_shape_issue_renders_in_all_installed_packs() {
    let id = DiagnosticId::ForLoopLockstepTensorShapeUnproven;
    let diagnostic = diagnostic_with_id(id, vec![]);
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        assert_diagnostic_template(&pack, id);
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("shape diagnostic template should render")
            .expect("shape diagnostic row should exist");
        let row = &pack.diagnostics[id.code()];
        assert_eq!(rendered.message, row.message, "{locale}.{id:?}");
        assert!(rendered.help.is_some(), "{locale}.{id:?}");
    }
}

#[test]
fn retired_fragment_help_names_localized_kernel_and_function() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let diagnostic = parse_diagnostic(
            DiagnosticId::KernelFragmentModeRetired,
            ParseErrorKind::AnnotationInvalid,
            vec![diagnostic_arg("keyword", "fragment")],
        );
        let rendered = pack
            .render_diagnostic_text(&diagnostic)
            .expect("render")
            .expect("row");
        let help = rendered.help.expect("migration help");
        for key in ["nucleum", "functio"] {
            assert!(
                help.contains(&format!("`{}`", pack.keywords[key].canonical)),
                "{locale}: missing {key} in {help}"
            );
        }
        assert!(rendered.message.contains("fragment"), "{locale}: {}", rendered.message);
    }
}

#[test]
fn retired_ordering_templates_render_both_glyphs_in_all_owned_packs() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        assert_diagnostic_template(&pack, DiagnosticId::OrderingGlyphRetired);
        for (glyph, replacement) in [("≤", "≼"), ("≥", "≽")] {
            let diagnostic = diagnostic_with_id(
                DiagnosticId::OrderingGlyphRetired,
                vec![
                    diagnostic_arg("glyph", glyph),
                    diagnostic_arg("replacement", replacement),
                ],
            );
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("template renders")
                .expect("row exists");
            for text in [&rendered.message, rendered.help.as_ref().expect("migration help")] {
                assert!(text.contains(glyph), "{locale}: missing glyph");
                assert!(text.contains(replacement), "{locale}: missing replacement");
            }
        }
    }
}

#[test]
fn retired_extrema_templates_render_both_glyphs_in_all_installed_packs() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = owned_pack(locale);
        assert_diagnostic_template(&pack, DiagnosticId::ExtremaGlyphRetired);
        for (glyph, replacement) in [("⤒", "⊔"), ("⤓", "⊓")] {
            let diagnostic = diagnostic_with_id(
                DiagnosticId::ExtremaGlyphRetired,
                vec![
                    diagnostic_arg("glyph", glyph),
                    diagnostic_arg("replacement", replacement),
                ],
            );
            let rendered = pack
                .render_diagnostic_text(&diagnostic)
                .expect("template renders")
                .expect("row exists");
            assert!(rendered.message.contains(glyph), "{locale}: missing glyph");
            assert!(rendered.message.contains(replacement), "{locale}: missing replacement");
        }
    }
}

#[test]
fn extrema_glyph_tokens_are_invariant_across_installed_reader_packs() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let result = lex_with_locale_pack("⊔ ⊓ ⤒ ⤓", &installed_pack(locale));
        assert!(result.errors.is_empty(), "{locale}: {:?}", result.errors);
        let kinds: Vec<_> = result
            .tokens
            .iter()
            .map(|token| token.kind.clone())
            .collect();
        assert_eq!(
            kinds,
            vec![
                TokenKind::Maximum,
                TokenKind::Minimum,
                TokenKind::RetiredGlyph {
                    canonical: radix_lexer::CanonicalGlyphToken::Maximum,
                    id: radix_diagnostics::DiagnosticId::ExtremaGlyphRetired,
                },
                TokenKind::RetiredGlyph {
                    canonical: radix_lexer::CanonicalGlyphToken::Minimum,
                    id: radix_diagnostics::DiagnosticId::ExtremaGlyphRetired,
                },
                TokenKind::Eof
            ],
            "{locale}"
        );
    }
}

#[test]
fn extrema_glyph_expressions_parse_in_all_installed_reader_packs() {
    for locale in crate::locale::installed_locale_registry().all_ids() {
        let pack = installed_pack(locale);
        let sit = pack.keyword_surface(TokenKind::Sit).expect("localized sit");
        let numerus = pack.type_surface(TypeBindingKind::Primitive(Primitive::Int));
        for (expression, outer_op, inner_op) in [
            ("1 ⊔ 2 ⊓ 3", BinOp::Minimum, BinOp::Maximum),
            ("1 ⊓ 2 ⊔ 3", BinOp::Maximum, BinOp::Minimum),
        ] {
            let source = format!("{sit} {numerus} value ← {expression}");
            let parsed = parse(lex_with_locale_pack(&source, &pack));
            assert!(parsed.success(), "{locale}: {:?}", parsed.errors);
            let program = parsed.program.as_ref().expect("program");
            let StmtKind::Var(var) = &program.statements[0].kind else {
                panic!("{locale}: expected variable declaration");
            };
            let ExprKind::Binary(outer) = &var.init.as_deref().expect("initializer").kind else {
                panic!("{locale}: expected outer binary expression");
            };
            assert_eq!(outer.op, outer_op, "{locale}");
            let ExprKind::Binary(inner) = &outer.lhs.kind else {
                panic!("{locale}: expected left-associated expression");
            };
            assert_eq!(inner.op, inner_op, "{locale}");
        }
    }
}
