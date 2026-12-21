//! Test-unit classification, single-inventory accounting, and package-wide focus planning.
//!
//! Built directly from an [`AnalyzedProgram`] produced by
//! [`crate::analyze::analyze_package_for_tests_retaining_library_cache`].
//! Assigns safe, collision-free transport identities (`source`, `unit_id`, `owner`) with zero
//! `::test` colons while keeping `diagnostic_path` separate for user-facing error reporting.
//! Inventories every HIR test item across `"module"` (inline `proba`), `"test_section"`, and
//! `"test_file"` units exactly once, then computes package-wide `only` (`solum`) focus before
//! emitters split output across files.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use radix_module::hir::{HirItemKind, HirTestModifier};

use crate::analyze::{AnalyzedProgram, ModuleId};
use crate::source_files::is_proba_source_path;
use crate::test_sections::{
    program_path_of_test_unit, safe_test_section_source, safe_unique_test_source,
};

/// Skip reason assigned to unfocused cases when package-wide `only` (`solum`) focus is active.
///
/// Mirrors `crates/proba/src/lib.rs` (`selection_skip_reason`).
pub const SOLUM_SKIP_REASON: &str = "faber: not selected by solum";

/// Transport classification matching `EmitterModule::kind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TestUnitKind {
    /// Production `.fab` file (may carry inline `proba` items).
    Module,
    /// Paired `+++ faber test` section whose owning production module is present in the graph.
    TestSection,
    /// Standalone `*.proba` file or test-only `.fab` file with no production owner.
    TestFile,
}

impl TestUnitKind {
    /// Wire spelling written to `package.json`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Module => "module",
            Self::TestSection => "test_section",
            Self::TestFile => "test_file",
        }
    }
}

/// One inventoried HIR test case after package-wide `only` (`solum`) focus resolution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestCaseEntry {
    /// Unit-local HIR `DefId` value.
    pub def_id: u32,
    /// Display name of the test case.
    pub name: String,
    /// Enclosing `describe` suite path joined by `/`.
    pub suite_path: String,
    /// Whether this case carries the `only` (`solum`) modifier.
    pub only: bool,
    /// Whether this case survives package-wide `only` (`solum`) focus filtering.
    pub selected: bool,
    /// Deterministic skip reason when excluded by package-wide focus.
    pub skip_reason: Option<String>,
}

/// Planned transport identity and single-inventory test list for one graph node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestUnitPlan {
    /// Owning graph node key in [`AnalyzedProgram::nodes`].
    pub module_id: ModuleId,
    /// Unit classification (`module`, `test_section`, or `test_file`).
    pub kind: TestUnitKind,
    /// Safe POSIX relative transport path (never contains `::test`).
    pub source: String,
    /// Unique `safe_path`-valid unit identity (never contains `::test`).
    pub unit_id: String,
    /// Owning production module's safe relative `source` (`TestSection` only).
    pub owner: Option<String>,
    /// User-facing relative path preserving `::test` for diagnostics only.
    pub diagnostic_path: String,
    /// HIR test cases declared directly in this unit, in HIR item order.
    pub cases: Vec<TestCaseEntry>,
}

/// Package-wide test classification, single-inventory accounting, and focus summary.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackageTestPlan {
    /// Whether package-wide `only` (`solum`) focus filtering is active.
    pub focused: bool,
    /// Whether `forbid_only` suppressed automatic activation from source `only` marks.
    pub forbid_only: bool,
    /// Total HIR test cases inventoried exactly once across all analyzed units.
    pub total_cases: usize,
    /// Count of inventoried cases carrying the `only` (`solum`) modifier.
    pub focused_cases: usize,
    /// Unique safe `unit_id`s of units containing at least one `only` case, in `ModuleId` order.
    pub focused_units: Vec<String>,
    /// One entry per node in [`AnalyzedProgram::nodes`], in `ModuleId` order.
    pub units: Vec<TestUnitPlan>,
}

impl PackageTestPlan {
    /// Look up the plan entry for `module_id`.
    #[must_use]
    pub fn unit_for(&self, module_id: &ModuleId) -> Option<&TestUnitPlan> {
        self.units.iter().find(|unit| &unit.module_id == module_id)
    }

    /// Map each [`ModuleId`] to its planned unit entry for O(log n) lookup.
    #[must_use]
    pub fn units_by_id(&self) -> BTreeMap<&ModuleId, &TestUnitPlan> {
        self.units
            .iter()
            .map(|unit| (&unit.module_id, unit))
            .collect()
    }

    /// Map each [`ModuleId`] to its safe transport `source` path.
    #[must_use]
    pub fn sources_by_id(&self) -> BTreeMap<ModuleId, String> {
        self.units
            .iter()
            .map(|unit| (unit.module_id.clone(), unit.source.clone()))
            .collect()
    }

    /// Whether the analyzed package contains at least one test unit (`test_section` or `test_file`).
    #[must_use]
    pub fn has_test_units(&self) -> bool {
        self.units
            .iter()
            .any(|unit| unit.kind != TestUnitKind::Module)
    }
}

enum ProvisionalUnit<'a> {
    Module {
        id: &'a ModuleId,
        diagnostic_path: String,
    },
    TestSuiteFile {
        id: &'a ModuleId,
        diagnostic_path: String,
    },
    PairedSection {
        id: &'a ModuleId,
        owner_source: String,
        diagnostic_path: String,
    },
    TestOnlyFab {
        id: &'a ModuleId,
        preferred_source: String,
        diagnostic_path: String,
    },
}

/// Classify all nodes in `program`, assign collision-free transport paths, inventory every HIR
/// test item once, and compute package-wide `only` (`solum`) focus.
///
/// Mirrors `crates/faber/src/commands/test.rs`: package-wide focus activates when
/// `requested_focus` is true or when `!forbid_only` and any unit carries an `only` case.
///
/// # Errors
/// Returns an error message if `relative_path` rejects any node path.
pub fn classify_and_plan_package_tests(
    program: &AnalyzedProgram,
    mut relative_path: impl FnMut(&Path) -> Result<String, String>,
    requested_focus: bool,
    forbid_only: bool,
) -> Result<PackageTestPlan, String> {
    let mut production_sources: BTreeMap<&Path, String> = BTreeMap::new();
    for node in program.nodes.values() {
        if program_path_of_test_unit(&node.path).is_none() && !is_proba_source_path(&node.path) {
            production_sources.insert(node.path.as_path(), relative_path(&node.path)?);
        }
    }

    let mut provisional = Vec::with_capacity(program.nodes.len());
    let mut used_sources = BTreeSet::new();
    let mut assigned_sources: Vec<Option<String>> = vec![None; program.nodes.len()];

    // Pass 1: reserve all real-file paths (production modules and *.proba files).
    for (idx, (id, node)) in program.nodes.iter().enumerate() {
        let diag_path = relative_path(&node.path)?;
        if let Some(owner_path) = program_path_of_test_unit(&node.path) {
            if let Some(owner_source) = production_sources.get(owner_path.as_path()) {
                provisional.push(ProvisionalUnit::PairedSection {
                    id,
                    owner_source: owner_source.clone(),
                    diagnostic_path: diag_path,
                });
            } else {
                let preferred = relative_path(&owner_path)?;
                provisional.push(ProvisionalUnit::TestOnlyFab {
                    id,
                    preferred_source: preferred,
                    diagnostic_path: diag_path,
                });
            }
        } else if is_proba_source_path(&node.path) {
            used_sources.insert(diag_path.clone());
            assigned_sources[idx] = Some(diag_path.clone());
            provisional.push(ProvisionalUnit::TestSuiteFile {
                id,
                diagnostic_path: diag_path,
            });
        } else {
            used_sources.insert(diag_path.clone());
            assigned_sources[idx] = Some(diag_path.clone());
            provisional.push(ProvisionalUnit::Module {
                id,
                diagnostic_path: diag_path,
            });
        }
    }

    // Pass 2a: claim preferred paths for test-only .fab files before paired sections disambiguate.
    for (idx, item) in provisional.iter().enumerate() {
        if let ProvisionalUnit::TestOnlyFab {
            preferred_source, ..
        } = item
            && !used_sources.contains(preferred_source)
        {
            used_sources.insert(preferred_source.clone());
            assigned_sources[idx] = Some(preferred_source.clone());
        }
    }

    // Pass 2b: assign collision-free safe paths for paired test sections and any displaced test-only .fab.
    for (idx, item) in provisional.iter().enumerate() {
        if assigned_sources[idx].is_some() {
            continue;
        }
        let chosen = match item {
            ProvisionalUnit::PairedSection { owner_source, .. } => {
                safe_test_section_source(owner_source, &used_sources)
            }
            ProvisionalUnit::TestOnlyFab {
                preferred_source, ..
            } => safe_unique_test_source(preferred_source, &used_sources),
            ProvisionalUnit::Module { .. } | ProvisionalUnit::TestSuiteFile { .. } => continue,
        };
        used_sources.insert(chosen.clone());
        assigned_sources[idx] = Some(chosen);
    }

    // Pass 3: inventory every HIR test item across all units exactly once.
    let mut total_cases = 0_usize;
    let mut focused_cases = 0_usize;
    let mut focused_units = Vec::new();
    let mut raw_units = Vec::with_capacity(provisional.len());

    for (item, safe_source) in provisional.into_iter().zip(assigned_sources) {
        let (id, kind, owner, diagnostic_path) = match item {
            ProvisionalUnit::Module {
                id,
                diagnostic_path,
            } => (id, TestUnitKind::Module, None, diagnostic_path),
            ProvisionalUnit::TestSuiteFile {
                id,
                diagnostic_path,
            } => (id, TestUnitKind::TestFile, None, diagnostic_path),
            ProvisionalUnit::PairedSection {
                id,
                owner_source,
                diagnostic_path,
            } => (
                id,
                TestUnitKind::TestSection,
                Some(owner_source),
                diagnostic_path,
            ),
            ProvisionalUnit::TestOnlyFab {
                id,
                diagnostic_path,
                ..
            } => (id, TestUnitKind::TestFile, None, diagnostic_path),
        };
        let source = safe_source.ok_or_else(|| "missing assigned transport source".to_owned())?;
        let Some(node) = program.nodes.get(id) else {
            return Err("missing analyzed node during test planning".to_owned());
        };
        let mut cases = Vec::new();
        let mut unit_has_focus = false;
        for hir_item in &node.analysis.hir.items {
            let HirItemKind::Function(func) = &hir_item.kind else {
                continue;
            };
            let Some(test) = func.test.as_ref() else {
                continue;
            };
            let only = test
                .modifiers
                .iter()
                .any(|modifier| matches!(modifier, HirTestModifier::Only));
            if only {
                focused_cases = focused_cases.saturating_add(1);
                unit_has_focus = true;
            }
            total_cases = total_cases.saturating_add(1);
            cases.push(TestCaseEntry {
                def_id: hir_item.def_id.0,
                name: node.analysis.interner.resolve(test.name).to_owned(),
                suite_path: test
                    .suite_path
                    .iter()
                    .map(|sym| node.analysis.interner.resolve(*sym))
                    .collect::<Vec<_>>()
                    .join("/"),
                only,
                selected: true,
                skip_reason: None,
            });
        }
        let unit_id = source.clone();
        if unit_has_focus {
            focused_units.push(unit_id.clone());
        }
        raw_units.push(TestUnitPlan {
            module_id: id.clone(),
            kind,
            source,
            unit_id,
            owner,
            diagnostic_path,
            cases,
        });
    }

    // Pass 4: apply package-wide focus decision uniformly across every unit.
    let focused = requested_focus || (!forbid_only && focused_cases > 0);
    if focused {
        for unit in &mut raw_units {
            for case in &mut unit.cases {
                if !case.only {
                    case.selected = false;
                    case.skip_reason = Some(SOLUM_SKIP_REASON.to_owned());
                }
            }
        }
    }

    Ok(PackageTestPlan {
        focused,
        forbid_only,
        total_cases,
        focused_cases,
        focused_units,
        units: raw_units,
    })
}

#[cfg(test)]
#[path = "test_plan_test.rs"]
mod test_plan_test;
