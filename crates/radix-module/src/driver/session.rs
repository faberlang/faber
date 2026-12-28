//! Caller policy and shared memo lifetime for the module driver's front end and output routes.
//!
//! `Config` carries target, reader-locale, warning, import, and lowering choices. `Session` owns
//! one config plus shared import-target, provider-analysis, namespace-parse, and package-root
//! memos. `Session::new` starts fresh memo identity; `Session::re_wrap` changes per-module policy
//! without discarding the run's caches. Import discovery in `program::compile` and
//! `import_resolve` fills those cells; this file does not read source files or perform analysis.
//! `driver` consumes the policy to sequence phases and `qualify` rechecks target/device policy.
//!
//! Defaults select Rust and explanatory comments, but do not check whether that backend is
//! compiled in. Constructing a default config probes for a development locale directory; reader
//! pack loading happens later or in `with_latin_locale`. Loader callbacks may have caller-defined
//! effects. Builders do not validate target availability, paths, diagnostic codes, or option
//! combinations; consuming phases own those diagnostics.
//!
//! Memos use `Rc<RefCell<_>>`, so a session is neither `Send` nor `Sync`. Cloning memo handles and
//! re-wrapping share cached successes and failures; source changes do not automatically
//! invalidate entries. Callers should start a new session for a new source snapshot and keep
//! cache-affecting policy coherent when re-wrapping within a run.

use super::target_bindings::TargetBindings;
use crate::codegen::{HostEnvironment, OutputMode, Target};
use crate::diagnostics::{
    Diagnostic, DiagnosticEntry, DiagnosticGroups, Edition, Severity, is_known_diagnostic_code, lookup_by_code,
};
use crate::locale::LocalePack;
use handroll::FxHashMap;
/// Device-helper admission policy owned by `radix_types`, shared with semantic analysis.
pub use radix_types::DeviceMode;
use radix_types::KernelLowering;
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::PathBuf;

/// Virtual root for build-matched Norma source overlays. No directory is created.
pub const EMBEDDED_NORMA_ROOT: &str = "<faber-embedded-stdlib>/norma/src";
use std::rc::Rc;
use std::sync::Arc;

/// Tri-state enforcement level for a diagnostic rule in [`DiagnosticPolicy`].
///
/// Hard errors (`Severity::Error`, including `E####` and `edition >= retired`
/// deprecations) are never affected by any level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosticLevel {
    /// Suppress matching non-error diagnostics (warnings and info advisories).
    Allow,
    /// Report matching non-error diagnostics as `Severity::Warning`.
    /// Promotes matching `Severity::Info` advisories (such as soft deprecations) to warnings.
    Warn,
    /// Promote matching non-error diagnostics (`Severity::Warning` or `Severity::Info`) to
    /// `Severity::Error`.
    Deny,
}

impl DiagnosticLevel {
    /// Parse an exact lowercase level spelling (`allow`, `warn`, `deny`).
    #[must_use]
    pub fn parse(spelling: &str) -> Option<Self> {
        match spelling {
            "allow" => Some(Self::Allow),
            "warn" => Some(Self::Warn),
            "deny" => Some(Self::Deny),
            _ => None,
        }
    }

    /// Canonical lowercase spelling used in CLI help and `faber.toml [diagnostics]`.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Allow => "allow",
            Self::Warn => "warn",
            Self::Deny => "deny",
        }
    }
}

impl fmt::Display for DiagnosticLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Target selector for a [`DiagnosticRule`]: a named group, a catalog code, or all
/// warning-severity diagnostics (`--deny-warnings` override layer).
///
/// Legacy `CODE:issue` slugs are explicitly rejected by [`Self::parse_known`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiagnosticSelector {
    /// Named warning/advisory group (`deprecated`, `future-incompat`, `perf`, `style`, `all`).
    Group(DiagnosticGroups),
    /// Single diagnostic code (flat `[WI]nnnn` or legacy code during transition).
    Code(String),
    /// All warning-severity diagnostics (excludes `Severity::Info` and soft deprecations
    /// unless an earlier rule promoted them to `Warn`). Used to layer `--deny-warnings`
    /// above manifest rules while keeping explicit CLI `--allow` exceptions below it.
    Warnings,
}

impl DiagnosticSelector {
    /// Parse a selector against known named groups and registered catalog codes.
    ///
    /// Rejects empty strings, legacy `CODE:issue` slugs (any string containing `:`),
    /// and unrecognized names.
    #[must_use]
    pub fn parse_known(raw: &str) -> Option<Self> {
        if raw.is_empty() || raw.contains(':') {
            return None;
        }
        if let Some(group) = DiagnosticGroups::parse_group(raw) {
            return Some(Self::Group(group));
        }
        if is_known_diagnostic_code(raw) {
            return Some(Self::Code(raw.to_owned()));
        }
        None
    }

    /// Construct a selector from a raw string without catalog validation.
    ///
    /// Named groups are recognized; all other strings are stored as [`Self::Code`].
    #[must_use]
    pub fn from_raw(raw: &str) -> Self {
        if let Some(group) = DiagnosticGroups::parse_group(raw) {
            Self::Group(group)
        } else {
            Self::Code(raw.to_owned())
        }
    }

    /// Relative specificity rank used when ordering unordered maps such as `faber.toml [diagnostics]`.
    ///
    /// `all` (0) < narrow named groups (1) < individual codes (2).
    #[must_use]
    pub const fn specificity(&self) -> u8 {
        match self {
            Self::Warnings => 0,
            Self::Group(group) if group.bits() == DiagnosticGroups::ALL.bits() => 0,
            Self::Group(_) => 1,
            Self::Code(_) => 2,
        }
    }

    /// Return whether this selector matches `diag` (with optional resolved registry `entry`).
    ///
    /// Callers must handle `Severity::Error` before consulting selectors.
    #[must_use]
    pub fn matches(&self, diag: &Diagnostic, entry: Option<&DiagnosticEntry>) -> bool {
        match self {
            Self::Warnings => diag.severity == Severity::Warning && !entry.is_some_and(|e| e.deprecation.is_some()),
            Self::Group(group) => {
                if *group == DiagnosticGroups::ALL {
                    diag.severity != Severity::Error
                } else {
                    entry.is_some_and(|e| group.matches_entry(e))
                }
            }
            Self::Code(selector_code) => {
                diag.code == Some(selector_code.as_str()) || entry.is_some_and(|e| e.code == selector_code.as_str())
            }
        }
    }
}

impl fmt::Display for DiagnosticSelector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Warnings => f.write_str("warnings"),
            Self::Group(group) => {
                let name = if *group == DiagnosticGroups::DEPRECATED {
                    "deprecated"
                } else if *group == DiagnosticGroups::FUTURE_INCOMPAT {
                    "future-incompat"
                } else if *group == DiagnosticGroups::PERF {
                    "perf"
                } else if *group == DiagnosticGroups::STYLE {
                    "style"
                } else if *group == DiagnosticGroups::ALL {
                    "all"
                } else {
                    "<group>"
                };
                f.write_str(name)
            }
            Self::Code(code) => f.write_str(code),
        }
    }
}

/// Return whether `raw` is a valid CLI / `faber.toml` diagnostic selector
/// (a named group or a registered catalog code, never a legacy `CODE:issue` slug).
#[must_use]
pub fn is_known_diagnostic_selector(raw: &str) -> bool {
    DiagnosticSelector::parse_known(raw).is_some()
}

/// One ordered rule pairing a [`DiagnosticSelector`] with a [`DiagnosticLevel`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticRule {
    /// Group or code selector.
    pub selector: DiagnosticSelector,
    /// Enforcement level applied when the selector matches.
    pub level: DiagnosticLevel,
}

impl DiagnosticRule {
    /// Construct a rule from a parsed selector and level.
    #[must_use]
    pub const fn new(selector: DiagnosticSelector, level: DiagnosticLevel) -> Self {
        Self { selector, level }
    }

    /// Construct an `Allow` rule from a raw group or code string.
    #[must_use]
    pub fn allow(selector: impl AsRef<str>) -> Self {
        Self::new(DiagnosticSelector::from_raw(selector.as_ref()), DiagnosticLevel::Allow)
    }

    /// Construct a `Warn` rule from a raw group or code string.
    #[must_use]
    pub fn warn(selector: impl AsRef<str>) -> Self {
        Self::new(DiagnosticSelector::from_raw(selector.as_ref()), DiagnosticLevel::Warn)
    }

    /// Construct a `Deny` rule from a raw group or code string.
    #[must_use]
    pub fn deny(selector: impl AsRef<str>) -> Self {
        Self::new(DiagnosticSelector::from_raw(selector.as_ref()), DiagnosticLevel::Deny)
    }
}

/// Upper bound applied to non-error diagnostics inside dependency/provider compilation units.
///
/// Hard errors (`Severity::Error`, including edition-retired diagnostics) are never capped.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapLevel {
    /// Suppress all non-error diagnostics (warnings and info advisories).
    Allow,
    /// Cap promoted non-error diagnostics at `Severity::Warning`.
    Warn,
}

/// Summary counts produced when capping dependency/provider diagnostics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProviderDiagnosticSummary {
    /// Total non-error diagnostics suppressed by provider capping.
    pub suppressed_count: usize,
    /// Subset of suppressed diagnostics belonging to `DiagnosticGroups::FUTURE_INCOMPAT`.
    pub future_incompat_count: usize,
}

/// Resolve the central registry [`DiagnosticEntry`] for a [`Diagnostic`], if registered.
///
/// Checks `diagnostic_id` first, then flat [`lookup_by_code`].
#[must_use]
pub fn resolve_diagnostic_entry(diag: &Diagnostic) -> Option<&'static DiagnosticEntry> {
    if let Some(id) = diag.diagnostic_id {
        return Some(id.entry());
    }
    diag.code.and_then(lookup_by_code)
}

/// Tri-state diagnostic policy (`Allow | Warn | Deny`) applied at the compilation boundary.
///
/// Phases keep emitting their natural severities (`Error`, `Warning`, or `Info` for soft
/// deprecations). One driver step applies this policy to the final diagnostic vector before
/// `CompileResult::success()` and rendering:
/// - Hard errors (`Severity::Error`, including `E####` and `edition >= retired` deprecations)
///   are never downgraded or suppressed.
/// - `deny_warnings` (`--deny-warnings`) promotes `Severity::Warning` only; `Severity::Info`
///   advisories (including soft deprecations) remain non-fatal unless promoted by
///   `deny_deprecated` or an explicit rule.
/// - `deny_deprecated` (`--deny-deprecated`) promotes non-error diagnostics in
///   `DiagnosticGroups::DEPRECATED` (both `Info` and `Warning`) to `Severity::Error`.
/// - Explicit `rules` apply in order (later rules override earlier rules) to both
///   `Severity::Warning` and `Severity::Info`.
/// - `cap` clamps non-error outcomes (used with `CapLevel::Allow` for dependency/provider bodies).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DiagnosticPolicy {
    /// Promote remaining `Warning`-severity diagnostics to `Error` (`--deny-warnings`).
    /// Does not promote `Severity::Info` advisories or explicitly allowed diagnostics.
    pub deny_warnings: bool,

    /// Promote non-error diagnostics in `DiagnosticGroups::DEPRECATED` (both `Info` and
    /// `Warning`) to `Error` (`--deny-deprecated`).
    pub deny_deprecated: bool,

    /// Ordered selector rules (`Allow | Warn | Deny`); later matching rules win.
    pub rules: Vec<DiagnosticRule>,

    /// Optional upper bound for non-error diagnostics (e.g. `Some(CapLevel::Allow)` for providers).
    pub cap: Option<CapLevel>,
}

impl DiagnosticPolicy {
    /// Policy that promotes all `Severity::Warning` diagnostics to errors (`--deny-warnings`).
    #[must_use]
    pub fn deny_warnings() -> Self {
        Self { deny_warnings: true, ..Self::default() }
    }

    /// Policy that promotes all `deprecated` diagnostics (`Info` and `Warning`) to errors
    /// (`--deny-deprecated`).
    #[must_use]
    pub fn deny_deprecated() -> Self {
        Self { deny_deprecated: true, ..Self::default() }
    }

    /// Policy that caps all non-error diagnostics at `cap` while leaving hard errors untouched.
    #[must_use]
    pub fn capped(cap: CapLevel) -> Self {
        Self { cap: Some(cap), ..Self::default() }
    }

    /// Append an `Allow` rule for a raw selector string.
    #[must_use]
    pub fn with_allow(mut self, selector: impl AsRef<str>) -> Self {
        self.rules.push(DiagnosticRule::allow(selector));
        self
    }

    /// Append a `Warn` rule for a raw selector string.
    #[must_use]
    pub fn with_warn(mut self, selector: impl AsRef<str>) -> Self {
        self.rules.push(DiagnosticRule::warn(selector));
        self
    }

    /// Append a `Deny` rule for a raw selector string.
    #[must_use]
    pub fn with_deny(mut self, selector: impl AsRef<str>) -> Self {
        self.rules.push(DiagnosticRule::deny(selector));
        self
    }

    /// Enable `--deny-warnings`.
    #[must_use]
    pub fn with_deny_warnings(mut self) -> Self {
        self.deny_warnings = true;
        self
    }

    /// Enable `--deny-deprecated`.
    #[must_use]
    pub fn with_deny_deprecated(mut self) -> Self {
        self.deny_deprecated = true;
        self
    }

    /// Set the non-error diagnostic cap.
    #[must_use]
    pub fn with_cap(mut self, cap: CapLevel) -> Self {
        self.cap = Some(cap);
        self
    }

    /// Return whether this policy carries no switches, rules, or cap.
    #[must_use]
    pub fn is_default(&self) -> bool {
        !self.deny_warnings && !self.deny_deprecated && self.rules.is_empty() && self.cap.is_none()
    }

    /// Return whether this policy can promote any non-error diagnostic to `Severity::Error`.
    #[must_use]
    pub fn may_promote_to_error(&self) -> bool {
        if self.cap.is_some() {
            return false;
        }
        self.deny_warnings
            || self.deny_deprecated
            || self
                .rules
                .iter()
                .any(|rule| rule.level == DiagnosticLevel::Deny)
    }

    /// Merge a higher-precedence override layer (such as CLI flags) on top of `self`
    /// (such as `faber.toml [diagnostics]`).
    ///
    /// Override switches (`deny_warnings`, `deny_deprecated`) are inserted after all base
    /// rules so CLI switches override manifest `allow`/`warn` entries, and explicit override
    /// rules (`--allow`, `--warn`, `--deny`) follow those switches so targeted CLI exceptions
    /// (such as `--deny-warnings --allow WARN018`) are preserved.
    #[must_use]
    pub fn with_overrides(&self, overrides: &Self) -> Self {
        let mut rules = self.rules.clone();
        if overrides.deny_warnings {
            rules.push(DiagnosticRule::new(DiagnosticSelector::Warnings, DiagnosticLevel::Deny));
        }
        if overrides.deny_deprecated {
            rules.push(DiagnosticRule::new(
                DiagnosticSelector::Group(DiagnosticGroups::DEPRECATED),
                DiagnosticLevel::Deny,
            ));
        }
        rules.extend(overrides.rules.iter().cloned());
        Self {
            deny_warnings: self.deny_warnings,
            deny_deprecated: self.deny_deprecated,
            rules,
            cap: overrides.cap.or(self.cap),
        }
    }

    /// Resolve the effective severity of `diag` under this policy.
    ///
    /// Returns `None` when a non-error diagnostic is suppressed (`Allow` or `CapLevel::Allow`).
    /// Hard errors (`Severity::Error`) always return `Some(Severity::Error)`.
    #[must_use]
    pub fn resolve_severity(&self, diag: &Diagnostic) -> Option<Severity> {
        self.resolve_severity_with_scopes(diag, &[])
    }

    /// Resolve the effective severity of `diag` under this policy refined by lexical
    /// `@ faber allow/warn/deny(...)` scopes covering `diag.span`.
    ///
    /// Matching scopes apply outermost → innermost (largest enclosing byte range first,
    /// preserving declaration order on ties). Hard errors (`Severity::Error`, including
    /// `edition >= retired`) are never suppressed or downgraded, and `self.cap` always
    /// clamps the final non-error result last (so `CapLevel::Allow` on providers cannot
    /// be overridden by a dependency's `@ faber deny(...)`).
    #[must_use]
    pub fn resolve_severity_with_scopes(
        &self,
        diag: &Diagnostic,
        scopes: &[crate::semantic::ScopedPolicyDirective],
    ) -> Option<Severity> {
        if diag.severity == Severity::Error {
            return Some(Severity::Error);
        }

        let entry = resolve_diagnostic_entry(diag);
        // Per prior work, soft deprecations (`entry.deprecation.is_some()` and non-Error)
        // default to `Severity::Info` so `--deny-warnings` does not fail builds on
        // soft deprecations; `--deny-deprecated` or explicit rules promote them.
        let default_severity = if entry.is_some_and(|e| e.deprecation.is_some()) {
            Severity::Info
        } else {
            diag.severity
        };

        let mut effective = if self.deny_warnings && default_severity == Severity::Warning {
            Some(DiagnosticLevel::Deny)
        } else if self.deny_deprecated && entry.is_some_and(|e| DiagnosticGroups::DEPRECATED.matches_entry(e)) {
            Some(DiagnosticLevel::Deny)
        } else {
            None
        };

        for rule in &self.rules {
            let matched = match &rule.selector {
                DiagnosticSelector::Warnings => {
                    default_severity == Severity::Warning || effective == Some(DiagnosticLevel::Warn)
                }
                _ => rule.selector.matches(diag, entry),
            };
            if matched {
                effective = Some(rule.level);
            }
        }

        if !scopes.is_empty()
            && let Some(span) = diag.span
        {
            let mut matching_scopes: Vec<(usize, &crate::semantic::ScopedPolicyDirective)> = scopes
                .iter()
                .enumerate()
                .filter(|(_, scope)| scope.scope_span.start <= span.start && span.end <= scope.scope_span.end)
                .collect();
            matching_scopes.sort_by(|(idx_a, a), (idx_b, b)| {
                let len_a = a.scope_span.end.saturating_sub(a.scope_span.start);
                let len_b = b.scope_span.end.saturating_sub(b.scope_span.start);
                len_b.cmp(&len_a).then_with(|| idx_a.cmp(idx_b))
            });
            for (_, scope) in matching_scopes {
                let level = match scope.level {
                    radix_syntax::DiagnosticDirectiveLevel::Allow => DiagnosticLevel::Allow,
                    radix_syntax::DiagnosticDirectiveLevel::Warn => DiagnosticLevel::Warn,
                    radix_syntax::DiagnosticDirectiveLevel::Deny => DiagnosticLevel::Deny,
                };
                for target in &scope.targets {
                    let selector = DiagnosticSelector::from_raw(target);
                    let matched = match &selector {
                        DiagnosticSelector::Warnings => {
                            default_severity == Severity::Warning || effective == Some(DiagnosticLevel::Warn)
                        }
                        _ => selector.matches(diag, entry),
                    };
                    if matched {
                        effective = Some(level);
                    }
                }
            }
        }

        let severity = match effective {
            Some(DiagnosticLevel::Allow) => return None,
            Some(DiagnosticLevel::Warn) => Severity::Warning,
            Some(DiagnosticLevel::Deny) => Severity::Error,
            None => default_severity,
        };

        match self.cap {
            Some(CapLevel::Allow) => None,
            Some(CapLevel::Warn) => {
                if severity == Severity::Error {
                    Some(Severity::Warning)
                } else {
                    Some(severity)
                }
            }
            None => Some(severity),
        }
    }
}

/// Product-supplied resolver for a frontmatter `locale` id, installed on
/// [`Config`] by the tool that owns a pack set (faber embeds the reader
/// packs in its binary).
///
/// The driver's frontmatter pack resolver consults it only when the configured root has no
/// pack file for the id (or no root). A present but invalid filesystem pack returns its error
/// rather than falling through to the callback. This preserves explicit checkout overrides
/// while allowing installed binaries to read source-declared locales without a checkout.
/// Clones share the callback through `Arc`; no memoization is supplied by this wrapper.
#[derive(Clone)]
pub struct LocalePackLoader(LocalePackLoadFn);

/// The load function [`LocalePackLoader`] wraps.
type LocalePackLoadFn = Arc<dyn Fn(&str) -> Result<LocalePack, String> + Send + Sync>;

impl LocalePackLoader {
    /// Wrap a load function; `Err` carries the display detail for the
    /// `LOCALE003` `load_failed` diagnostic. Construction does not invoke the function.
    /// The callback owns pack lookup, any I/O, and any panic behavior.
    #[must_use]
    pub fn new(load: impl Fn(&str) -> Result<LocalePack, String> + Send + Sync + 'static) -> Self {
        Self(Arc::new(load))
    }

    /// Invoke the callback for `locale_id` without caching or validating the returned identity.
    ///
    /// # Errors
    ///
    /// Returns the callback's error detail unchanged; the driver adds diagnostic context.
    pub fn load(&self, locale_id: &str) -> Result<LocalePack, String> {
        (self.0)(locale_id)
    }
}

impl fmt::Debug for LocalePackLoader {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalePackLoader").finish_non_exhaustive()
    }
}

/// Worker-count policy for generated host programs, re-exported at the driver boundary.
pub use crate::codegen::HostWorkerCount;

/// User-facing compilation policy consumed by the driver.
///
/// Fields are public for direct construction and inspection. Builders consume and return
/// `self`, changing only the named policy unless their documentation says otherwise; they do
/// not validate combinations or enable missing Cargo features. An unavailable target is a
/// later driver failure, not a construction error. Defaults and locale-directory discovery
/// live in `Default`; this type does not own the session's memo cells.
#[allow(clippy::struct_excessive_bools)] // WHY: each policy switch is an independent option.
#[derive(Debug, Clone)]
pub struct Config {
    /// Output target identity used by qualification and emission policy.
    /// Selecting an enum value does not enable or validate its backend feature.
    pub target: Target,
    /// Optional single-entry collector for the four-target corpus experiment.
    #[doc(hidden)]
    pub entry_views: Option<(std::path::PathBuf, crate::semantic::view_qualification::ViewRequirements)>,

    /// Active Faber language edition for frontend lex/parse/semantic behavior.
    /// Defaults to [`Edition::DEFAULT`]. MIR and codegen backends never read it.
    pub edition: Edition,

    /// Whether [`Config::edition`] was explicitly selected by the caller
    /// (for example via CLI `--edition`) and must win over source frontmatter
    /// or package manifest edition settings.
    pub edition_explicit: bool,

    /// Running `faber` product version used to enforce frontmatter `faber` version constraints
    /// (`faber = "1.34.0"`, `"1.34.0 ‥ ∞"`, `"1.34.0 ‥ 2.0.0"`, `"1.34.0 … 1.38.0"`).
    /// When `None`, frontmatter constraint syntax is still validated without version comparison.
    pub faber_version: Option<super::FaberVersion>,

    /// Requested explanatory-comment policy; defaults to `true`.
    /// The module driver does not currently consult it during output dispatch.
    pub emit_comments: bool,

    /// Optional root containing `<locale-id>/pack.toml` reader packs.
    /// `None` disables filesystem lookup, not the product loader. Defaults discover the
    /// development locale directory if it exists; an installed binary may have no such root.
    pub locale_root: Option<PathBuf>,

    /// Optional product-supplied resolver for frontmatter locale ids (faber's
    /// embedded reader packs). Consulted when [`Config::locale_root`] cannot
    /// serve the id; `None` keeps filesystem-only resolution.
    pub locale_pack_loader: Option<LocalePackLoader>,

    /// Optional library-home override (provider repos such as `norma/`).
    ///
    /// Independent of [`Config::locale_root`]. Package-mode resolution owns the
    /// richer story; this slot is the test and custom-layout override.
    pub library_home: Option<PathBuf>,

    /// Whether [`Config::library_home`] uses managed store rules (scoped `@<owner>/<pkg>`
    /// providers only, refusing unscoped non-`norma` providers).
    pub library_home_managed: bool,

    /// Optional Norma-only fallback library home (e.g. embedded `lib/` holding `norma/`).
    ///
    /// Consulted only for `norma:*` imports after [`Config::library_home`] and any
    /// process-wide configured library home, before the process-wide Norma fallback and
    /// the build-time source-tree fallback.
    pub norma_fallback_home: Option<PathBuf>,

    /// Diagnostic enforcement policy applied at the compilation boundary.
    pub diagnostic_policy: DiagnosticPolicy,

    /// Optional resolved reader pack for source-surface activation.
    /// `None` normally asks the front end to resolve the default `en` pack, not Latin.
    /// With `locale_pack_explicit == true`, this slot is authoritative even when empty:
    /// `None` selects the pack-free Latin lexer rather than triggering default-pack lookup.
    /// An explicit resolved locale selection should normally provide `Some(pack)`.
    pub locale_pack: Option<LocalePack>,

    /// Whether [`Config::locale_pack`] was selected explicitly by the caller
    /// (e.g. a CLI `--locale`) and must win over any source frontmatter
    /// locale. When `false`, the source's `+++ locale = "…" +++` frontmatter
    /// takes precedence over the session pack.
    pub locale_pack_explicit: bool,

    /// Install imported library interfaces at their canonical member names instead of
    /// projecting them through [`Config::locale_pack`]'s library-member table.
    ///
    /// Re-emission validates text the Faber emitter produced, and that emitter writes
    /// canonical library member names. A target reader pack whose library-member table
    /// omits rows would otherwise skip those exports during reanalysis and report the
    /// emitted program as unresolved. Source analysis keeps the strict projection unless
    /// a caller opts out here. Defaults to `false`.
    pub identity_library_member_surfaces: bool,

    /// Permit signature-only top-level functions for library contract analysis.
    pub allow_bodyless_functions: bool,

    /// Output mode controlling access modifiers and entry-point emission (Swift only for now).
    pub output_mode: OutputMode,

    /// Explicit Swift module name for library-mode output; `None` leaves naming to codegen.
    pub module_name: Option<String>,

    /// Skip AIR op fusion on routes that perform AIR transformation.
    /// Defaults to `false`; this flag does not itself enable AIR or select an output target.
    pub no_fuse: bool,
    /// Retain linked answer handlers for the wasm32 external entry consumer.
    pub wasm32_answer_roots: bool,

    /// How `@ kernel` functions lower for the in-process run routes. `Device`
    /// (the default) keeps the device-translatable form; `Host` lowers
    /// kernels as ordinary functions for the CPU route (`--device cpu`).
    /// Emit and build routes never read it.
    pub kernel_lowering: KernelLowering,

    /// Compilation policy for device helpers: `Explicit` (the default) admits
    /// only explicitly marked device functions; `Eligible` additionally
    /// admits proved ordinary functions as private device variants.
    pub device_mode: DeviceMode,

    /// Import path templates for `§name/rest` validation and resolution.
    ///
    /// Package mode populates this from `[paths.templates]` (values are package-root
    /// relative paths as authored; the map keys are template names). When `None`,
    /// `§` forms are rejected by the import-path pass.
    pub import_path_templates: Option<std::collections::BTreeMap<String, String>>,

    /// Warning budget for per-function cognitive complexity. `None` uses the semantic
    /// default; `Some(0)` is an explicit budget, not a disabled check. Exceeding it emits a
    /// warning, which can still become fatal through `diagnostic_policy`.
    pub complexity_budget: Option<u32>,

    /// Advisory complexity budget for `@ nucleum` kernel entries. `None` uses the semantic
    /// kernel default. This does not gate kernel admission; it emits warnings that remain
    /// subject to `diagnostic_policy`.
    pub kernel_complexity_budget: Option<u32>,

    /// Advisory line budget for top-of-file header comments (`W0070`). `None` uses the
    /// semantic default (`10`); `Some(0)` disables `W0070` without affecting `W0071`.
    pub header_comment_budget: Option<u32>,

    /// The kernel safe switch (`faber run --safe`, `faber build --safe`,
    /// `safe = true` in `faber.toml`): every kernel runs at the default tier
    /// whatever its annotation says. It can only lower a tier. No environment
    /// variable sets it.
    pub deny_kernel_tiers: bool,

    /// The kernel determinism switch (`faber run --deterministic`,
    /// `deterministic = true` under `[device]` in `faber.toml`): every
    /// kernel promises bit-reproducible results on one target, with no
    /// floating-point contraction and its defined reduction order. Off, a
    /// kernel is checked within the tolerance bound instead. No environment
    /// variable sets it.
    pub deterministic_kernels: bool,
    /// Disable native routine providers.
    pub providers_none: bool,

    /// Configured maximum backing size for chunked device streaming; absent means disabled.
    pub stream_chunk_bytes: Option<std::num::NonZeroU64>,

    /// Composable set of Tier-2 HIR structural normalizers applied during Faber re-emission
    /// (for example `MIGRATION_NORMALIZE_KERNEL_HEADS`).
    ///
    /// Empty by default so ordinary `faber format` and `faber convert` preserve authored forms;
    /// `faber migrate` populates this set for HIR-backed migrations.
    pub normalize: BTreeSet<radix_diagnostics::MigrationId>,

    /// Output surface style for Faber source re-emission (`Preserve`, `Canonical`, or `Compact`).
    ///
    /// Defaults to [`radix_codegen_shared::FormatStyle::Preserve`] so ordinary `faber format`
    /// and `faber convert` retain authored syntax choices.
    pub format_style: radix_codegen_shared::FormatStyle,

    /// Optional wrap width in display columns for Faber re-emission.
    ///
    /// Matches `--width` / `[format] width`. `None` leaves emission width-unlimited.
    /// `Common` uses this existing wrap width to brace inline `if … then` lines that
    /// would not fit; it does not invent a separate column limit.
    pub format_width: Option<usize>,

    /// Skip literal-only float folding during target qualification.
    /// The Faber re-emitter requests this to retain authored expressions. Defaults to `false`;
    /// this does not undo prior folds, disable other constant folding, or independently disable
    /// `praefixum` evaluation on a non-source-preserving target.
    pub keep_authored_constants: bool,

    /// Keep parameter access markers in AST-built import signatures.
    /// Faber formatting, conversion, and checking need these markers to
    /// validate imported mutable calls against the producer declaration.
    pub preserve_imported_param_access_markers: bool,

    /// Leave `praefixum` bodies that reach an import for the package layer.
    /// Analysis never runs another module's code: with this set, a module
    /// with such a body keeps every `praefixum` initializer unevaluated; with
    /// it clear, each such body is refused (`praefixum_import_unavailable`).
    /// When no site reaches an import, local evaluation proceeds in either mode. When any
    /// site reaches an import and deferral is enabled, even independent sites wait for the
    /// package layer so that the module is evaluated in a single dependency-ordered pass.
    pub defer_imported_praefixum: bool,

    /// Policy for cross-module numeric-generic calls and exported numeric-generic templates
    /// during single-unit target qualification.
    pub cross_module_numeric_specialize: CrossModuleNumericSpecializePolicy,

    /// Opaque route-to-spelling maps for manifest-bound WGSL stages.
    /// Function maps bind provider calls, type maps admit imported stage parameter types,
    /// and annotation maps select contract-bound stages and field IO. Empty by default;
    /// unmatched library calls can fail closed in the leaf emitter. Other targets ignore them.
    pub target_bindings: TargetBindings,

    /// Whether [`Self::target_bindings`] was explicitly supplied by the caller
    /// (for example via [`Self::with_target_bindings`]), even when empty.
    ///
    /// When true (or when [`Self::target_bindings`] is non-empty), those bindings
    /// are authoritative and advisory library manifest discovery does not merge
    /// bindings from inactive targets.
    pub target_bindings_explicit: bool,

    /// Whether [`Self::target`] was explicitly chosen (CLI `--target` or manifest
    /// `[build] target`) rather than an implicit analysis default.
    ///
    /// Advisory library annotation-binding loading scopes `[target.<name>].bindings`
    /// strictly to [`Self::target`] when true, and collects order-independent
    /// per-route spelling sets across declared library target tables during
    /// target-agnostic checks when false.
    pub target_explicit: bool,

    /// Advisory route-to-spellings map loaded from imported libraries' binding
    /// manifests for lint classification only (never consumed by codegen).
    /// Entries in [`Self::target_bindings`] take precedence per route.
    pub lint_annotation_bindings: BTreeMap<String, BTreeSet<String>>,

    /// Whether the generated program receives an emitted-host worker-count policy.
    /// `None` leaves source output unchanged; a policy emits a fixed count or runtime
    /// half-core computation for Python, C, Swift, Go, and TypeScript targets.
    pub host_worker_count: Option<HostWorkerCount>,

    /// Target host runtime environment (`Process` by default; `Browser` for
    /// browser-app TypeScript emission).
    pub host_environment: HostEnvironment,

    /// Optional `(staged_file, anchor_dir)` override for inline or stdin shell sources.
    /// When `staged_file` resolves a relative import (`./helper`), `anchor_dir` (the caller's
    /// working directory) supplies both the relative import base and containment root, even when
    /// `anchor_dir` is read-only and `staged_file` lives in a temporary directory.
    pub import_base_override: Option<(PathBuf, PathBuf)>,

    /// Optional in-memory source overrides keyed by file path (used by `radix-ide`,
    /// `faber lsp`, and `faber mcp serve` so unsaved buffers are visible across
    /// multi-file import discovery without writing to disk). Empty by default.
    pub source_overlay: BTreeMap<PathBuf, String>,

    /// Shared build-matched Norma sources for standalone import discovery.
    pub embedded_norma_sources: Option<&'static BTreeMap<PathBuf, String>>,

    /// Route prefix aliases (`prefix -> "@owner/pkg[/subpath]"`) from `faber.toml`
    /// (`[dependencies]` and `[routes]`), extended per file by `+++ toml [routes]`.
    pub route_aliases: BTreeMap<String, String>,

    /// How the `clif` target produces code: an object file for the linker
    /// (the default) or an in-memory image for `faber run --target clif-jit`.
    #[cfg(feature = "mir-clif")]
    pub clif_engine: crate::ClifEngine,
}

/// Policy for cross-module numeric-generic calls and exported numeric-generic templates
/// during per-unit target qualification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CrossModuleNumericSpecializePolicy {
    /// Single-unit default: refuse cross-module numeric-generic calls with
    /// `SEM011 numeric_param_cross_module_unspecialized` and prune unreferenced templates.
    #[default]
    RefuseAndPrune,
    /// Package analysis for targets without a cross-module specialization route:
    /// refuse cross-module calls, and retain templates until the package extracts the
    /// provider's file interface (then prune).
    RefuseAndKeepTemplates,
    /// Package analysis for targets with a cross-module specialization route (Rust and
    /// package MIR): defer cross-module calls and retain templates for the package planner.
    DeferToPackage,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            target: Target::HirRust,
            entry_views: None,
            edition: Edition::DEFAULT,
            edition_explicit: false,
            faber_version: None,
            emit_comments: true,
            // Frontmatter-locale sources resolve their reader pack through the
            // language-pack root, so the default config discovers the workspace
            // `locale/` tree when one is present (no-op for installed builds).
            locale_root: discover_dev_locale_root(),
            locale_pack_loader: None,
            library_home: None,
            library_home_managed: false,
            norma_fallback_home: None,
            diagnostic_policy: DiagnosticPolicy::default(),
            locale_pack: None,
            locale_pack_explicit: false,
            identity_library_member_surfaces: false,
            allow_bodyless_functions: false,
            output_mode: OutputMode::Application,
            module_name: None,
            no_fuse: false,
            wasm32_answer_roots: false,
            kernel_lowering: KernelLowering::Device,
            device_mode: DeviceMode::Explicit,
            import_path_templates: None,
            complexity_budget: None,
            kernel_complexity_budget: None,
            header_comment_budget: None,
            deny_kernel_tiers: false,
            deterministic_kernels: false,
            providers_none: false,
            stream_chunk_bytes: None,
            normalize: BTreeSet::new(),
            format_style: radix_codegen_shared::FormatStyle::Preserve,
            format_width: None,
            keep_authored_constants: false,
            preserve_imported_param_access_markers: true,
            defer_imported_praefixum: false,
            cross_module_numeric_specialize: CrossModuleNumericSpecializePolicy::RefuseAndPrune,
            target_bindings: TargetBindings::default(),
            target_bindings_explicit: false,
            target_explicit: false,
            lint_annotation_bindings: BTreeMap::new(),
            host_worker_count: None,
            host_environment: HostEnvironment::Process,
            import_base_override: None,
            source_overlay: BTreeMap::new(),
            embedded_norma_sources: None,
            route_aliases: BTreeMap::new(),
            #[cfg(feature = "mir-clif")]
            clif_engine: crate::ClifEngine::default(),
        }
    }
}

impl Config {
    /// Create the default Rust-target policy, including development locale-root discovery.
    /// This probes directory existence but does not load a pack or check backend availability.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Install route prefix aliases (`prefix -> "@owner/pkg[/subpath]"`).
    #[must_use]
    pub fn with_route_aliases(mut self, route_aliases: BTreeMap<String, String>) -> Self {
        self.route_aliases = route_aliases;
        self
    }

    /// Install an in-memory source overlay for multi-file import discovery.
    #[must_use]
    pub fn with_source_overlay(mut self, overlay: BTreeMap<PathBuf, String>) -> Self {
        self.source_overlay = overlay;
        self
    }

    /// Attach shared standard library sources without copying them on each session clone.
    #[must_use]
    pub fn with_embedded_norma_sources(mut self, sources: &'static BTreeMap<PathBuf, String>) -> Self {
        self.embedded_norma_sources = Some(sources);
        self
    }

    /// Look up an in-memory source override for `path`, checking exact, lexically
    /// normalized, and canonicalized forms when present.
    #[must_use]
    pub fn overlay_source_for(&self, path: &std::path::Path) -> Option<&str> {
        let lookup = |path: &std::path::Path| {
            self.source_overlay
                .get(path)
                .or_else(|| {
                    self.embedded_norma_sources
                        .and_then(|sources| sources.get(path))
                })
                .map(String::as_str)
        };
        if let Some(text) = lookup(path) {
            return Some(text);
        }
        if self.source_overlay.is_empty() && self.embedded_norma_sources.is_none() {
            return None;
        }
        let normalized = lexical_normalize_overlay_path(path);
        if let Some(text) = lookup(&normalized) {
            return Some(text);
        }
        if let Ok(canonical) = std::fs::canonicalize(path)
            && let Some(text) = lookup(&canonical)
        {
            return Some(text);
        }
        if let (Some(parent), Some(file_name)) = (path.parent(), path.file_name())
            && let Ok(canonical_parent) = std::fs::canonicalize(parent)
            && let Some(text) = lookup(&canonical_parent.join(file_name))
        {
            return Some(text);
        }
        None
    }

    /// Select target policy without checking whether the backend feature is compiled in.
    #[must_use]
    pub fn with_target(mut self, target: Target) -> Self {
        self.target = target;
        self
    }

    /// Set the default Faber edition for this configuration without overriding source frontmatter.
    #[must_use]
    pub fn with_edition(mut self, edition: Edition) -> Self {
        self.edition = edition;
        self
    }

    /// Set an explicit Faber edition override (for example from CLI `--edition`) that wins over
    /// source frontmatter and package manifest settings.
    #[must_use]
    pub fn with_explicit_edition(mut self, edition: Edition) -> Self {
        self.edition = edition;
        self.edition_explicit = true;
        self
    }

    /// Set the running `faber` product version used to check frontmatter `faber` constraints.
    #[must_use]
    pub fn with_faber_version(mut self, version: &str) -> Self {
        self.faber_version = super::FaberVersion::parse_toolchain(version);
        self
    }

    /// Record whether [`Self::target`] was explicitly chosen by the caller or manifest.
    #[must_use]
    pub fn with_target_explicit(mut self, explicit: bool) -> Self {
        self.target_explicit = explicit;
        self
    }

    /// Defer import-reaching initializers, including independent sites in the same module.
    /// This only sets policy; the package caller must later invoke linked evaluation. It does
    /// not enable the `runner` feature or execute a body during configuration.
    #[must_use]
    pub fn with_defer_imported_praefixum(mut self) -> Self {
        self.defer_imported_praefixum = true;
        self
    }

    /// Set how per-unit qualification handles cross-module numeric-generic calls and templates.
    #[must_use]
    pub fn with_cross_module_numeric_specialize_policy(mut self, policy: CrossModuleNumericSpecializePolicy) -> Self {
        self.cross_module_numeric_specialize = policy;
        self
    }

    /// Enable one Tier-2 HIR structural normalizer (for example `MIGRATION_NORMALIZE_KERNEL_HEADS`).
    #[must_use]
    pub fn with_normalizer(mut self, id: radix_diagnostics::MigrationId) -> Self {
        self.normalize.insert(id);
        self
    }

    /// Replace the set of Tier-2 HIR structural normalizers enabled for Faber re-emission.
    #[must_use]
    pub fn with_normalizers(mut self, normalizers: BTreeSet<radix_diagnostics::MigrationId>) -> Self {
        self.normalize = normalizers;
        self
    }

    /// Select the output surface style (`Preserve`, `Canonical`, or `Compact`) for Faber re-emission.
    #[must_use]
    pub fn with_format_style(mut self, style: radix_codegen_shared::FormatStyle) -> Self {
        self.format_style = style;
        self
    }

    /// Select the optional wrap width used by Faber re-emission.
    #[must_use]
    pub fn with_format_width(mut self, width: Option<usize>) -> Self {
        self.format_width = width.filter(|width| *width > 0);
        self
    }

    /// Override the language-pack root used by frontmatter locale load.
    #[must_use]
    pub fn with_locale_root(mut self, path: PathBuf) -> Self {
        self.locale_root = Some(path);
        self
    }

    /// Clear any discovered or configured language-pack root so frontmatter
    /// resolution uses [`Config::locale_pack_loader`] rather than reading from
    /// a build-tree checkout.
    #[must_use]
    pub fn without_locale_root(mut self) -> Self {
        self.locale_root = None;
        self
    }

    /// Install the product-supplied frontmatter locale resolver (faber's
    /// embedded reader packs), consulted when the language-pack root cannot
    /// serve the locale id.
    #[must_use]
    pub fn with_locale_pack_loader(mut self, loader: LocalePackLoader) -> Self {
        self.locale_pack_loader = Some(loader);
        self
    }

    /// Override the library home used by package-mode provider resolution.
    #[must_use]
    pub fn with_library_home(mut self, path: PathBuf) -> Self {
        self.library_home = Some(path);
        self
    }

    /// Set the secondary library home consulted only for `norma:*` imports.
    #[must_use]
    pub fn with_norma_fallback_home(mut self, path: Option<PathBuf>) -> Self {
        self.norma_fallback_home = path;
        self
    }

    /// Install the opaque target-binding maps (route to spelling) and mark
    /// them authoritative so advisory manifest discovery does not merge
    /// bindings from other targets.
    #[must_use]
    pub fn with_target_bindings(mut self, bindings: TargetBindings) -> Self {
        self.target_bindings = bindings;
        self.target_bindings_explicit = true;
        self
    }

    /// Whether the caller explicitly supplied target bindings (either through
    /// [`Self::with_target_bindings`] or by populating [`Self::target_bindings`]).
    #[must_use]
    pub fn has_explicit_target_bindings(&self) -> bool {
        self.target_bindings_explicit || !self.target_bindings.is_empty()
    }

    /// Set the diagnostic enforcement policy applied at the compilation boundary.
    #[must_use]
    pub fn with_diagnostic_policy(mut self, policy: DiagnosticPolicy) -> Self {
        self.diagnostic_policy = policy;
        self
    }

    /// Replace the session reader pack without changing `locale_pack_explicit`.
    /// Frontmatter can override it only while that flag is false. Use
    /// `with_resolved_locale_pack` to make a caller selection authoritative.
    #[must_use]
    pub fn with_locale_pack(mut self, pack: LocalePack) -> Self {
        self.locale_pack = Some(pack);
        self
    }

    /// Install the built-in Latin (`la`) reader pack as a session default.
    ///
    /// Intended for tests of the canonical Latin surface, which must select Latin rather
    /// than rely on the front end's default English pack.
    ///
    /// The pack resolves through the same frontmatter loader as a
    /// source-declared locale, so it matches the shipped `locale/la/pack.toml`
    /// when the workspace locale root is present; otherwise it falls back to
    /// the registry-assembled [`latin_locale_pack`](crate::locale::latin_locale_pack).
    /// Load errors are deliberately swallowed in favor of that fallback. This may read the
    /// configured pack file or invoke the product callback.
    /// It is installed non-explicit, so a source's own frontmatter locale
    /// still wins, exactly like any other session default.
    #[must_use]
    pub fn with_latin_locale(mut self) -> Self {
        let pack =
            super::resolve_frontmatter_locale_pack(&self, "la").unwrap_or_else(|_| crate::locale::latin_locale_pack());
        self.locale_pack = Some(pack);
        self.locale_pack_explicit = false;
        self
    }

    /// Install a resolved reader pack as an exact caller selection that wins
    /// over any source frontmatter locale (CLI `--locale` semantics).
    #[must_use]
    pub fn with_resolved_locale_pack(mut self, pack: LocalePack) -> Self {
        self.locale_pack = Some(pack);
        self.locale_pack_explicit = true;
        self
    }

    /// Enable signature-only top-level declarations for library analysis.
    #[must_use]
    pub fn with_bodyless_functions(mut self) -> Self {
        self.allow_bodyless_functions = true;
        self
    }

    /// Install import path templates for `§name/rest` forms.
    /// An empty map enables no names; it is distinct from omitting template configuration.
    /// Paths remain authored strings, with validation and resolution deferred to consumers.
    #[must_use]
    pub fn with_import_path_templates(mut self, templates: std::collections::BTreeMap<String, String>) -> Self {
        self.import_path_templates = Some(templates);
        self
    }

    /// Set the per-function cognitive-complexity warning budget.
    #[must_use]
    pub fn with_complexity_budget(mut self, budget: u32) -> Self {
        self.complexity_budget = Some(budget);
        self
    }

    /// Set the advisory kernel-entry complexity warning budget.
    #[must_use]
    pub fn with_kernel_complexity_budget(mut self, budget: u32) -> Self {
        self.kernel_complexity_budget = Some(budget);
        self
    }

    /// Set the advisory top-of-file header-comment line budget (`0` disables `W0070`).
    #[must_use]
    pub fn with_header_comment_budget(mut self, budget: u32) -> Self {
        self.header_comment_budget = Some(budget);
        self
    }

    /// Run every kernel at the default tier (the `--safe` switch).
    #[must_use]
    pub fn with_safe_kernels(mut self) -> Self {
        self.deny_kernel_tiers = true;
        self
    }

    /// Make every kernel deterministic (the `--deterministic` switch).
    #[must_use]
    pub fn with_deterministic_kernels(mut self) -> Self {
        self.deterministic_kernels = true;
        self
    }

    /// Select the output mode for codegen (Swift only).
    #[must_use]
    pub fn with_output_mode(mut self, mode: OutputMode) -> Self {
        self.output_mode = mode;
        self
    }

    /// Set the Swift library-mode module name; `None` clears a previous explicit name.
    #[must_use]
    pub fn with_module_name(mut self, module_name: Option<String>) -> Self {
        self.module_name = module_name;
        self
    }

    /// Set the emitted-host worker-count policy. This does not choose a target or enable
    /// source emission; the consuming host-target route inserts its target-specific policy.
    #[must_use]
    pub fn with_host_worker_count(mut self, count: HostWorkerCount) -> Self {
        self.host_worker_count = Some(count);
        self
    }

    /// Select the target host runtime environment (`Process` or `Browser`).
    #[must_use]
    pub fn with_host_environment(mut self, environment: HostEnvironment) -> Self {
        self.host_environment = environment;
        self
    }

    /// Select how the `clif` target produces code.
    #[cfg(feature = "mir-clif")]
    #[must_use]
    pub fn with_clif_engine(mut self, engine: crate::ClifEngine) -> Self {
        self.clif_engine = engine;
        self
    }

    /// Skip the AIR-level op-fusion pass.
    #[must_use]
    pub fn with_no_fuse(mut self) -> Self {
        self.no_fuse = true;
        self
    }

    /// Lower `@ kernel` functions as ordinary host functions, for the CPU
    /// route that runs them on the MIR runner.
    #[must_use]
    pub fn with_host_kernels(mut self) -> Self {
        self.kernel_lowering = KernelLowering::Host;
        self
    }

    /// Select the device-helper compilation policy (`explicit` or `eligible`).
    #[must_use]
    pub fn with_device_mode(mut self, mode: DeviceMode) -> Self {
        self.device_mode = mode;
        self
    }

    /// Ensure the workspace language-pack root is configured for this session.
    ///
    /// Most sources now carry `+++ locale = "…" +++` frontmatter whose reader
    /// pack is loaded through [`Config::locale_root`], so dev/test sessions
    /// must reach the workspace `locale/` tree. [`Config::default`] already
    /// performs this discovery; this builder re-applies it for configs that
    /// were constructed with an empty locale-root slot. A discovered directory overwrites an
    /// existing root as well; if discovery fails, the existing value is retained. No pack is
    /// loaded and no failure diagnostic is produced.
    #[must_use]
    pub fn with_dev_locale_root(mut self) -> Self {
        if let Some(candidate) = discover_dev_locale_root() {
            self.locale_root = Some(candidate);
        }
        self
    }
}

/// Discover the workspace language-pack root from the source checkout layout.
///
/// Returns [`crate::locale::workspace_locale_root`] when that directory exists.
/// Returns `None` when the binary is installed outside the workspace or the
/// directory is absent. This only probes directory existence; it neither loads a reader pack
/// nor chooses the no-locale reader language.
fn discover_dev_locale_root() -> Option<PathBuf> {
    let candidate = crate::locale::workspace_locale_root();
    candidate.is_dir().then_some(candidate)
}

/// Driver-run-scoped parse-once memo for import targets.
///
/// Keyed by `(optional reader-pack id, target path)`; canonical path aliases can share entries.
/// Successful parses carry exports, declaration visibility, the file interface, and subsequently
/// analyzed provider state. Parse failures are also cached; unresolved/unreadable targets do not
/// necessarily create entries. There is no file modification-time invalidation.
pub(crate) type ImportTargetMemo = crate::program::compile::ImportTargetCache;
/// Analyzed-provider-unit memo: results keyed by effective reader-pack id, source form,
/// and canonical target path. The package-analysis carriage and the program-layer
/// import-contract walk can reach the same file under different readers or with
/// raw versus peeled source, so neither path alone nor path-plus-reader is sufficient.
pub(crate) type ProviderUnitMemo = std::collections::BTreeMap<
    (Option<String>, crate::program::compile::ProviderSourceForm, PathBuf),
    crate::driver::CarriedProviderUnit,
>;
/// Namespace-scan parse memo: one parse per (optional reader-pack id, normalized file path).
/// Shared by import-target discovery and the transitive interface walk. A stored `None`
/// records a failed source peel, lex, or parse; absence of the key means no attempt is cached.
pub(crate) type NamespaceParseMemo =
    std::collections::BTreeMap<(Option<String>, PathBuf), Option<Rc<crate::program::compile::NamespaceParseCell>>>;

/// Driver-run-scoped memo for package-root walks.
///
/// Keyed by the directory that started the walk. Every intermediate directory
/// visited during a successful (or failed) walk is filled so later imports
/// from the same package avoid repeating the walk. `None` caches that no package root was
/// found; it is not an uncomputed entry.
pub(crate) type PackageRootMemo = FxHashMap<PathBuf, Option<PathBuf>>;

/// Shared interior-mutable memo cells for one driver run.
///
/// Import targets, analyzed providers, namespace parses, and package-root walks have separate
/// tables because their keys and failure states differ. Default construction creates empty
/// cells; cloning shares all four cells rather than copying entries. `Session::re_wrap`
/// preserves this identity across file-locale and provider configs. There is no source-change
/// invalidation; dropping the last handle releases the cells. Start a fresh `Session` for a
/// new source snapshot instead of reusing stale entries.
///
/// `Rc<RefCell<_>>` expresses the single-threaded contract. Consumers must release borrow
/// guards before recursively discovering imports; overlapping mutable borrows panic.
#[derive(Clone, Default)]
pub struct SessionMemos {
    /// Parsed targets, interfaces, carried provider analyses, and cached parse failures.
    pub(crate) import_targets: Rc<RefCell<ImportTargetMemo>>,
    /// Provider analysis successes or failures keyed by reader, source form, and path.
    pub(crate) provider_units: Rc<RefCell<ProviderUnitMemo>>,
    /// Shared namespace AST/interner pairs, or `None` for a cached parse failure.
    pub(crate) namespace_parses: Rc<RefCell<NamespaceParseMemo>>,
    /// Package-root search results; `None` is a cached unsuccessful walk.
    pub(crate) package_roots: Rc<RefCell<PackageRootMemo>>,
}

/// Per-compilation driver state.
///
/// The session pairs caller-owned [`Config`] policy with driver-run-scoped [`SessionMemos`].
/// Config moves by value across re-wraps; memos retain shared identity. Phases normally borrow
/// the session immutably while import discovery fills its interior-mutable cells. Keep source
/// contents and cache-affecting policy stable within a run: cached targets are not re-read merely
/// because the config or filesystem changed. The carrier is neither `Send` nor `Sync`.
pub struct Session {
    /// Configuration shared by all phases of this compilation.
    pub config: Config,
    /// Driver-run-scoped memo cells shared across re-wraps.
    pub(crate) memos: SessionMemos,
}

impl Session {
    /// Create a session from caller-supplied configuration.
    ///
    /// Mints fresh memo cells: a new session is a new driver run. Use
    /// [`Session::re_wrap`] to mint the next per-module session value for the
    /// same run.
    #[must_use]
    pub fn new(config: Config) -> Self {
        Self { config, memos: SessionMemos::default() }
    }

    /// Mint the next per-module session value for the same driver run.
    ///
    /// The returned `Session` owns `config` (a file-scoped locale pack, a
    /// provider analysis contract) but shares memo identity with `self`, so
    /// all four memo tables are shared with the rest of the run. Does not clone the old
    /// config, validate the replacement, or clear caches.
    /// The caller is responsible for keeping policy omitted from cache keys compatible with
    /// the existing cached interfaces; re-wrapping is not source-change invalidation.
    #[must_use]
    pub fn re_wrap(&self, config: Config) -> Self {
        Self { config, memos: self.memos.clone() }
    }
}

/// Lexically collapse `.` and `..` path components without filesystem I/O.
pub(crate) fn lexical_normalize_overlay_path(path: &std::path::Path) -> PathBuf {
    use std::path::Component;
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push(component.as_os_str());
                }
            }
            Component::Prefix(_) | Component::RootDir | Component::Normal(_) => {
                normalized.push(component.as_os_str());
            }
        }
    }
    normalized
}

#[cfg(test)]
#[path = "session_test.rs"]
mod tests;
