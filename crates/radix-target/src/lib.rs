//! Target identity and static admission policy shared across the compiler pipeline.
//!
//! Owns [`Target`], canonical and availability spellings, Cargo feature markers, package-route
//! selectors, and narrow capability predicates. [`Leaf`] owns native effect-family identity;
//! [`OutputMode`] carries source-emission intent. Target parsing and many policy answers delegate
//! to the Faber-authored `radix-target-fab` core, which depends on `faber-rt-rust`
//! (`default-features = false`). No HIR/MIR
//! nodes, type arenas, interners, diagnostics, or backend implementations enter here.
//!
//! Callers supply target values or borrowed words/routes and receive identity data, static tables,
//! or policy answers. Parsing never filters out unavailable or undiscoverable variants. Likewise,
//! a positive capability predicate does not prove that analysis succeeded, that a backend is
//! compiled in, or that a particular program can be emitted. Consumers must make those checks
//! separately; no operation here reports diagnostics, accesses files, or launches tools.
//!
//! Consumers forward their backend Cargo features to this crate's same-named marker features.
//! [`Target::is_available`] observes the features enabled for this crate in the dependency graph,
//! including Cargo feature unification, not an independently detected backend registry. Additional
//! product gates can still apply, such as `runner` for package MIR artifacts.
//!
//! Semantic qualification consumes these policies in `radix-semantic`; analyzed HIR dispatch and
//! HIR-to-MIR routing live in `radix-module/src/codegen/mod.rs` and
//! `radix-module/src/driver/mod.rs`. Command-specific check/build/run/package support is a separate
//! table in `radix-module/src/services/targets.rs`; `faber` owns writing, linking, and execution.

use std::fmt;

mod leaf;
/// Native effect-family vocabulary and route classification, defined in the `leaf` module.
pub use leaf::Leaf;

/// Compiler target identity used during analysis, qualification, and output routing.
///
/// All variants exist in every build, including targets whose Cargo features are absent. `Hir`
/// and `Mir` prefixes identify representation families, not proof that a value has been analyzed
/// or lowered. This is not a backend registry: interpreter, source-emission, serialization, and
/// product-only routes share this vocabulary, and not every variant has a module `Output` payload.
///
/// Use [`Target::as_str`] and [`Target::from_spelling`] for canonical labels,
/// [`Target::is_available`] for this crate's feature markers, and the module service capability
/// table for command support. Native-import words and availability annotations have their own
/// spelling contracts. Static capability answers remain the same when a feature is disabled;
/// a caller must still enforce availability and the backend's program-specific subset checks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    /// Core MIR interpreter identity (`stepper`), ungated in this crate.
    /// Execution goes through the runner; module codegen emission refuses this target.
    MirStepper,

    /// Rust source from analyzed HIR (`rust`), also used by product package builds.
    /// Selecting this identity does not compile the generated source into an executable.
    HirRust,

    /// TypeScript source from analyzed HIR (`ts`), with application and library emission paths.
    HirTypeScript,

    /// Go source from analyzed HIR (`go`).
    HirGo,

    /// Swift source from analyzed HIR (`swift`), with entry/visibility policy from [`OutputMode`].
    HirSwift,

    /// Python source from analyzed HIR (`python`).
    HirPython,

    /// C translation unit from analyzed HIR (`c`), served by the external
    /// `faber-emit-c` emitter plugin.
    HirC,

    /// Faber source re-emitted from analyzed HIR and its presentation sidecar (`faber`).
    /// Formatting and locale conversion use this path rather than executing the program.
    HirFaber,

    /// Target-neutral HIR analysis and the `fhir` package artifact route.
    /// Ordinary module codegen refuses it because serialization has a separate assembly boundary.
    HirFhir,

    /// WebAssembly target identity (`wasm` / `wasm-text` / `wat` spellings).
    ///
    /// Emission and the JS/browser host live in the external pure-Faber plugin
    /// `faber-emit-wasm` (`faberlang/faber-emit/wasm`), not an in-tree
    /// `radix-mir-wasm` crate. This row stays an external target
    /// (`required_feature() -> None`, `is_available() -> false`); product
    /// `faber emit` / `faber build --target wasm` dispatch through plugin
    /// discovery. `faber run` for wasm remains false — execute via the plugin
    /// host (`instantiateFaber` / Node `host.mjs`).
    MirWasm,

    /// Cranelift host-native output (`clif`), including object and JIT driver paths.
    /// Object output is relocatable; the product links it against the `runtime/clif` archive.
    MirClif,

    /// AMD device policy identity (`amd`), omitted from target discovery rows.
    ///
    /// The MIR-to-AMDGPU emitter leaf is deleted (an AMD launch goes only
    /// through KIR), so no Cargo feature backs this row and no build reports
    /// it available; the module driver refuses dispatch with
    /// `amdgpu_emit_lane_not_wired`. The row stays for the coverage,
    /// capability, and kernel-requirement tables that index device backends.
    MirAmd,

    /// Metal Shading Language target identity (`metal`).
    ///
    /// KIR-to-MSL emission lives in the canonical in-tree pure-Faber external
    /// emitter plugin `emitters/metal/` (`faber-emit-metal`), discovered via
    /// plugin protocol v1 (`faber-emitter-protocol`).
    MirMetal,

    /// Legacy source-backed package artifact (`scena`), ungated in this crate.
    /// Its builder prepares package MIR, but stores source metadata and recompiles when run;
    /// ordinary module codegen refuses this package-only route.
    MirScena,
}

/// Static integer width admission policy for non-native (`< 64`) and wide (`> 64`) widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IntWidthAdmission {
    /// Admits all static widths (`1..=65535`), both non-native and wide.
    All,
    /// Admits non-native and authored integers through 128 bits, and inferred
    /// wider intermediates subject to Rust's use-site precision checks.
    UpTo128AndInferredWide,
    /// Admits non-native and native widths through 64 bits; refuses wider widths.
    PackedAndNative,
    /// Admits native (`8/16/32/64`) and wide (`65..=65535`); refuses non-native (`< 64`).
    NativeAndWide,
    /// Admits native widths plus inferred wide arithmetic intermediates.
    ///
    /// The target lowers host integer arithmetic in its checked native carrier
    /// (the operation traps on overflow), so an intermediate the exact interval
    /// types as `i128` still lowers there; an authored wide slot (`i128`/`u128`)
    /// has no carrier and refuses by name.
    NativeAndInferredWide,
    /// Admits native widths and exact inferred signed intermediates through 128 bits.
    NativeAndExactInferred128,
    /// Admits native (`8/16/32/64`) only; inferred wide intermediates refuse too.
    NativeOnly,
}

/// Package MIR preparation policy selected for runner-artifact checks.
///
/// [`Target::package_mir_artifact_route`] returns this selector so product checking uses the same
/// preparation gates as the corresponding builder, rather than the generic artifact planner.
/// The selector does not prepare MIR, write artifacts, or certify runner admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PackageMirArtifactRoute {
    /// Prepare `scena` with immediate parsed CLI planning, using the supplied arguments.
    /// The product check route supplies empty arguments, which can reject required operands.
    Scena,
}

/// Source-emission intent for entry points and exported declarations.
///
/// Module dispatch passes this to Swift and uses it to choose TypeScript's module path; other
/// target paths may ignore it. It does not add an entry block to HIR, validate exports, or select
/// whether the product writes a binary. Callers choose the mode explicitly; this type has no
/// `Default` implementation, though module dispatch defaults to application emission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OutputMode {
    /// Request application emission with the target's ordinary entry-point policy.
    /// Swift may emit `@main` when an entry exists; TypeScript uses its application path.
    Application,
    /// Request library emission: Swift exports public declarations and suppresses `@main`,
    /// while TypeScript uses its module entry path with named exports and a namespace aggregate.
    Library,
}

impl fmt::Display for Target {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl Target {
    /// Return the canonical lowercase label shared by display and compiler services.
    ///
    /// Every variant has a nonempty static spelling, including unavailable and hidden targets.
    /// This is a target label, not necessarily a filename extension or a CLI-selectable route.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Target::MirStepper => "stepper",
            Target::HirRust => "rust",
            Target::HirTypeScript => "ts",
            Target::HirGo => "go",
            Target::HirSwift => "swift",
            Target::HirPython => "python",
            Target::HirC => "c",
            Target::HirFaber => "faber",
            Target::HirFhir => "fhir",
            Target::MirWasm => "wasm-text",
            Target::MirClif => "clif",
            Target::MirAmd => "amd",
            Target::MirMetal => "metal",
            Target::MirScena => "scena",
        }
    }

    /// Parse an exact canonical label into a [`Target`], without checking availability.
    ///
    /// Every [`Target::as_str`] / [`std::fmt::Display`] spelling round-trips. `None` means no exact
    /// match: empty input, case differences, surrounding whitespace, and aliases are rejected.
    /// Caller-surface aliases such as `typescript` for `ts` or `wasm` for `wasm-text` belong to the
    /// caller; this parser also accepts hidden identities that a CLI may not expose.
    #[must_use]
    pub fn from_spelling(spelling: &str) -> Option<Self> {
        radix_target_fab::target::target_from_spelling(spelling.to_owned())
            .map(|target| Self::from_faber(&target))
    }

    /// Resolve a native import's target word, such as `python` in `import python "math" m`.
    ///
    /// Only targets in [`Target::is_source_language`] participate. For those, both the canonical
    /// label and availability aliases match exactly, without case folding, trimming, locale
    /// translation, or a feature check. `None` means the word does not name an eligible source
    /// target, including known non-source targets such as `faber`, `fhir`, or `stepper`.
    #[must_use]
    pub fn from_import_word(word: &str) -> Option<Self> {
        radix_target_fab::target::target_from_import_word(word.to_owned())
            .map(|target| Self::from_faber(&target))
    }

    /// Whether this target has a package-level cross-module numeric-generic
    /// specialization route (the package Rust route or package MIR planner).
    #[must_use]
    pub const fn supports_cross_module_numeric_specialize(self) -> bool {
        matches!(
            self,
            Self::HirRust | Self::MirClif | Self::MirStepper | Self::MirScena
        )
    }

    /// Whether optional range extrema can land their exact payload at an integer store.
    #[must_use]
    pub const fn supports_optional_range_extremum_store(self) -> bool {
        matches!(self, Self::MirClif | Self::HirRust | Self::HirPython)
    }

    /// Whether this target executes a reduction binder-conversion prelude, or owns
    /// its refusal in its own emitter.
    ///
    /// A source target outside this set must not emit a reduction that carries a
    /// conversion prelude: it has no prelude emitter and would silently drop the
    /// conversion. Non-source targets serialize or lower the representation.
    #[must_use]
    pub fn handles_reduction_binder_conversion(self) -> bool {
        radix_target_fab::target::target_handles_reduction_binder_conversion(self.to_faber())
    }

    /// Whether this is the Swift source emitter.
    #[must_use]
    pub const fn is_swift(self) -> bool {
        matches!(self, Self::HirSwift)
    }

    /// Whether this is the Python source emitter.
    #[must_use]
    pub const fn is_python(self) -> bool {
        self.supports_python_range_lockstep()
    }

    /// Whether this target lowers scalar written-range lockstep reductions.
    #[must_use]
    pub const fn supports_swift_range_reduction_lockstep(self) -> bool {
        self.is_swift()
    }

    /// Whether carried aligned range emitters check dynamic lengths before walking.
    #[must_use]
    pub const fn guards_carried_range_lockstep(self) -> bool {
        matches!(
            self,
            Self::HirRust | Self::HirTypeScript | Self::HirGo | Self::HirSwift
        )
    }

    /// Whether mixed list and written-range loops have an entry-time length guard.
    #[must_use]
    pub const fn guards_mixed_range_lockstep(self) -> bool {
        matches!(
            self,
            Self::HirRust
                | Self::HirPython
                | Self::HirTypeScript
                | Self::HirSwift
                | Self::HirC
                | Self::MirClif
                | Self::MirStepper
        )
    }

    /// Whether ordinary range lockstep heads check lengths before walking.
    #[must_use]
    pub const fn guards_range_lockstep(self) -> bool {
        self.is_mir_backed()
            || self.guards_dynamic_range_reductions()
            || matches!(self, Self::HirRust | Self::HirSwift)
    }

    /// Whether range reductions compare dynamic extents before walking.
    #[must_use]
    pub const fn guards_dynamic_range_reductions(self) -> bool {
        (self.guards_mixed_tensor_range_reductions()
            && !matches!(self, Self::MirClif | Self::MirStepper))
            || matches!(
                self,
                Self::HirRust
                    | Self::HirGo
                    | Self::HirPython
                    | Self::HirTypeScript
                    | Self::HirSwift
            )
    }

    /// Whether mixed tensor and written-range reductions compare extents at entry.
    #[must_use]
    pub const fn guards_mixed_tensor_range_reductions(self) -> bool {
        matches!(self, Self::HirC | Self::MirClif | Self::MirStepper)
    }

    /// Whether this target belongs to the source-language set allowed in native imports.
    ///
    /// This is an import-policy classification, not a general test for textual source output.
    /// It excludes Faber re-emission, HIR/MIR artifacts, the interpreter, and MIR text/device
    /// targets, even where their output is a programming language. Features do not affect it.
    #[must_use]
    pub fn is_source_language(self) -> bool {
        radix_target_fab::target::target_is_source_language(self.to_faber())
    }

    /// Iterate all words accepted by [`Target::from_import_word`], including unavailable targets.
    ///
    /// Targets follow [`Target::ALL`] order after filtering to source languages. Each contributes
    /// its canonical spelling, then its availability aliases in table order. Duplicates are
    /// retained when a canonical word is also an alias; this is not a unique-word set. The order
    /// also breaks equal-distance ties in [`Target::nearest_import_word`].
    pub fn import_words() -> impl Iterator<Item = &'static str> {
        Self::ALL
            .iter()
            .filter(|target| target.is_source_language())
            .flat_map(|target| {
                std::iter::once(target.as_str())
                    .chain(target.availability_spellings().iter().copied())
            })
    }

    /// Suggest the nearest accepted import word within two Levenshtein edits.
    ///
    /// Distance counts Unicode scalar insertions, deletions, and substitutions, case-sensitively;
    /// a transposition is not a single edit. Exact matches can return themselves. Equal-distance
    /// ties keep the first candidate in [`Target::import_words`] order, including aliases rather
    /// than forcing a canonical label. `None` means every candidate is farther than two edits.
    /// Delegates to the Faber core, which builds owned import-word strings and uses temporary
    /// scratch vectors for candidates within two scalar lengths. It performs no locale or feature
    /// lookup. The selected word is mapped back to a static import word.
    #[must_use]
    pub fn nearest_import_word(word: &str) -> Option<&'static str> {
        let best = radix_target_fab::target::target_nearest_import_word(word.to_owned())?;
        Self::import_words().find(|candidate| *candidate == best)
    }

    /// Return the nonempty alias table used to match target-qualified availability annotations.
    ///
    /// Semantic checks compare annotation words exactly against this slice, without locale,
    /// case, or feature conversion. Source targets also expose these aliases to native imports.
    /// This table is not the canonical parser or a universal CLI alias list; order need not put
    /// the canonical word first.
    #[must_use]
    pub fn availability_spellings(self) -> &'static [&'static str] {
        match self {
            Target::MirStepper => &["stepper", "mir-stepper"],
            Target::HirRust => &["rs", "rust"],
            Target::HirFaber => &["faber", "fab"],
            Target::HirTypeScript => &["ts", "typescript"],
            Target::HirGo => &["go"],
            Target::HirSwift => &["swift"],
            Target::HirPython => &["python"],
            Target::HirC => &["c"],
            Target::HirFhir => &["fhir"],
            Target::MirWasm => &["wasm", "wasm-text", "wat"],
            Target::MirClif => &["clif", "cranelift"],
            Target::MirMetal => &["metal"],
            Target::MirAmd => &["amd"],
            Target::MirScena => &["scena"],
        }
    }

    /// Every variant once, in declaration order, without feature or discovery filtering.
    ///
    /// Enumeration consumers start here and apply their own surface policy rather than inventing
    /// another target universe. The companion test `all_is_exactly_the_variant_set` uses an
    /// exhaustive variant match and compares ordered spellings, checking coverage, duplicates,
    /// ordering, and agreement with display. This slice itself does not make hidden or unavailable
    /// targets selectable by a product command.
    pub const ALL: &'static [Self] = &[
        Target::MirStepper,
        Target::HirRust,
        Target::HirTypeScript,
        Target::HirGo,
        Target::HirSwift,
        Target::HirPython,
        Target::HirC,
        Target::HirFaber,
        Target::HirFhir,
        Target::MirWasm,
        Target::MirClif,
        Target::MirAmd,
        Target::MirMetal,
        Target::MirScena,
    ];

    /// Device policy targets in kernel-requirement report order: AMD, Metal.
    ///
    /// Semantic reports use this order to align per-target rows. Reordering requires coordinated
    /// report-consumer changes; entries remain present even without their backend features.
    /// Membership does not establish a working emitter or a device available for execution.
    pub const DEVICE_TARGETS: [Self; 2] = [Self::MirAmd, Self::MirMetal];

    /// Whether this target is a MIR identity, independent of availability or emit support.
    #[must_use]
    pub const fn is_mir_backed(self) -> bool {
        matches!(
            self,
            Self::MirStepper
                | Self::MirWasm
                | Self::MirClif
                | Self::MirAmd
                | Self::MirMetal
                | Self::MirScena
        )
    }

    /// Whether this identity belongs to [`Target::DEVICE_TARGETS`], independent of build features.
    ///
    /// This classifies kernel-report targets; it does not probe hardware or permit a launch.
    #[must_use]
    pub fn is_device_target(self) -> bool {
        radix_target_fab::target::target_is_device_target(self.to_faber())
    }

    /// Whether kernel admission allows wrapping integer policies for this target.
    ///
    /// True only for Metal. The semantic kernel-requirement pass combines this policy
    /// flag with separate width checks; it is not permission for every width or proof that an
    /// individual kernel can be emitted. The answer does not depend on compiled-in availability.
    #[must_use]
    pub fn supports_wrapping_kernel_integers(self) -> bool {
        radix_target_fab::target::target_supports_wrapping_kernel_integers(self.to_faber())
    }

    /// Whether kernel lowering checks an unproved implicit integer store on device.
    ///
    /// Metal emits a run-time range guard and records a device fault on failure. The other
    /// device targets do not lower that guard and must refuse such a kernel. This capability
    /// does not establish that a particular store is in range or that the target is available.
    #[must_use]
    pub fn lowers_checked_implicit_store(self) -> bool {
        radix_target_fab::target::target_lowers_checked_implicit_store(self.to_faber())
    }

    /// Whether kernel admission permits wide integer lanes and the 128-bit `d64` carrier.
    ///
    /// True only for Metal. The semantic kernel-requirement pass uses this flag for exact 64-bit
    /// integers, `d64`, and native wide intermediates. Other width, policy, and range obligations
    /// still apply; this does not admit floating-point `f64` or check backend availability.
    #[must_use]
    pub fn supports_wide_kernel_values(self) -> bool {
        radix_target_fab::target::target_supports_wide_kernel_values(self.to_faber())
    }

    /// Whether package checking must use the merged-consumer compilation route.
    ///
    /// True only for Metal: the generic artifact planner has no `metal` plan, and its
    /// package route merges imported concrete device registrations before emission. Product
    /// checks use this selector to follow the builder's route. False does not imply that a
    /// target has a supported generic package plan; runner artifacts have another selector.
    #[must_use]
    pub fn compiles_package_through_merged_consumer(self) -> bool {
        radix_target_fab::target::target_compiles_package_through_merged_consumer(self.to_faber())
    }

    /// Select package MIR preparation for runner-artifact checks, if applicable.
    ///
    /// Returns the immediate-CLI route for `scena`. `None` means no runner-artifact override, not
    /// proof of generic package support: Metal and unsupported package targets also return `None`.
    /// This lookup neither prepares a package nor checks product features such as `runner`.
    #[must_use]
    pub fn package_mir_artifact_route(self) -> Option<PackageMirArtifactRoute> {
        radix_target_fab::target::target_package_mir_artifact_route(self.to_faber()).map(|route| {
            match route {
                radix_target_fab::target::PackageMirArtifactRoute::Scena => {
                    PackageMirArtifactRoute::Scena
                }
            }
        })
    }

    /// Whether semantic checking admits the conversation `resource_id` operation.
    ///
    /// Admitted on the Faber/Rust/interpreter group and on the FHIR preservation path. Other
    /// targets receive `sermo_resource_target_unsupported` from typechecking. A positive answer
    /// does not authenticate a resource kind, retained lease, or live host handle.
    #[must_use]
    pub fn supports_resource_identity(self) -> bool {
        radix_target_fab::target::target_supports_resource_identity(self.to_faber())
    }

    /// Whether range locksteps use the Python preflight and fold emitter.
    #[must_use]
    pub const fn supports_python_range_lockstep(self) -> bool {
        matches!(self, Self::HirPython)
    }

    /// Whether inferred wide integers retain their full type in target analysis.
    #[must_use]
    pub const fn preserves_inferred_wide_int(self) -> bool {
        matches!(self, Self::HirPython)
    }

    /// Whether written-range product terms retain their reconstructed exact range for emission.
    #[must_use]
    pub const fn preserves_product_term_range(self) -> bool {
        matches!(self, Self::HirTypeScript)
    }

    /// Whether this is the Go source emitter.
    #[must_use]
    pub const fn is_go(self) -> bool {
        matches!(self, Self::HirGo)
    }

    /// Whether a written range product retains inferred wide integer widths
    /// even on an otherwise machine-width checked target.
    #[must_use]
    pub const fn preserves_range_product_width(self) -> bool {
        self.is_go()
    }

    /// Static integer width admission policy for non-native (`< 64`) and wide (`> 64`) widths.
    ///
    /// Exhaustively enumerates every [`Target`] variant so adding a new backend forces an
    /// explicit integer-width admission decision.
    #[must_use]
    pub const fn int_width_admission(self) -> IntWidthAdmission {
        match self {
            Self::HirFaber | Self::HirFhir | Self::MirStepper => IntWidthAdmission::All,
            Self::HirRust => IntWidthAdmission::UpTo128AndInferredWide,
            Self::MirClif => IntWidthAdmission::NativeAndWide,
            Self::MirMetal => IntWidthAdmission::PackedAndNative,
            // Text emitters that lower host integer arithmetic in checked native
            // carriers admit inferred wide intermediates; authored wide slots refuse.
            Self::HirTypeScript | Self::HirGo | Self::HirSwift | Self::HirPython | Self::HirC => {
                IntWidthAdmission::NativeAndInferredWide
            }
            Self::MirWasm | Self::MirAmd | Self::MirScena => IntWidthAdmission::NativeOnly,
        }
    }

    /// Whether shared emission gates admit ranged integer store policies for this target.
    ///
    /// True for Faber re-emission, Rust, TypeScript, Go, C, the interpreter, and Cranelift JIT:
    /// the first preserves the refinement, while execution paths apply it at stores. Other
    /// targets are refused by the shared type gate so a range cannot silently become a bare
    /// integer width. This flag does not inspect a type table or validate bounds, stores, or
    /// compiled-in availability.
    #[must_use]
    pub fn lowers_ranged_int(self) -> bool {
        radix_target_fab::target::target_lowers_ranged_int(self.to_faber())
    }

    /// Whether shared emission gates admit ranged float policy cells for this target.
    ///
    /// True for Faber re-emission, Rust, TypeScript, Go, and Cranelift JIT: Faber preserves the
    /// refinement in source, while execution targets enforce range/NaN traps and saturating clamps
    /// at stores and conversions. `MirStepper` stays out of this set so the interpreter refuses
    /// ranged floats by name; other targets remain refused until their lowering lands.
    #[must_use]
    pub fn lowers_ranged_float(self) -> bool {
        radix_target_fab::target::target_lowers_ranged_float(self.to_faber())
    }

    /// Whether the target applies a run-time store check to a witness-ended ranged integer.
    ///
    /// True for the Cranelift JIT, Rust, Go, Faber re-emission and the interpreter, which all
    /// carry or apply the witness ends. The C target applies only static ranges, so the shared
    /// gate refuses a witness-ended range there by name. This flag does not inspect a type table
    /// or validate a store.
    #[must_use]
    pub fn lowers_witness_ranged_int(self) -> bool {
        radix_target_fab::target::target_lowers_witness_ranged_int(self.to_faber())
    }

    /// Whether shared emission gates admit list length refinements for this target.
    ///
    /// Faber re-emission, Rust, Go, the interpreter, and Cranelift JIT admit them. Length
    /// refinements belong at construction and mutation boundaries; unsupported targets are gated
    /// to prevent erasing the range into a plain list. This lookup does not check a concrete
    /// length or guarantee that a given list operation can be emitted.
    #[must_use]
    pub fn lowers_ranged_list(self) -> bool {
        radix_target_fab::target::target_lowers_ranged_list(self.to_faber())
    }

    /// External emitter plugin binary name for targets served out of tree.
    ///
    /// Returns `Some("faber-emit-rust")` for the Rust target,
    /// `Some("faber-emit-ts")` for the TypeScript target,
    /// `Some("faber-emit-c")` for the C target, and
    /// `Some("faber-emit-wasm")` for the Wasm target, matching product
    /// plugin discovery. Other targets are either compiled in behind a Cargo
    /// feature or ungated/retired and return `None`.
    #[must_use]
    pub const fn external_emitter_plugin(self) -> Option<&'static str> {
        match self {
            Self::HirRust => Some("faber-emit-rust"),
            Self::HirTypeScript => Some("faber-emit-ts"),
            Self::HirGo => Some("faber-emit-go"),
            Self::HirSwift => Some("faber-emit-swift"),
            Self::HirPython => Some("faber-emit-python"),
            Self::HirC => Some("faber-emit-c"),
            Self::MirWasm => Some("faber-emit-wasm"),
            _ => None,
        }
    }

    /// Return this crate's Cargo marker feature for a gated target.
    ///
    /// `Some(name)` names the required marker whether or not it is enabled. `None` means ungated
    /// here: the interpreter, the AMD row (its emitter leaf is deleted, so no feature names it),
    /// and the runner-artifact identities. It does not mean no product feature is required;
    /// package artifacts can still require `runner` in the product. This method does not test
    /// features or load a backend.
    #[must_use]
    pub fn required_feature(self) -> Option<&'static str> {
        match self {
            Target::HirFaber => Some("hir-faber"),
            Target::HirFhir => Some("hir-fhir"),
            Target::MirMetal => Some("mir-metal"),
            Target::MirClif => Some("mir-clif"),
            // Ungated variants, named (no `_`) so a future variant without
            // arms here is a compile error, never a silent `None`. External
            // plugin targets (`HirRust`, `HirTypeScript`, `HirGo`, `HirSwift`, `HirPython`, `HirC`, `MirWasm`)
            // and deleted-leaf `MirAmd` have no Cargo feature marker and keep `is_available` false.
            Target::HirRust
            | Target::HirTypeScript
            | Target::HirGo
            | Target::HirSwift
            | Target::HirPython
            | Target::HirC
            | Target::MirWasm
            | Target::MirStepper
            | Target::MirAmd
            | Target::MirScena => None,
        }
    }

    /// Whether this crate's compiled Cargo feature markers enable the target.
    ///
    /// Ungated identities return true unless nothing backs them: the AMD emitter
    /// row is ungated yet never available, because its emitter leaf is deleted
    /// and an AMD launch goes only through KIR. Otherwise gated identities use
    /// `cfg!` for the feature named by [`Target::required_feature`]; consumers
    /// must forward their backend features consistently. Cargo's unified feature
    /// set applies, so the answer is not isolated per consumer. True proves
    /// neither product command support nor external tool/runtime availability,
    /// and AMD remains unwired in module dispatch.
    #[must_use]
    pub fn is_available(self) -> bool {
        match self {
            Target::HirRust => {
                // Rust emission is served by the external `faber-emit-rust`
                // emitter plugin, so no compiled-in Cargo feature backs this row.
                false
            }
            Target::HirTypeScript => {
                // TypeScript emission is served by the external `faber-emit-ts`
                // emitter plugin, so no compiled-in Cargo feature backs this row.
                false
            }
            Target::HirGo => {
                // Go emission is served by the external `faber-emit-go`
                // emitter plugin, so no compiled-in Cargo feature backs this row.
                false
            }
            Target::HirSwift => {
                // Swift emission is served by the external `faber-emit-swift`
                // emitter plugin, so no compiled-in Cargo feature backs this row.
                false
            }
            Target::HirPython => {
                // Python emission is served by the external `faber-emit-python`
                // emitter plugin, so no compiled-in Cargo feature backs this row.
                false
            }
            Target::HirC => {
                // C emission is served by the external `faber-emit-c`
                // emitter plugin, so no compiled-in Cargo feature backs this row.
                false
            }
            Target::HirFaber => cfg!(feature = "hir-faber"),
            Target::HirFhir => cfg!(feature = "hir-fhir"),
            Target::MirMetal => cfg!(feature = "mir-metal"),
            Target::MirAmd => {
                // The MIR-to-AMDGPU emitter leaf is deleted (an AMD launch goes
                // only through KIR), so no feature marker backs this row.
                false
            }
            Target::MirWasm => false,
            Target::MirClif => cfg!(feature = "mir-clif"),
            // Ungated variants, named (no `_`) so a future variant without
            // arms here is a compile error, never a silent `true`.
            Target::MirStepper | Target::MirScena => true,
        }
    }

    /// Whether the module driver admits this target for a CLI entry program.
    ///
    /// When an analyzed module carries a CLI program, false causes `CODEGEN002` with issue
    /// `cli_codegen_rust_only` before emission. True is only a route-level capability: feature
    /// availability and target-specific CLI shape checks can still refuse it. The exhaustive
    /// match forces every new variant to declare a policy instead of inheriting permission.
    #[must_use]
    pub fn lowers_cli_entry(self) -> bool {
        radix_target_fab::target::target_lowers_cli_entry(self.to_faber())
    }

    /// Whether lane-local `return thread` is admitted for this target identity.
    #[must_use]
    pub const fn supports_return_thread(self) -> bool {
        self.is_mir_backed() || matches!(self, Self::HirFaber)
    }

    /// Whether this target has a lowering or emission route for interval-indexed list windows.
    ///
    /// This is a static admission policy, not a feature-availability or per-program validation
    /// check. A positive result does not prove that a particular window or surrounding program
    /// can be emitted.
    #[must_use]
    pub fn supports_list_windows(self) -> bool {
        radix_target_fab::target::target_supports_list_windows(self.to_faber())
    }

    /// Whether this target natively lowers or serializes unbounded range loops
    /// (`for ∞` / `for range start ‥ ±∞`).
    ///
    /// Every MIR and host target walks the loop itself; of the HIR source emitters only the Rust,
    /// C, Go, Python and TypeScript backends have an unbounded walk (Go admits only
    /// the binderless, implied-zero form). This is a static admission
    /// policy: a positive result does not prove a particular loop or surrounding program can be
    /// emitted.
    #[must_use]
    pub fn supports_unbounded_range_loop(self) -> bool {
        radix_target_fab::target::target_supports_unbounded_range_loop(self.to_faber())
    }

    /// Return whole native effect families declared for target admission.
    ///
    /// Empty means no families in the [`Leaf`] vocabulary are declared. [`Leaf::ALL`] means the
    /// complete vocabulary, not all runtime routes. Faber/FHIR preserve calls; declaring support
    /// need not mean this target executes effects.
    /// These declarations are static and are not filtered by [`Target::is_available`].
    ///
    /// The shared leaf gate rejects a collected route with `leaf_unsupported_on_target` when
    /// [`Leaf::from_route`] recognizes a family absent here. Callers must supply all relevant
    /// routes, including imports. Unknown prefixes and builtins are skipped, so passing that gate
    /// is not route validation, a runtime-registry completeness proof, or a host permission check.
    #[must_use]
    pub fn supported_leaves(self) -> &'static [Leaf] {
        match self {
            Target::HirRust | Target::MirStepper | Target::HirFaber | Target::HirFhir => Leaf::ALL,
            Target::HirGo => &[
                Leaf::Fs,
                Leaf::Stdio,
                Leaf::Process,
                Leaf::Clock,
                Leaf::Entropy,
            ],
            Target::HirTypeScript => &[
                Leaf::Fs,
                Leaf::Stdio,
                Leaf::Clock,
                Leaf::Entropy,
                Leaf::Process,
                Leaf::Tcp,
                Leaf::Http,
                Leaf::Websocket,
            ],
            Target::MirWasm => &[Leaf::Stdio],
            Target::MirClif => &[
                Leaf::Fs,
                Leaf::Stdio,
                Leaf::Process,
                Leaf::Clock,
                Leaf::Entropy,
                Leaf::Tcp,
                Leaf::Http,
                Leaf::Websocket,
                Leaf::Machine,
            ],
            // The Swift runtime ships `FaberClock` behind the two Norma timer
            // wrappers; any other clock use still refuses as an unsupported
            // import or route.
            Target::HirSwift => &[Leaf::Clock],
            Target::HirPython
            | Target::HirC
            | Target::MirAmd
            | Target::MirMetal
            | Target::MirScena => &[],
        }
    }

    /// Whether `leaf` belongs to [`Target::supported_leaves`].
    ///
    /// False causes refusal when the shared gate sees a route classified as this family. True
    /// is only a static declaration; it does not test features, validate a route, or open a host
    /// resource. There is no partial-family representation in this API.
    #[must_use]
    pub fn supports_leaf(self, leaf: Leaf) -> bool {
        radix_target_fab::target::target_supports_leaf(self.to_faber(), leaf.to_faber())
    }

    const fn to_faber(self) -> radix_target_fab::target::Target {
        match self {
            Self::MirStepper => radix_target_fab::target::Target::MirStepper,
            Self::HirRust => radix_target_fab::target::Target::HirRust,
            Self::HirTypeScript => radix_target_fab::target::Target::HirTypeScript,
            Self::HirGo => radix_target_fab::target::Target::HirGo,
            Self::HirSwift => radix_target_fab::target::Target::HirSwift,
            Self::HirPython => radix_target_fab::target::Target::HirPython,
            Self::HirC => radix_target_fab::target::Target::HirC,
            Self::HirFaber => radix_target_fab::target::Target::HirFaber,
            Self::HirFhir => radix_target_fab::target::Target::HirFhir,
            Self::MirWasm => radix_target_fab::target::Target::MirWasm,
            Self::MirClif => radix_target_fab::target::Target::MirClif,
            Self::MirAmd => radix_target_fab::target::Target::MirAmd,
            Self::MirMetal => radix_target_fab::target::Target::MirMetal,
            Self::MirScena => radix_target_fab::target::Target::MirScena,
        }
    }

    const fn from_faber(target: &radix_target_fab::target::Target) -> Self {
        match target {
            radix_target_fab::target::Target::MirStepper => Self::MirStepper,
            radix_target_fab::target::Target::HirRust => Self::HirRust,
            radix_target_fab::target::Target::HirTypeScript => Self::HirTypeScript,
            radix_target_fab::target::Target::HirGo => Self::HirGo,
            radix_target_fab::target::Target::HirSwift => Self::HirSwift,
            radix_target_fab::target::Target::HirPython => Self::HirPython,
            radix_target_fab::target::Target::HirC => Self::HirC,
            radix_target_fab::target::Target::HirFaber => Self::HirFaber,
            radix_target_fab::target::Target::HirFhir => Self::HirFhir,
            radix_target_fab::target::Target::MirWasm => Self::MirWasm,
            radix_target_fab::target::Target::MirClif => Self::MirClif,
            radix_target_fab::target::Target::MirAmd => Self::MirAmd,
            radix_target_fab::target::Target::MirMetal => Self::MirMetal,
            radix_target_fab::target::Target::MirScena => Self::MirScena,
        }
    }
}

#[cfg(test)]
#[path = "lib_test.rs"]
mod tests;
