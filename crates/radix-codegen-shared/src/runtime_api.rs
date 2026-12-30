//! Runtime-helper identities, target-source spellings, name reservations and import bookkeeping.
//!
//! A `RuntimeItem` is metadata, not executable runtime code: namespace/name identify a helper,
//! kind controls the store-witness spelling API, and `targets` records catalog coverage. Emitters
//! supply a row and target and receive owned source text; naming uses reserved strings and import
//! assembly uses a per-emission `RuntimeRefs`. No HIR or type arena is read, except that store
//! spelling requires a borrowed `HirStoreSite` as a witness from the caller.
//!
//! | Target | Function | Type |
//! | --- | --- | --- |
//! | Rust | `faber::<ns>::<name>` | `faber::<Name>` |
//! | TypeScript | `<ns>.<lowerCamel(name)>` | `<ns>.<UpperCamel(name)>` |
//! | Go | `rt.<UpperCamel(ns)><UpperCamel(name)>` | same |
//! | Swift | `<UpperCamel(ns)>.<lowerCamel(name)>` | `<UpperCamel(ns)>.<UpperCamel(name)>` |
//! | Python | `<ns>.<name>` | `<ns>.<UpperCamel(name)>` |
//!
//! Rust display types retain their module path and `gen` is spelled `r#gen`. The spelling APIs
//! check row kind and whether a target has a rule, but do not check `targets`, table membership,
//! signatures, identifiers or runtime features. Callers must establish those facts. Catalog roles
//! below are not ABI contracts; agreement with target runtime implementations is not verified here.
//! Runtime bodies, argument/result conventions and trap behavior belong to the runtime consumer.
//!
//! Unsupported spelling requests return `SpellError` before recording a reference. Other work is
//! local allocation and, for the recorder, interior mutation; nothing writes files, imports a
//! package, executes helpers or starts a process. `names` owns generated user-binding names;
//! leaf emitters own calls and import placement. `runtime_api_test.rs` pins spelling, ordering,
//! kind restrictions and catalog expectations, not execution of the named helpers.

use std::cell::RefCell;
use std::cmp::Ordering;
use std::collections::BTreeSet;

use radix_hir::HirStoreSite;
use radix_target::Target;

/// Module path returned by [`go_imports`]; the caller supplies the Go import syntax.
pub const GO_RUNTIME_IMPORT: &str = "faber/rt";

/// Module specifier used by [`ts_imports`] for named namespace imports.
pub const TS_RUNTIME_IMPORT: &str = "@faber/runtime";

/// `display.verum`: Boolean rendering with the canonical `verum`/`falsum` vocabulary.
pub const DISPLAY_VERUM: RuntimeItem = RuntimeItem {
    ns: Namespace::Display,
    name: "verum",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirGo],
};

/// `display.list`: List display through an element renderer or target-specific element hint.
pub const DISPLAY_LIST: RuntimeItem = RuntimeItem {
    ns: Namespace::Display,
    name: "list",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirGo, Target::HirTypeScript],
};

/// `display.valor`: Display of a boxed dynamic value with Faber rendering conventions.
pub const DISPLAY_VALOR: RuntimeItem = RuntimeItem {
    ns: Namespace::Display,
    name: "valor",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirGo, Target::HirRust, Target::HirTypeScript],
};

const DISPLAY_RUST: &[Target] = &[Target::HirRust];

/// Build a Rust-only display function row; types and shared rows are explicit exceptions.
const fn display_rust_row(name: &'static str) -> RuntimeItem {
    RuntimeItem {
        ns: Namespace::Display,
        name,
        kind: RuntimeKind::Fn,
        targets: DISPLAY_RUST,
    }
}

/// `display.bivalens`: Boolean display in the Rust helper family.
pub const DISPLAY_BIVALENS: RuntimeItem = display_rust_row("bivalens");
/// `display.fractus`: Floating-point display shared by the Rust and TypeScript entries.
pub const DISPLAY_FRACTUS: RuntimeItem = RuntimeItem {
    ns: Namespace::Display,
    name: "fractus",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirRust, Target::HirTypeScript],
};
/// `display.option`: Optional-value display in the Rust helper family.
pub const DISPLAY_OPTION: RuntimeItem = display_rust_row("option");
/// `display.option_bivalens`: Optional-boolean display in the Rust helper family.
pub const DISPLAY_OPTION_BIVALENS: RuntimeItem = display_rust_row("option_bivalens");
/// `display.option_fractus`: Optional-float display in the Rust helper family.
pub const DISPLAY_OPTION_FRACTUS: RuntimeItem = display_rust_row("option_fractus");
/// `display.option_vacuum`: Optional-unit display in the Rust helper family.
pub const DISPLAY_OPTION_VACUUM: RuntimeItem = display_rust_row("option_vacuum");
/// `display.text_payload`: Text-payload rendering in the Rust display family.
pub const DISPLAY_TEXT_PAYLOAD: RuntimeItem = display_rust_row("text_payload");
/// `display.bivalens_with`: Boolean display using a supplied locale token set.
pub const DISPLAY_BIVALENS_WITH: RuntimeItem = display_rust_row("bivalens_with");
/// `display.option_with`: Optional-value display using a supplied locale token set.
pub const DISPLAY_OPTION_WITH: RuntimeItem = display_rust_row("option_with");
/// `display.option_bivalens_with`: Optional-boolean display using a supplied locale token set.
pub const DISPLAY_OPTION_BIVALENS_WITH: RuntimeItem = display_rust_row("option_bivalens_with");
/// `display.option_fractus_with`: Optional-float display using a supplied locale token set.
pub const DISPLAY_OPTION_FRACTUS_WITH: RuntimeItem = display_rust_row("option_fractus_with");
/// `display.option_vacuum_with`: Optional-unit display using a supplied locale token set.
pub const DISPLAY_OPTION_VACUUM_WITH: RuntimeItem = display_rust_row("option_vacuum_with");
/// `display.valor_with`: Dynamic-value display using a supplied locale token set.
pub const DISPLAY_VALOR_WITH: RuntimeItem = display_rust_row("valor_with");
/// `display.DisplayTokens`: Locale display-token type; Rust spelling keeps this type inside
/// `faber::display`.
pub const DISPLAY_DISPLAY_TOKENS: RuntimeItem = RuntimeItem {
    ns: Namespace::Display,
    name: "DisplayTokens",
    kind: RuntimeKind::Type,
    targets: DISPLAY_RUST,
};

const DISPLAY_TS: &[Target] = &[Target::HirTypeScript];

/// Build a TypeScript-only display function row without duplicating its availability slice.
const fn display_ts_row(name: &'static str) -> RuntimeItem {
    RuntimeItem {
        ns: Namespace::Display,
        name,
        kind: RuntimeKind::Fn,
        targets: DISPLAY_TS,
    }
}

/// `display.value`: Hint-directed general display entry in the TypeScript family.
pub const DISPLAY_VALUE: RuntimeItem = display_ts_row("value");
/// `display.numerus`: Integer display entry in the TypeScript family.
pub const DISPLAY_NUMERUS: RuntimeItem = display_ts_row("numerus");
/// `display.tensor`: Dense tensor display entry in the TypeScript family.
pub const DISPLAY_TENSOR: RuntimeItem = display_ts_row("tensor");
/// `display.sparsa`: Sparse tensor display entry in the TypeScript family.
pub const DISPLAY_SPARSA: RuntimeItem = display_ts_row("sparsa");
/// `display.map`: Map display entry in the TypeScript family.
pub const DISPLAY_MAP: RuntimeItem = display_ts_row("map");
/// `display.tagged_valor`: Tagged dynamic-value display entry in the TypeScript family.
pub const DISPLAY_TAGGED_VALOR: RuntimeItem = display_ts_row("tagged_valor");

const EXACT_RUST: &[Target] = &[Target::HirRust];
const EXACT_RUST_GO_TS: &[Target] = &[Target::HirRust, Target::HirTypeScript, Target::HirGo];
const EXACT_GO_TS: &[Target] = &[Target::HirTypeScript, Target::HirGo];
const EXACT_GO: &[Target] = &[Target::HirGo];
const EXACT_TS: &[Target] = &[Target::HirTypeScript];

/// Default an exact row to Rust; shared entries use `exact_row_for`.
const fn exact_row(name: &'static str, kind: RuntimeKind) -> RuntimeItem {
    exact_row_for(name, kind, EXACT_RUST)
}

/// Keep the exact namespace fixed while allowing per-operation target coverage.
const fn exact_row_for(
    name: &'static str,
    kind: RuntimeKind,
    targets: &'static [Target],
) -> RuntimeItem {
    RuntimeItem {
        ns: Namespace::Exact,
        name,
        kind,
        targets,
    }
}

/// `exact.add`: Exact integer intermediate addition entry, not a destination-width store.
pub const EXACT_ADD: RuntimeItem = exact_row_for("add", RuntimeKind::Fn, EXACT_RUST_GO_TS);
/// Checked `i128` addition for proven wide intermediates.
pub const EXACT_ADD_WIDE: RuntimeItem = exact_row("add_wide", RuntimeKind::Fn);
/// `exact.approx_int`: Integer approximation entry for exact intermediates.
pub const EXACT_APPROX_INT: RuntimeItem = exact_row("approx_int", RuntimeKind::Fn);
/// `exact.approx_f32`: Single-precision approximation entry for exact intermediates.
pub const EXACT_APPROX_F32: RuntimeItem = exact_row("approx_f32", RuntimeKind::Fn);
/// `exact.approx_f64`: Double-precision approximation entry for exact intermediates.
pub const EXACT_APPROX_F64: RuntimeItem = exact_row("approx_f64", RuntimeKind::Fn);
/// `exact.cmp_int_float`: Comparison entry between integer and float representations.
pub const EXACT_CMP_INT_FLOAT: RuntimeItem = exact_row("cmp_int_float", RuntimeKind::Fn);
/// `exact.cmp_float_int`: Comparison entry that evaluates a float before an integer.
pub const EXACT_CMP_FLOAT_INT: RuntimeItem =
    exact_row_for("cmp_float_int", RuntimeKind::Fn, EXACT_TS);
/// `exact.cmp_scaled_float`: Comparison entry involving a scaled floating-point representation.
pub const EXACT_CMP_SCALED_FLOAT: RuntimeItem = exact_row("cmp_scaled_float", RuntimeKind::Fn);
/// `exact.div`: Exact integer intermediate division entry, not a destination-width store.
pub const EXACT_DIV: RuntimeItem = exact_row_for("div", RuntimeKind::Fn, EXACT_RUST_GO_TS);
/// Floor remainder for proven i128 intermediates without an overflowing product.
pub const EXACT_REM_WIDE: RuntimeItem = exact_row("rem_wide", RuntimeKind::Fn);
/// Left shift for proven i128 intermediates.
pub const EXACT_SHL_WIDE: RuntimeItem = exact_row("shl_wide", RuntimeKind::Fn);
/// `exact.floor_div_native`: native-width floor division over a proven `/`
/// carrier; `None` only for signed `MIN / -1`, whose exact quotient falls
/// back to [`EXACT_DIV`]. Rust-only: the other targets keep the exact carrier.
pub const EXACT_FLOOR_DIV_NATIVE: RuntimeItem = exact_row("floor_div_native", RuntimeKind::Fn);
/// `exact.floor_rem_native`: native-width floor remainder over a proven `%`
/// carrier; signed `MIN % -1` is `Some(0)`. Rust-only: the other targets keep
/// the exact carrier.
pub const EXACT_FLOOR_REM_NATIVE: RuntimeItem = exact_row("floor_rem_native", RuntimeKind::Fn);
/// `exact.div_word`: exact integer division with the modular-word zero-divisor wording.
pub const EXACT_DIV_WORD: RuntimeItem = exact_row("div_word", RuntimeKind::Fn);
/// `exact.div_m`: wrapping-word (`modulus<W>`) division; the zero divisor
/// takes the word's own wording (`modular division failed`), not the numerus
/// one. Go-only; the value math is the exact-carrier division.
pub const EXACT_DIV_M: RuntimeItem = exact_row_for("div_m", RuntimeKind::Fn, EXACT_GO);
/// `exact.mod_m`: wrapping-word (`modulus<W>`) remainder, same wording rule
/// as [`EXACT_DIV_M`]. Go-only.
pub const EXACT_MOD_M: RuntimeItem = exact_row_for("mod_m", RuntimeKind::Fn, EXACT_GO);
/// `exact.fit`: Representation-fit entry, classified as an ordinary function rather than a store.
pub const EXACT_FIT: RuntimeItem = exact_row("fit", RuntimeKind::Fn);
/// `exact.int`: Integer-construction entry in the Rust exact family.
pub const EXACT_INT: RuntimeItem = exact_row("int", RuntimeKind::Fn);
/// `exact.mul`: Exact integer intermediate multiplication entry, not a destination-width store.
pub const EXACT_MUL: RuntimeItem = exact_row_for("mul", RuntimeKind::Fn, EXACT_RUST_GO_TS);
/// Go floor remainder of a proven signed i64 product.
pub const EXACT_MUL_REM: RuntimeItem = exact_row_for("mul_rem", RuntimeKind::Fn, EXACT_GO);
/// Fixed-limb product for exact signed remainder on Rust.
pub const EXACT_PRODUCT_WIDE: RuntimeItem = exact_row("product_wide", RuntimeKind::Fn);
/// Checked `i128` multiplication for proven wide intermediates.
pub const EXACT_MUL_WIDE: RuntimeItem = exact_row("mul_wide", RuntimeKind::Fn);
/// `exact.pow`: Exact integer intermediate exponentiation entry, not a destination-width store.
pub const EXACT_POW: RuntimeItem = exact_row_for("pow", RuntimeKind::Fn, EXACT_RUST_GO_TS);
/// Checked fixed-limb power for inferred wide integer expressions.
pub const EXACT_POW_WIDE: RuntimeItem = exact_row("pow_wide", RuntimeKind::Fn);
/// `exact.rem`: Exact integer intermediate remainder entry, not a destination-width store.
pub const EXACT_REM: RuntimeItem = exact_row("rem", RuntimeKind::Fn);
/// `exact.rem_word`: exact integer remainder with the modular-word zero-divisor wording.
pub const EXACT_REM_WORD: RuntimeItem = exact_row("rem_word", RuntimeKind::Fn);
/// `exact.shl`: Exact integer intermediate left shift entry, not a destination-width store.
pub const EXACT_SHL: RuntimeItem = exact_row_for("shl", RuntimeKind::Fn, EXACT_RUST_GO_TS);
/// `exact.shr`: Exact integer intermediate right shift entry, not a destination-width store.
pub const EXACT_SHR: RuntimeItem = exact_row_for("shr", RuntimeKind::Fn, EXACT_RUST_GO_TS);
/// `exact.store`: Checked bounded-slot store from an exact intermediate; requires a store witness.
pub const EXACT_STORE: RuntimeItem = exact_row_for("store", RuntimeKind::StoreFn, EXACT_RUST_GO_TS);
/// `exact.store_inferred`: Inferred-width store entry; spelling requires a `HirStoreSite` witness.
pub const EXACT_STORE_INFERRED: RuntimeItem = exact_row("store_inferred", RuntimeKind::StoreFn);
/// `exact.sub`: Exact integer intermediate subtraction entry, not a destination-width store.
pub const EXACT_SUB: RuntimeItem = exact_row_for("sub", RuntimeKind::Fn, EXACT_RUST_GO_TS);
/// Checked `i128` subtraction for proven wide intermediates.
pub const EXACT_SUB_WIDE: RuntimeItem = exact_row("sub_wide", RuntimeKind::Fn);

/// `exact.X`: Go exact-intermediate carrier type, spelled `rt.ExactX`.
pub const EXACT_X: RuntimeItem = exact_row_for("X", RuntimeKind::Type, EXACT_GO);
/// `exact.mk`: Carrier-construction entry in the Go exact family.
pub const EXACT_MK: RuntimeItem = exact_row_for("mk", RuntimeKind::Fn, EXACT_GO);
/// `exact.i`: Signed-integer construction entry in the Go exact family.
pub const EXACT_I: RuntimeItem = exact_row_for("i", RuntimeKind::Fn, EXACT_GO);
/// `exact.u`: Unsigned-integer construction entry in the Go exact family.
pub const EXACT_U: RuntimeItem = exact_row_for("u", RuntimeKind::Fn, EXACT_GO);
/// `exact.neg`: Exact integer intermediate negation entry, not a destination-width store.
pub const EXACT_NEG: RuntimeItem = exact_row_for("neg", RuntimeKind::Fn, EXACT_GO_TS);
/// `exact.add_s`: Additional Go addition entry; its call signature is not recorded here.
pub const EXACT_ADD_S: RuntimeItem = exact_row_for("add_s", RuntimeKind::Fn, EXACT_GO);
/// `exact.mod`: Exact integer intermediate modulo entry, not a destination-width store.
pub const EXACT_MOD: RuntimeItem = exact_row_for("mod", RuntimeKind::Fn, EXACT_GO_TS);
/// `exact.w`: Go word-representation entry; its call signature is not recorded here.
pub const EXACT_W: RuntimeItem = exact_row_for("w", RuntimeKind::Fn, EXACT_GO);
/// `exact.from_w`: Construction from the word representation in the Go exact family.
pub const EXACT_FROM_W: RuntimeItem = exact_row_for("from_w", RuntimeKind::Fn, EXACT_GO);
/// `exact.and`: Exact integer intermediate bitwise conjunction entry, not a destination-width
/// store.
pub const EXACT_AND: RuntimeItem = exact_row_for("and", RuntimeKind::Fn, EXACT_GO_TS);
/// `exact.or`: Exact integer intermediate bitwise disjunction entry, not a destination-width store.
pub const EXACT_OR: RuntimeItem = exact_row_for("or", RuntimeKind::Fn, EXACT_GO_TS);
/// `exact.xor`: Exact integer intermediate bitwise exclusive-or entry, not a destination-width
/// store.
pub const EXACT_XOR: RuntimeItem = exact_row_for("xor", RuntimeKind::Fn, EXACT_GO_TS);
/// `exact.not`: Exact integer intermediate bitwise complement entry, not a destination-width store.
pub const EXACT_NOT: RuntimeItem = exact_row_for("not", RuntimeKind::Fn, EXACT_GO_TS);
/// `exact.abs`: Exact integer intermediate absolute value entry, not a destination-width store.
pub const EXACT_ABS: RuntimeItem = exact_row_for("abs", RuntimeKind::Fn, EXACT_GO_TS);
/// `exact.cmp`: Exact integer intermediate comparison entry, not a destination-width store.
pub const EXACT_CMP: RuntimeItem = exact_row_for("cmp", RuntimeKind::Fn, EXACT_GO);
/// `exact.approx`: Approximation entry in the Go exact family.
pub const EXACT_APPROX: RuntimeItem = exact_row_for("approx", RuntimeKind::Fn, EXACT_GO);
/// `exact.cmp_f`: Three-way comparison of an exact integer intermediate against a float in the Go
/// family.
pub const EXACT_CMP_F: RuntimeItem = exact_row_for("cmp_f", RuntimeKind::Fn, EXACT_GO);
/// `exact.lt_f`: Less-than comparison of an exact integer intermediate against a float in the Go
/// family.
pub const EXACT_LT_F: RuntimeItem = exact_row_for("lt_f", RuntimeKind::Fn, EXACT_GO);
/// `exact.le_f`: Less-than-or-equal comparison of an exact integer intermediate against a float in
/// the Go family.
pub const EXACT_LE_F: RuntimeItem = exact_row_for("le_f", RuntimeKind::Fn, EXACT_GO);
/// `exact.gt_f`: Greater-than comparison of an exact integer intermediate against a float in the Go
/// family.
pub const EXACT_GT_F: RuntimeItem = exact_row_for("gt_f", RuntimeKind::Fn, EXACT_GO);
/// `exact.ge_f`: Greater-than-or-equal comparison of an exact integer intermediate against a float
/// in the Go family.
pub const EXACT_GE_F: RuntimeItem = exact_row_for("ge_f", RuntimeKind::Fn, EXACT_GO);
/// `exact.eq_f`: Equality comparison of an exact integer intermediate against a float in the Go
/// family.
pub const EXACT_EQ_F: RuntimeItem = exact_row_for("eq_f", RuntimeKind::Fn, EXACT_GO);
/// `exact.str`: Text rendering of an exact intermediate in the Go family.
pub const EXACT_STR: RuntimeItem = exact_row_for("str", RuntimeKind::Fn, EXACT_GO);
/// `exact.trap`: Failure entry in the Go exact family; spelling it does not execute a trap.
pub const EXACT_TRAP: RuntimeItem = exact_row_for("trap", RuntimeKind::Fn, EXACT_GO);
/// `exact.trap_add_i64`: Trap reporting the exact mathematical sum of two `i64` operands that
/// overflowed `i64` at a trapping store boundary. Go-only.
pub const EXACT_TRAP_ADD_I64: RuntimeItem =
    exact_row_for("trap_add_i64", RuntimeKind::StoreFn, EXACT_GO);
/// `exact.float`: Floating-point conversion entry in the Go exact family.
pub const EXACT_FLOAT: RuntimeItem = exact_row_for("float", RuntimeKind::Fn, EXACT_GO);
/// `exact.fits_i`: Signed-width fit query from an exact integer intermediate.
pub const EXACT_FITS_I: RuntimeItem = exact_row_for("fits_i", RuntimeKind::Fn, EXACT_GO);
/// `exact.fits_u`: Unsigned-width fit query from an exact integer intermediate.
pub const EXACT_FITS_U: RuntimeItem = exact_row_for("fits_u", RuntimeKind::Fn, EXACT_GO);
/// `exact.wrap`: Wrapping bounded-slot store from an exact intermediate; requires a store witness.
pub const EXACT_WRAP: RuntimeItem = exact_row_for("wrap", RuntimeKind::StoreFn, EXACT_GO_TS);
/// `exact.clamp_i`: Signed saturating store from an exact integer intermediate. Spelling requires a
/// store witness.
pub const EXACT_CLAMP_I: RuntimeItem = exact_row_for("clamp_i", RuntimeKind::StoreFn, EXACT_GO);
/// `exact.clamp_u`: Unsigned saturating store from an exact integer intermediate. Spelling requires
/// a store witness.
pub const EXACT_CLAMP_U: RuntimeItem = exact_row_for("clamp_u", RuntimeKind::StoreFn, EXACT_GO);
/// `exact.ranged`: store from an exact integer intermediate into a ranged cell whose inclusive
/// ends are exact values; the policy, the trap text and the position ride the call arguments.
/// Go-only; spelled through `rt_helper` because the range, not a store witness, bounds the slot.
pub const EXACT_RANGED: RuntimeItem = exact_row_for("ranged", RuntimeKind::Fn, EXACT_GO);
/// Ranged store from an unbounded integer.
pub const EXACT_RANGED_BIG: RuntimeItem = exact_row_for("ranged_big", RuntimeKind::Fn, EXACT_GO);

/// `exact.chk`: Representation-range check in the TypeScript exact family, not a store-site check.
pub const EXACT_CHK: RuntimeItem = exact_row_for("chk", RuntimeKind::Fn, EXACT_TS);
/// The float family's TypeScript coverage, shared by its rows so the family
/// names the private backend once.
const FLOAT_TS: &[Target] = &[Target::HirTypeScript];
/// `float.power`: IEEE-conforming fractus power (JS `Math.pow` keeps two
/// historical NaNs the runner does not).
pub const FLOAT_POWER: RuntimeItem = RuntimeItem {
    ns: Namespace::Float,
    name: "power",
    kind: RuntimeKind::Fn,
    targets: FLOAT_TS,
};
/// `float.atan2`: correctly rounded two-operand arctangent (V8's fdlibm
/// `Math.atan2` can sit one ulp off the libm result the runner prints).
pub const FLOAT_ATAN2: RuntimeItem = RuntimeItem {
    ns: Namespace::Float,
    name: "atan2",
    kind: RuntimeKind::Fn,
    targets: FLOAT_TS,
};
/// `float.hypot`: correctly rounded Euclidean hypotenuse (V8's `Math.hypot`
/// can sit one ulp off the libm result the runner prints).
pub const FLOAT_HYPOT: RuntimeItem = RuntimeItem {
    ns: Namespace::Float,
    name: "hypot",
    kind: RuntimeKind::Fn,
    targets: FLOAT_TS,
};

/// `exact.chk_literal`: the literal-past-carrier trap, spelled like `store` spells it.
pub const EXACT_CHK_LITERAL: RuntimeItem = exact_row_for("chk_literal", RuntimeKind::Fn, EXACT_TS);
/// `exact.hi`: High-part extraction for TypeScript exact bitwise operations.
pub const EXACT_HI: RuntimeItem = exact_row_for("hi", RuntimeKind::Fn, EXACT_TS);
/// `exact.lo`: Low-part extraction for TypeScript exact bitwise operations.
pub const EXACT_LO: RuntimeItem = exact_row_for("lo", RuntimeKind::Fn, EXACT_TS);
/// `exact.join`: Part recombination for TypeScript exact bitwise operations.
pub const EXACT_JOIN: RuntimeItem = exact_row_for("join", RuntimeKind::Fn, EXACT_TS);
/// `exact.float_rem`: Floating-point remainder entry in the TypeScript exact family.
pub const EXACT_FLOAT_REM: RuntimeItem = exact_row_for("float_rem", RuntimeKind::Fn, EXACT_TS);
/// `exact.true_div`: True-division entry for exact integer intermediates in TypeScript.
pub const EXACT_TRUE_DIV: RuntimeItem = exact_row_for("true_div", RuntimeKind::Fn, EXACT_TS);
/// `exact.true_div_f32`: Single-precision true-division entry for exact integer intermediates in
/// TypeScript.
pub const EXACT_TRUE_DIV_F32: RuntimeItem =
    exact_row_for("true_div_f32", RuntimeKind::Fn, EXACT_TS);
/// `exact.clamp`: TypeScript saturating store; spelling requires a `HirStoreSite` witness.
pub const EXACT_CLAMP: RuntimeItem = exact_row_for("clamp", RuntimeKind::StoreFn, EXACT_TS);

const DEC_RUST: &[Target] = &[Target::HirRust];
const DEC_GO: &[Target] = &[Target::HirGo];
const DEC_RUST_GO_TS: &[Target] = &[Target::HirRust, Target::HirTypeScript, Target::HirGo];
const DEC_RUST_TS: &[Target] = &[Target::HirRust, Target::HirTypeScript];
const DEC_GO_TS: &[Target] = &[Target::HirTypeScript, Target::HirGo];

/// Build a decimal row; stored-carrier conversions are ordinary function rows too.
const fn dec_row(name: &'static str, kind: RuntimeKind, targets: &'static [Target]) -> RuntimeItem {
    RuntimeItem {
        ns: Namespace::Dec,
        name,
        kind,
        targets,
    }
}

/// `dec.Carrier`: Go decimal coefficient/scale carrier type, spelled `rt.DecCarrier`.
pub const DEC_CARRIER: RuntimeItem = dec_row("Carrier", RuntimeKind::Type, DEC_GO);
/// `dec.add`: Decimal addition entry, not a destination-width store.
pub const DEC_ADD: RuntimeItem = dec_row("add", RuntimeKind::Fn, DEC_RUST_GO_TS);
/// `dec.cmp`: Decimal comparison entry, not a destination-width store.
pub const DEC_CMP: RuntimeItem = dec_row("cmp", RuntimeKind::Fn, DEC_RUST_GO_TS);
/// `dec.div`: Decimal division entry, not a destination-width store.
pub const DEC_DIV: RuntimeItem = dec_row("div", RuntimeKind::Fn, DEC_RUST_GO_TS);
/// `dec.f64`: Decimal-to-double conversion entry.
pub const DEC_F64: RuntimeItem = dec_row("f64", RuntimeKind::Fn, DEC_RUST_GO_TS);
/// `dec.float_cmp`: Comparison entry between decimal and floating-point representations.
pub const DEC_FLOAT_CMP: RuntimeItem = dec_row("float_cmp", RuntimeKind::Fn, DEC_GO_TS);
/// `dec.fmt`: Decimal text rendering entry.
pub const DEC_FMT: RuntimeItem = dec_row("fmt", RuntimeKind::Fn, DEC_RUST_GO_TS);
/// `dec.fmt_list`: Decimal-list rendering entry.
pub const DEC_FMT_LIST: RuntimeItem = dec_row("fmt_list", RuntimeKind::Fn, DEC_RUST_TS);
/// `dec.fmt_option`: Optional-decimal rendering entry in the Rust family.
pub const DEC_FMT_OPTION: RuntimeItem = dec_row("fmt_option", RuntimeKind::Fn, DEC_RUST);
/// `dec.fmt_option_with`: Optional-decimal rendering using supplied locale display tokens.
pub const DEC_FMT_OPTION_WITH: RuntimeItem = dec_row("fmt_option_with", RuntimeKind::Fn, DEC_RUST);
/// `dec.int`: Integer-to-decimal construction entry.
pub const DEC_INT: RuntimeItem = dec_row("int", RuntimeKind::Fn, DEC_RUST_GO_TS);
/// `dec.mul`: Decimal multiplication entry, not a destination-width store.
pub const DEC_MUL: RuntimeItem = dec_row("mul", RuntimeKind::Fn, DEC_RUST_GO_TS);
/// `dec.neg`: Decimal negation entry, not a destination-width store.
pub const DEC_NEG: RuntimeItem = dec_row("neg", RuntimeKind::Fn, DEC_RUST_GO_TS);
/// `dec.of`: Decimal construction entry; its call signature is not represented by the catalog.
pub const DEC_OF: RuntimeItem = dec_row("of", RuntimeKind::Fn, DEC_RUST_GO_TS);
/// `dec.parse`: Decimal text parsing entry, paired with the fallible `try_parse` entry.
pub const DEC_PARSE: RuntimeItem = dec_row("parse", RuntimeKind::Fn, DEC_RUST_GO_TS);
/// `dec.rem`: Decimal remainder entry, not a destination-width store.
pub const DEC_REM: RuntimeItem = dec_row("rem", RuntimeKind::Fn, DEC_RUST_GO_TS);
/// `dec.rhe`: Half-even rounding entry in the Rust decimal family.
pub const DEC_RHE: RuntimeItem = dec_row("rhe", RuntimeKind::Fn, DEC_RUST);
/// `dec.round`: Decimal rounding entry in the Rust family.
pub const DEC_ROUND: RuntimeItem = dec_row("round", RuntimeKind::Fn, DEC_RUST);
/// `dec.sqrt`: Exact decimal square root entry, rounded half-even at the operand scale.
pub const DEC_SQRT: RuntimeItem = dec_row("sqrt", RuntimeKind::Fn, DEC_RUST_GO_TS);
/// `dec.store`: Decimal stored-carrier conversion, classified as `Fn` rather than `StoreFn`.
///
/// These conversions occur where an unstored decimal is consumed, not only at HIR assignment
/// boundaries, so this catalog does not require a store witness for them.
pub const DEC_STORE: RuntimeItem = dec_row("store", RuntimeKind::Fn, DEC_RUST_GO_TS);
/// `dec.sub`: Decimal subtraction entry, not a destination-width store.
pub const DEC_SUB: RuntimeItem = dec_row("sub", RuntimeKind::Fn, DEC_RUST_GO_TS);
/// `dec.to_int`: Decimal-to-integer conversion entry.
pub const DEC_TO_INT: RuntimeItem = dec_row("to_int", RuntimeKind::Fn, DEC_GO_TS);
/// `dec.try_parse`: Fallible decimal parsing entry; target-specific failure values are outside this
/// schema.
pub const DEC_TRY_PARSE: RuntimeItem = dec_row("try_parse", RuntimeKind::Fn, DEC_RUST_GO_TS);
/// `dec.try_store`: Fallible decimal stored-carrier conversion; no `HirStoreSite` is required to
/// spell it.
pub const DEC_TRY_STORE: RuntimeItem = dec_row("try_store", RuntimeKind::Fn, DEC_RUST_GO_TS);

const INF_RUST: &[Target] = &[Target::HirRust];
const INF_GO: &[Target] = &[Target::HirGo];
const INF_TS: &[Target] = &[Target::HirTypeScript];
const INF_RUST_GO: &[Target] = &[Target::HirRust, Target::HirGo];
const INF_RUST_TS: &[Target] = &[Target::HirRust, Target::HirTypeScript];
const INF_GO_TS: &[Target] = &[Target::HirTypeScript, Target::HirGo];
const INF_RUST_GO_TS: &[Target] = &[Target::HirRust, Target::HirTypeScript, Target::HirGo];

/// Build an unbounded-integer row; bounded-slot stores are marked separately by their kind.
const fn inf_row(name: &'static str, kind: RuntimeKind, targets: &'static [Target]) -> RuntimeItem {
    RuntimeItem {
        ns: Namespace::Inf,
        name,
        kind,
        targets,
    }
}

/// `inf.z`: Go unbounded-integer normalization entry for the zero/nil representation.
pub const INF_Z: RuntimeItem = inf_row("z", RuntimeKind::Fn, INF_GO);
/// `inf.i`: Construction of an unbounded integer from a signed integer in Go.
pub const INF_I: RuntimeItem = inf_row("i", RuntimeKind::Fn, INF_GO);
/// `inf.u`: Construction of an unbounded integer from an unsigned integer in Go.
pub const INF_U: RuntimeItem = inf_row("u", RuntimeKind::Fn, INF_GO);
/// `inf.s`: Text construction entry in the Go unbounded-integer family.
pub const INF_S: RuntimeItem = inf_row("s", RuntimeKind::Fn, INF_GO);
/// `inf.sign`: Sign entry in the Go unbounded-integer family.
pub const INF_SIGN: RuntimeItem = inf_row("sign", RuntimeKind::Fn, INF_GO);
/// `inf.add`: Unbounded integer addition entry, not a destination-width store.
pub const INF_ADD: RuntimeItem = inf_row("add", RuntimeKind::Fn, INF_GO);
/// `inf.sub`: Unbounded integer subtraction entry, not a destination-width store.
pub const INF_SUB: RuntimeItem = inf_row("sub", RuntimeKind::Fn, INF_GO);
/// `inf.mul`: Unbounded integer multiplication entry, not a destination-width store.
pub const INF_MUL: RuntimeItem = inf_row("mul", RuntimeKind::Fn, INF_GO);
/// `inf.neg`: Unbounded integer negation entry, not a destination-width store.
pub const INF_NEG: RuntimeItem = inf_row("neg", RuntimeKind::Fn, INF_GO);
/// `inf.abs`: Unbounded integer absolute value entry, not a destination-width store.
pub const INF_ABS: RuntimeItem = inf_row("abs", RuntimeKind::Fn, INF_GO_TS);
/// `inf.not`: Unbounded integer bitwise complement entry, not a destination-width store.
pub const INF_NOT: RuntimeItem = inf_row("not", RuntimeKind::Fn, INF_GO);
/// `inf.and`: Unbounded integer bitwise conjunction entry, not a destination-width store.
pub const INF_AND: RuntimeItem = inf_row("and", RuntimeKind::Fn, INF_GO);
/// `inf.or`: Unbounded integer bitwise disjunction entry, not a destination-width store.
pub const INF_OR: RuntimeItem = inf_row("or", RuntimeKind::Fn, INF_GO);
/// `inf.xor`: Unbounded integer bitwise exclusive-or entry, not a destination-width store.
pub const INF_XOR: RuntimeItem = inf_row("xor", RuntimeKind::Fn, INF_GO);
/// `inf.div`: Unbounded integer division entry, not a destination-width store.
pub const INF_DIV: RuntimeItem = inf_row("div", RuntimeKind::Fn, INF_RUST_GO_TS);
/// `inf.mod`: Unbounded integer modulo entry, not a destination-width store.
pub const INF_MOD: RuntimeItem = inf_row("mod", RuntimeKind::Fn, INF_GO_TS);
/// `inf.shl`: Unbounded integer left shift entry, not a destination-width store.
pub const INF_SHL: RuntimeItem = inf_row("shl", RuntimeKind::Fn, INF_RUST_GO_TS);
/// `inf.shr`: Unbounded integer right shift entry, not a destination-width store.
pub const INF_SHR: RuntimeItem = inf_row("shr", RuntimeKind::Fn, INF_RUST_GO_TS);
/// `inf.pow`: Unbounded integer exponentiation entry, not a destination-width store.
pub const INF_POW: RuntimeItem = inf_row("pow", RuntimeKind::Fn, INF_RUST_GO_TS);
/// `inf.sum`: Unbounded-integer summation entry in Go.
pub const INF_SUM: RuntimeItem = inf_row("sum", RuntimeKind::Fn, INF_GO);
/// `inf.signum`: Signum entry in the Go unbounded-integer family.
pub const INF_SIGNUM: RuntimeItem = inf_row("signum", RuntimeKind::Fn, INF_GO);
/// `inf.max`: Maximum entry in the Go unbounded-integer family.
pub const INF_MAX: RuntimeItem = inf_row("max", RuntimeKind::Fn, INF_GO);
/// `inf.min`: Minimum entry in the Go unbounded-integer family.
pub const INF_MIN: RuntimeItem = inf_row("min", RuntimeKind::Fn, INF_GO);
/// `inf.list_eq`: Unbounded-integer list equality entry in Go.
pub const INF_LIST_EQ: RuntimeItem = inf_row("list_eq", RuntimeKind::Fn, INF_GO);
/// `inf.cmp`: Unbounded integer comparison entry, not a destination-width store.
pub const INF_CMP: RuntimeItem = inf_row("cmp", RuntimeKind::Fn, INF_GO);
/// `inf.lt_f`: Less-than comparison of an unbounded integer against a float in the Go family.
pub const INF_LT_F: RuntimeItem = inf_row("lt_f", RuntimeKind::Fn, INF_GO);
/// `inf.le_f`: Less-than-or-equal comparison of an unbounded integer against a float in the Go
/// family.
pub const INF_LE_F: RuntimeItem = inf_row("le_f", RuntimeKind::Fn, INF_GO);
/// `inf.gt_f`: Greater-than comparison of an unbounded integer against a float in the Go family.
pub const INF_GT_F: RuntimeItem = inf_row("gt_f", RuntimeKind::Fn, INF_GO);
/// `inf.ge_f`: Greater-than-or-equal comparison of an unbounded integer against a float in the Go
/// family.
pub const INF_GE_F: RuntimeItem = inf_row("ge_f", RuntimeKind::Fn, INF_GO);
/// `inf.eq_f`: Equality comparison of an unbounded integer against a float in the Go family.
pub const INF_EQ_F: RuntimeItem = inf_row("eq_f", RuntimeKind::Fn, INF_GO);
/// `inf.approx`: Approximation entry for unbounded integers.
pub const INF_APPROX: RuntimeItem = inf_row("approx", RuntimeKind::Fn, INF_RUST_GO_TS);
/// `inf.f64`: Double-precision conversion entry for unbounded integers in Go.
pub const INF_F64: RuntimeItem = inf_row("f64", RuntimeKind::Fn, INF_GO);
/// `inf.f32`: Single-precision conversion entry for unbounded integers.
pub const INF_F32: RuntimeItem = inf_row("f32", RuntimeKind::Fn, INF_RUST_GO);
/// `inf.from_f`: Construction of an unbounded integer from a float in Go.
pub const INF_FROM_F: RuntimeItem = inf_row("from_f", RuntimeKind::Fn, INF_GO);
/// `inf.parse`: Unbounded-integer parsing entry.
pub const INF_PARSE: RuntimeItem = inf_row("parse", RuntimeKind::Fn, INF_GO_TS);
/// `inf.str`: Unbounded-integer text rendering entry in Go.
pub const INF_STR: RuntimeItem = inf_row("str", RuntimeKind::Fn, INF_GO);
/// `inf.from_valor`: Unbounded-integer conversion entry from a dynamic value.
pub const INF_FROM_VALOR: RuntimeItem = inf_row("from_valor", RuntimeKind::Fn, INF_GO_TS);
/// `inf.from_bytes`: Unbounded-integer construction entry from bytes.
pub const INF_FROM_BYTES: RuntimeItem = inf_row("from_bytes", RuntimeKind::Fn, INF_GO_TS);
/// `inf.to_bytes`: Byte representation entry for an unbounded integer.
pub const INF_TO_BYTES: RuntimeItem = inf_row("to_bytes", RuntimeKind::Fn, INF_GO_TS);
/// `inf.pack`: Packing entry in the unbounded-integer family; argument layout is outside this
/// schema.
pub const INF_PACK: RuntimeItem = inf_row("pack", RuntimeKind::Fn, INF_RUST_GO_TS);
/// `inf.check_width`: Check a big integer against a fixed-width exact carrier.
pub const INF_CHECK_WIDTH: RuntimeItem = inf_row("check_width", RuntimeKind::Fn, INF_GO);
/// `inf.fits_i`: Signed-width fit query from an unbounded integer.
pub const INF_FITS_I: RuntimeItem = inf_row("fits_i", RuntimeKind::Fn, INF_GO);
/// `inf.fits_u`: Unsigned-width fit query from an unbounded integer.
pub const INF_FITS_U: RuntimeItem = inf_row("fits_u", RuntimeKind::Fn, INF_GO);
/// `inf.store_i`: Signed bounded-slot store from an unbounded integer; requires a store witness.
pub const INF_STORE_I: RuntimeItem = inf_row("store_i", RuntimeKind::StoreFn, INF_GO);
/// `inf.store_u`: Unsigned bounded-slot store from an unbounded integer; requires a store witness.
pub const INF_STORE_U: RuntimeItem = inf_row("store_u", RuntimeKind::StoreFn, INF_GO);
/// `inf.wrap`: Wrapping bounded-slot store from an unbounded integer. Spelling requires a store
/// witness.
pub const INF_WRAP: RuntimeItem = inf_row("wrap", RuntimeKind::StoreFn, INF_GO);
/// `inf.clamp_i`: Signed saturating store from an unbounded integer. Spelling requires a store
/// witness.
pub const INF_CLAMP_I: RuntimeItem = inf_row("clamp_i", RuntimeKind::StoreFn, INF_GO);
/// `inf.clamp_u`: Unsigned saturating store from an unbounded integer. Spelling requires a store
/// witness.
pub const INF_CLAMP_U: RuntimeItem = inf_row("clamp_u", RuntimeKind::StoreFn, INF_GO);
/// `inf.to_dec`: Decimal conversion entry for unbounded integers.
pub const INF_TO_DEC: RuntimeItem = inf_row("to_dec", RuntimeKind::Fn, INF_RUST_GO_TS);
/// `inf.key`: Comparable-key encoding entry for Go unbounded integers.
pub const INF_KEY: RuntimeItem = inf_row("key", RuntimeKind::Fn, INF_GO);
/// `inf.from_key`: Comparable-key decoding entry for Go unbounded integers.
pub const INF_FROM_KEY: RuntimeItem = inf_row("from_key", RuntimeKind::Fn, INF_GO);
/// `inf.part`: Go composite-key part type for an unbounded integer, spelled `rt.InfPart`.
pub const INF_PART: RuntimeItem = inf_row("part", RuntimeKind::Type, INF_GO);

/// `inf.big`: Bignum construction entry in the Rust unbounded-integer family.
pub const INF_BIG: RuntimeItem = inf_row("big", RuntimeKind::Fn, INF_RUST);
/// `inf.cmp_dec`: Comparison against a decimal in the Rust unbounded-integer family.
pub const INF_CMP_DEC: RuntimeItem = inf_row("cmp_dec", RuntimeKind::Fn, INF_RUST);
/// `inf.cmp_float`: Comparison against a float in the unbounded-integer family.
pub const INF_CMP_FLOAT: RuntimeItem = inf_row("cmp_float", RuntimeKind::Fn, INF_RUST_TS);
/// `inf.narrow`: Narrowing entry in the Rust unbounded-integer family, classified as an ordinary
/// function.
pub const INF_NARROW: RuntimeItem = inf_row("narrow", RuntimeKind::Fn, INF_RUST);
/// `inf.rem`: Unbounded integer remainder entry, not a destination-width store.
pub const INF_REM: RuntimeItem = inf_row("rem", RuntimeKind::Fn, INF_RUST);
/// `inf.store`: Checked bounded-slot store from an unbounded integer. Spelling requires a store
/// witness.
pub const INF_STORE: RuntimeItem = inf_row("store", RuntimeKind::StoreFn, INF_RUST_TS);
/// `inf.true_div`: True-division entry for unbounded integers.
pub const INF_TRUE_DIV: RuntimeItem = inf_row("true_div", RuntimeKind::Fn, INF_RUST_TS);

/// `inf.to_number`: TypeScript native-number conversion entry for an unbounded integer.
pub const INF_TO_NUMBER: RuntimeItem = inf_row("to_number", RuntimeKind::Fn, INF_TS);
/// `inf.clamp`: TypeScript saturating bounded-slot store from an unbounded integer; requires a
/// store witness.
pub const INF_CLAMP: RuntimeItem = inf_row("clamp", RuntimeKind::StoreFn, INF_TS);

/// `gen.Gen`: Rust synchronous generator carrier type, spelled at the generated crate root.
pub const GEN_GEN: RuntimeItem = RuntimeItem {
    ns: Namespace::Gen,
    name: "Gen",
    kind: RuntimeKind::Type,
    targets: &[Target::HirRust],
};
/// `gen.Yield`: Rust generator yield-channel type, spelled at the generated crate root.
pub const GEN_YIELD: RuntimeItem = RuntimeItem {
    ns: Namespace::Gen,
    name: "Yield",
    kind: RuntimeKind::Type,
    targets: &[Target::HirRust],
};

/// `gen.AsyncCursor`: Rust asynchronous generator cursor type, spelled at the generated crate root.
pub const GEN_ASYNC_CURSOR: RuntimeItem = RuntimeItem {
    ns: Namespace::Gen,
    name: "AsyncCursor",
    kind: RuntimeKind::Type,
    targets: &[Target::HirRust],
};
/// `gen.AsyncCursorShared`: Shared Rust asynchronous cursor type, spelled at the generated crate
/// root.
pub const GEN_ASYNC_CURSOR_SHARED: RuntimeItem = RuntimeItem {
    ns: Namespace::Gen,
    name: "AsyncCursorShared",
    kind: RuntimeKind::Type,
    targets: &[Target::HirRust],
};
/// `gen.block_on`: Blocking executor entry, spelled through the raw Rust module segment `r#gen`.
pub const GEN_BLOCK_ON: RuntimeItem = RuntimeItem {
    ns: Namespace::Gen,
    name: "block_on",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirRust],
};
/// `gen.block_on_tokio`: Tokio executor entry; this catalog does not check optional runtime feature
/// availability.
pub const GEN_BLOCK_ON_TOKIO: RuntimeItem = RuntimeItem {
    ns: Namespace::Gen,
    name: "block_on_tokio",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirRust],
};

/// `gen.send_or_drop`: Producer-answer entry for a receiver that may already have disconnected.
pub const GEN_SEND_OR_DROP: RuntimeItem = RuntimeItem {
    ns: Namespace::Gen,
    name: "send_or_drop",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirRust],
};

const FLOAT_RUST: &[Target] = &[Target::HirRust];

/// `float.sincos`: sine and cosine with shared range reduction.
pub const FLOAT_SINCOS: RuntimeItem = RuntimeItem {
    ns: Namespace::Float,
    name: "sincos",
    kind: RuntimeKind::Fn,
    targets: FLOAT_RUST,
};

/// `float.sincos_f16`: Paired binary64 computation, rounded to binary16 in `f32` carriers.
pub const FLOAT_SINCOS_F16: RuntimeItem = RuntimeItem {
    ns: Namespace::Float,
    name: "sincos_f16",
    kind: RuntimeKind::Fn,
    targets: FLOAT_RUST,
};

/// `float.sincos_bf16`: Paired binary64 computation, rounded to bfloat16 in `f32` carriers.
pub const FLOAT_SINCOS_BF16: RuntimeItem = RuntimeItem {
    ns: Namespace::Float,
    name: "sincos_bf16",
    kind: RuntimeKind::Fn,
    targets: FLOAT_RUST,
};

/// `float.f16_bits_to_f32`: Decode half-precision bits to an `f32` conversion intermediate.
pub const FLOAT_F16_BITS_TO_F32: RuntimeItem = RuntimeItem {
    ns: Namespace::Float,
    name: "f16_bits_to_f32",
    kind: RuntimeKind::Fn,
    targets: FLOAT_RUST,
};

/// `float.bf16_bits_to_f32`: Decode bfloat16 bits to an `f32` conversion intermediate.
pub const FLOAT_BF16_BITS_TO_F32: RuntimeItem = RuntimeItem {
    ns: Namespace::Float,
    name: "bf16_bits_to_f32",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirRust],
};

/// `float.f32_to_f16_bits`: Encode an `f32` intermediate as half-precision bits.
pub const FLOAT_F32_TO_F16_BITS: RuntimeItem = RuntimeItem {
    ns: Namespace::Float,
    name: "f32_to_f16_bits",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirRust],
};

/// `float.f32_to_bf16_bits`: Encode an `f32` intermediate as bfloat16 bits.
pub const FLOAT_F32_TO_BF16_BITS: RuntimeItem = RuntimeItem {
    ns: Namespace::Float,
    name: "f32_to_bf16_bits",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirRust],
};

/// `float.f64_to_f16_bits`: Encode an `f64` as half-precision bits without intermediate `f32` rounding.
pub const FLOAT_F64_TO_F16_BITS: RuntimeItem = RuntimeItem {
    ns: Namespace::Float,
    name: "f64_to_f16_bits",
    kind: RuntimeKind::Fn,
    targets: FLOAT_TS,
};

/// `float.f64_to_bf16_bits`: Encode an `f64` as bfloat16 bits without intermediate `f32` rounding.
pub const FLOAT_F64_TO_BF16_BITS: RuntimeItem = RuntimeItem {
    ns: Namespace::Float,
    name: "f64_to_bf16_bits",
    kind: RuntimeKind::Fn,
    targets: FLOAT_TS,
};

/// `float.int_to_f16_bits`: Encode an integer (`number | bigint`) as half-precision bits without intermediate `f64` rounding.
pub const FLOAT_INT_TO_F16_BITS: RuntimeItem = RuntimeItem {
    ns: Namespace::Float,
    name: "int_to_f16_bits",
    kind: RuntimeKind::Fn,
    targets: FLOAT_TS,
};

/// `float.int_to_bf16_bits`: Encode an integer (`number | bigint`) as bfloat16 bits without intermediate `f64` rounding.
pub const FLOAT_INT_TO_BF16_BITS: RuntimeItem = RuntimeItem {
    ns: Namespace::Float,
    name: "int_to_bf16_bits",
    kind: RuntimeKind::Fn,
    targets: FLOAT_TS,
};

const TRAP_RUST: &[Target] = &[Target::HirRust];

/// Build a Rust trap row; metadata construction never raises a trap or installs a handler.
const fn trap_row(name: &'static str, kind: RuntimeKind) -> RuntimeItem {
    RuntimeItem {
        ns: Namespace::Trap,
        name,
        kind,
        targets: TRAP_RUST,
    }
}

/// `trap.Trap`: Rust trap-kind type; spelling a type does not raise a failure.
pub const TRAP_TRAP: RuntimeItem = trap_row("Trap", RuntimeKind::Type);
/// `trap.fail`: Rust failure helper entry; this row records no trap text or call signature.
pub const TRAP_FAIL: RuntimeItem = trap_row("fail", RuntimeKind::Fn);
/// `trap.raise`: Rust trap-raising helper entry.
pub const TRAP_RAISE: RuntimeItem = trap_row("raise", RuntimeKind::Fn);
/// `trap.abort`: Rust abort helper entry; constructing or spelling the row has no process effect.
pub const TRAP_ABORT: RuntimeItem = trap_row("abort", RuntimeKind::Fn);
/// `trap.fail_result`: Rust failable-result failure helper entry.
pub const TRAP_FAIL_RESULT: RuntimeItem = trap_row("fail_result", RuntimeKind::Fn);
/// `trap.exit_on_trap`: Rust trap-exit policy setup entry; the catalog does not install that
/// policy.
pub const TRAP_EXIT_ON_TRAP: RuntimeItem = trap_row("exit_on_trap", RuntimeKind::Fn);
/// `trap.some`: Option-extraction helper entry for a caller-selected trap on absence.
pub const TRAP_SOME: RuntimeItem = trap_row("some", RuntimeKind::Fn);
/// `trap.ok`: Result-extraction helper entry for a caller-selected trap on failure.
pub const TRAP_OK: RuntimeItem = trap_row("ok", RuntimeKind::Fn);
/// `trap.ok_static`: Static-error result-extraction helper entry in the Rust trap family.
pub const TRAP_OK_STATIC: RuntimeItem = trap_row("ok_static", RuntimeKind::Fn);
/// `trap.require`: Assertion helper entry in the Rust trap family.
pub const TRAP_REQUIRE: RuntimeItem = trap_row("require", RuntimeKind::Fn);
/// `trap.unreachable`: Unreachable-path helper entry in the Rust trap family.
pub const TRAP_UNREACHABLE: RuntimeItem = trap_row("unreachable", RuntimeKind::Fn);

/// `json.Value`: TypeScript JSON-value carrier type.
pub const JSON_VALUE: RuntimeItem = RuntimeItem {
    ns: Namespace::Json,
    name: "Value",
    kind: RuntimeKind::Type,
    targets: &[Target::HirTypeScript],
};
/// `json.parse`: TypeScript JSON parsing entry.
pub const JSON_PARSE: RuntimeItem = RuntimeItem {
    ns: Namespace::Json,
    name: "parse",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirTypeScript],
};
/// `json.stringify`: TypeScript JSON serialization entry.
pub const JSON_STRINGIFY: RuntimeItem = RuntimeItem {
    ns: Namespace::Json,
    name: "stringify",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirTypeScript],
};
/// `json.parse_big_int`: TypeScript JSON parsing entry with big-integer handling.
pub const JSON_PARSE_BIG_INT: RuntimeItem = RuntimeItem {
    ns: Namespace::Json,
    name: "parse_big_int",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirTypeScript],
};
/// `json.stringify_big_int`: TypeScript JSON serialization entry with big-integer handling.
pub const JSON_STRINGIFY_BIG_INT: RuntimeItem = RuntimeItem {
    ns: Namespace::Json,
    name: "stringify_big_int",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirTypeScript],
};
/// `valor.box`: TypeScript dynamic-value boxing entry.
pub const VALOR_BOX: RuntimeItem = RuntimeItem {
    ns: Namespace::Valor,
    name: "box",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirTypeScript],
};
/// `valor.payload`: TypeScript dynamic-value payload extraction entry.
pub const VALOR_PAYLOAD: RuntimeItem = RuntimeItem {
    ns: Namespace::Valor,
    name: "payload",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirTypeScript],
};
/// `valor.is`: TypeScript dynamic-value classification entry.
pub const VALOR_IS: RuntimeItem = RuntimeItem {
    ns: Namespace::Valor,
    name: "is",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirTypeScript],
};
/// `valor.is_integer`: TypeScript dynamic-value integer classification entry.
pub const VALOR_IS_INTEGER: RuntimeItem = RuntimeItem {
    ns: Namespace::Valor,
    name: "is_integer",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirTypeScript],
};
/// `variant.value`: TypeScript variant-value extraction entry.
pub const VARIANT_VALUE: RuntimeItem = RuntimeItem {
    ns: Namespace::Variant,
    name: "value",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirTypeScript],
};
/// `tuple.TupleMap`: TypeScript tuple-keyed map carrier type.
pub const TUPLE_MAP: RuntimeItem = RuntimeItem {
    ns: Namespace::Tuple,
    name: "TupleMap",
    kind: RuntimeKind::Type,
    targets: &[Target::HirTypeScript],
};
/// `atomic.Atomic`: TypeScript atomic carrier type.
pub const ATOMIC_ATOMIC: RuntimeItem = RuntimeItem {
    ns: Namespace::Atomic,
    name: "Atomic",
    kind: RuntimeKind::Type,
    targets: &[Target::HirTypeScript],
};

const FORMAT_RUST: &[Target] = &[Target::HirRust];
const FORMAT_GO: &[Target] = &[Target::HirGo];
const FORMAT_RUST_GO: &[Target] = &[Target::HirRust, Target::HirGo];
const FORMAT_RUST_GO_TS: &[Target] = &[Target::HirRust, Target::HirTypeScript, Target::HirGo];

/// Build a format renderer or layout-type row; neither requires a store-site witness.
const fn format_row(
    name: &'static str,
    kind: RuntimeKind,
    targets: &'static [Target],
) -> RuntimeItem {
    RuntimeItem {
        ns: Namespace::Format,
        name,
        kind,
        targets,
    }
}

/// `format.Fmt`: Rust format-layout type, spelled `faber::Fmt` rather than inside the namespace
/// module.
pub const FORMAT_FMT: RuntimeItem = format_row("Fmt", RuntimeKind::Type, FORMAT_RUST);
/// `format.Spec`: Go format-layout type, spelled `rt.FormatSpec`.
pub const FORMAT_SPEC: RuntimeItem = format_row("Spec", RuntimeKind::Type, FORMAT_GO);
/// `format.decimal`: Decimal format-operator renderer entry.
pub const FORMAT_DECIMAL: RuntimeItem = format_row("decimal", RuntimeKind::Fn, FORMAT_RUST_GO);
/// `format.float`: Floating-point format-operator renderer entry.
pub const FORMAT_FLOAT: RuntimeItem = format_row("float", RuntimeKind::Fn, FORMAT_RUST_GO_TS);
/// `format.instans`: Time-value format-operator renderer entry.
pub const FORMAT_INSTANS: RuntimeItem = format_row("instans", RuntimeKind::Fn, FORMAT_RUST_GO_TS);
/// `format.int`: Integer format-operator renderer entry.
pub const FORMAT_INT: RuntimeItem = format_row("int", RuntimeKind::Fn, FORMAT_RUST_GO_TS);
/// `format.magnus`: Unbounded-integer format renderer entry in the Rust/Go families.
pub const FORMAT_MAGNUS: RuntimeItem = format_row("magnus", RuntimeKind::Fn, FORMAT_RUST_GO);
/// `format.magnus_sci`: Scientific unbounded-integer format renderer entry in the Rust/Go families.
pub const FORMAT_MAGNUS_SCI: RuntimeItem =
    format_row("magnus_sci", RuntimeKind::Fn, FORMAT_RUST_GO);
/// `format.pad`: Format-layout padding entry.
pub const FORMAT_PAD: RuntimeItem = format_row("pad", RuntimeKind::Fn, FORMAT_RUST_GO_TS);
/// `format.sci`: Scientific numeric format renderer entry.
pub const FORMAT_SCI: RuntimeItem = format_row("sci", RuntimeKind::Fn, FORMAT_RUST_GO_TS);
/// `format.signed`: Signed format renderer entry in Go.
pub const FORMAT_SIGNED: RuntimeItem = format_row("signed", RuntimeKind::Fn, FORMAT_GO);
/// `format.text`: Text format-operator renderer entry.
pub const FORMAT_TEXT: RuntimeItem = format_row("text", RuntimeKind::Fn, FORMAT_RUST_GO_TS);

const SHAPED_GO: &[Target] = &[Target::HirGo];

/// Default a shaped carrier/helper to Go; shared types override the target slice.
const fn shaped_row(ns: Namespace, name: &'static str, kind: RuntimeKind) -> RuntimeItem {
    RuntimeItem {
        ns,
        name,
        kind,
        targets: SHAPED_GO,
    }
}

/// `tensor.Tensor`: Dense tensor carrier type shared by the Go and TypeScript entries.
pub const TENSOR_TENSOR: RuntimeItem = RuntimeItem {
    targets: &[Target::HirGo, Target::HirTypeScript],
    ..shaped_row(Namespace::Tensor, "Tensor", RuntimeKind::Type)
};
/// `tensor.element_count`: Go shape-to-element-count helper entry.
pub const TENSOR_ELEMENT_COUNT: RuntimeItem =
    shaped_row(Namespace::Tensor, "element_count", RuntimeKind::Fn);
/// `tensor.shape_matches_byte_count`: Go bytes-to-tensor length check entry.
pub const TENSOR_SHAPE_MATCHES_BYTE_COUNT: RuntimeItem = shaped_row(
    Namespace::Tensor,
    "shape_matches_byte_count",
    RuntimeKind::Fn,
);
/// `tensor.to_sparsa`: Go dense-to-sparse tensor conversion entry.
pub const TENSOR_TO_SPARSA: RuntimeItem =
    shaped_row(Namespace::Tensor, "to_sparsa", RuntimeKind::Fn);
/// `tensor.EdgeClamp`: Go built-in clamp tensor edge-policy marker type.
pub const TENSOR_EDGE_CLAMP: RuntimeItem =
    shaped_row(Namespace::Tensor, "EdgeClamp", RuntimeKind::Type);
/// `tensor.EdgeReflect`: Go built-in reflect tensor edge-policy marker type.
pub const TENSOR_EDGE_REFLECT: RuntimeItem =
    shaped_row(Namespace::Tensor, "EdgeReflect", RuntimeKind::Type);
/// `tensor.EdgeWrap`: Go built-in wrap tensor edge-policy marker type.
pub const TENSOR_EDGE_WRAP: RuntimeItem =
    shaped_row(Namespace::Tensor, "EdgeWrap", RuntimeKind::Type);
/// `tensor.disloco`: Go tensor shift helper returning `TensorTensor[*T]`.
pub const TENSOR_DISLOCO: RuntimeItem = shaped_row(Namespace::Tensor, "disloco", RuntimeKind::Fn);
/// `tensor.disloco_ptr`: Go tensor shift helper for pointer-carried genus elements.
pub const TENSOR_DISLOCO_PTR: RuntimeItem =
    shaped_row(Namespace::Tensor, "disloco_ptr", RuntimeKind::Fn);
/// `tensor.limes`: Go tensor edge-policy resolution helper for `TensorTensor[*T]`.
pub const TENSOR_LIMES: RuntimeItem = shaped_row(Namespace::Tensor, "limes", RuntimeKind::Fn);
/// `tensor.limes_ptr`: Go tensor edge-policy resolution helper for pointer-carried genus elements.
pub const TENSOR_LIMES_PTR: RuntimeItem =
    shaped_row(Namespace::Tensor, "limes_ptr", RuntimeKind::Fn);
/// `tensor.coalesce_optional`: Go elementwise coalesce for `Tensor<Option<T>>` with scalar fallback.
pub const TENSOR_COALESCE_OPTIONAL: RuntimeItem =
    shaped_row(Namespace::Tensor, "coalesce_optional", RuntimeKind::Fn);
/// `tensor.coalesce_optional_tensor`: Go elementwise coalesce for `Tensor<Option<T>>` with tensor fallback.
pub const TENSOR_COALESCE_OPTIONAL_TENSOR: RuntimeItem = shaped_row(
    Namespace::Tensor,
    "coalesce_optional_tensor",
    RuntimeKind::Fn,
);
/// `tensor.coalesce_optional_ptr`: Go elementwise coalesce for `Tensor<Option<*Genus>>` with scalar fallback.
pub const TENSOR_COALESCE_OPTIONAL_PTR: RuntimeItem =
    shaped_row(Namespace::Tensor, "coalesce_optional_ptr", RuntimeKind::Fn);
/// `tensor.coalesce_optional_ptr_tensor`: Go elementwise coalesce for `Tensor<Option<*Genus>>` with tensor fallback.
pub const TENSOR_COALESCE_OPTIONAL_PTR_TENSOR: RuntimeItem = shaped_row(
    Namespace::Tensor,
    "coalesce_optional_ptr_tensor",
    RuntimeKind::Fn,
);
/// `vector.Vector`: Go vector carrier type.
pub const VECTOR_VECTOR: RuntimeItem = shaped_row(Namespace::Vector, "Vector", RuntimeKind::Type);
/// `vector.from_list`: Go vector construction entry from a list.
pub const VECTOR_FROM_LIST: RuntimeItem =
    shaped_row(Namespace::Vector, "from_list", RuntimeKind::Fn);
/// `sparsa.Sparsa`: Sparse tensor carrier type shared by the Go and TypeScript entries.
pub const SPARSA_SPARSA: RuntimeItem = RuntimeItem {
    targets: &[Target::HirGo, Target::HirTypeScript],
    ..shaped_row(Namespace::Sparsa, "Sparsa", RuntimeKind::Type)
};
/// `matrix.Matrix`: Matrix carrier type shared by the Go and TypeScript entries.
pub const MATRIX_MATRIX: RuntimeItem = RuntimeItem {
    ns: Namespace::Matrix,
    name: "Matrix",
    kind: RuntimeKind::Type,
    targets: EXACT_GO_TS,
};
/// `matrix.New`: Go zero-filled matrix constructor.
pub const MATRIX_NEW: RuntimeItem = RuntimeItem {
    ns: Namespace::Matrix,
    name: "New",
    kind: RuntimeKind::Fn,
    targets: EXACT_GO,
};
/// `matrix.FromList`: Go row-major matrix constructor with a checked cell count.
pub const MATRIX_FROM_LIST: RuntimeItem = RuntimeItem {
    ns: Namespace::Matrix,
    name: "FromList",
    kind: RuntimeKind::Fn,
    targets: EXACT_GO,
};
/// `matrix.Index`: Go row/column selector used by matrix bracket ranges.
pub const MATRIX_INDEX: RuntimeItem = RuntimeItem {
    ns: Namespace::Matrix,
    name: "Index",
    kind: RuntimeKind::Type,
    targets: EXACT_GO,
};
/// `matrix.IndexValue`: Go scalar coordinate selector.
pub const MATRIX_INDEX_VALUE: RuntimeItem = RuntimeItem {
    ns: Namespace::Matrix,
    name: "IndexValue",
    kind: RuntimeKind::Fn,
    targets: EXACT_GO,
};
/// `matrix.IndexRange`: Go axis-range selector.
pub const MATRIX_INDEX_RANGE: RuntimeItem = RuntimeItem {
    ns: Namespace::Matrix,
    name: "IndexRange",
    kind: RuntimeKind::Fn,
    targets: EXACT_GO,
};
/// `matrix.Select`: Go checked matrix coordinate/range selection.
pub const MATRIX_SELECT: RuntimeItem = RuntimeItem {
    ns: Namespace::Matrix,
    name: "Select",
    kind: RuntimeKind::Fn,
    targets: EXACT_GO,
};
/// `matrix.ElementCount`: Go checked row/column element-count helper.
pub const MATRIX_ELEMENT_COUNT: RuntimeItem = RuntimeItem {
    ns: Namespace::Matrix,
    name: "ElementCount",
    kind: RuntimeKind::Fn,
    targets: EXACT_GO,
};

/// `vector.normalize`: TypeScript vector normalization free-function entry, not a prototype method.
pub const VECTOR_NORMALIZE: RuntimeItem = RuntimeItem {
    ns: Namespace::Vector,
    name: "normalize",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirTypeScript],
};
/// `vector.norm`: TypeScript vector Euclidean norm free-function entry, not a prototype method.
pub const VECTOR_NORM: RuntimeItem = RuntimeItem {
    ns: Namespace::Vector,
    name: "norm",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirTypeScript],
};
/// `sparsa.new`: Go sparse tensor construction entry.
pub const SPARSA_NEW: RuntimeItem = shaped_row(Namespace::Sparsa, "new", RuntimeKind::Fn);

const CARRIER_GO: &[Target] = &[Target::HirGo];

const CARRIER_GO_TS: &[Target] = &[Target::HirGo, Target::HirTypeScript];
const CARRIER_TS: &[Target] = &[Target::HirTypeScript];

/// Build a Go ordering, interval, tuple, time or dynamic-value row.
const fn carrier_row(ns: Namespace, name: &'static str, kind: RuntimeKind) -> RuntimeItem {
    RuntimeItem {
        ns,
        name,
        kind,
        targets: CARRIER_GO,
    }
}

/// `order.order`: Go ordering-contract dispatch entry.
pub const ORDER_ORDER: RuntimeItem = carrier_row(Namespace::Order, "order", RuntimeKind::Fn);
/// `order.compare`: Three-way comparison entry shared by the Go and TypeScript families.
pub const ORDER_COMPARE: RuntimeItem = RuntimeItem {
    ns: Namespace::Order,
    name: "compare",
    kind: RuntimeKind::Fn,
    targets: CARRIER_GO_TS,
};
/// `order.float_less`: Go total-order float less-than entry used for sorting.
pub const ORDER_FLOAT_LESS: RuntimeItem =
    carrier_row(Namespace::Order, "float_less", RuntimeKind::Fn);
/// `order.equal`: Go structural equality entry, distinct from native pointer identity.
pub const ORDER_EQUAL: RuntimeItem = carrier_row(Namespace::Order, "equal", RuntimeKind::Fn);
/// `order.text_compare`: TypeScript code-point text comparison entry.
pub const ORDER_TEXT_COMPARE: RuntimeItem = RuntimeItem {
    ns: Namespace::Order,
    name: "text_compare",
    kind: RuntimeKind::Fn,
    targets: CARRIER_TS,
};
/// `dup.duplicate`: TypeScript deep-copy entry for value-copy boundaries.
pub const DUP_DUPLICATE: RuntimeItem = RuntimeItem {
    ns: Namespace::Dup,
    name: "duplicate",
    kind: RuntimeKind::Fn,
    targets: CARRIER_TS,
};
/// `intervallum.Intervallum`: Go interval carrier type.
pub const INTERVALLUM_INTERVALLUM: RuntimeItem =
    carrier_row(Namespace::Intervallum, "Intervallum", RuntimeKind::Type);
/// `intervallum.value`: Go interval construction entry.
pub const INTERVALLUM_VALUE: RuntimeItem =
    carrier_row(Namespace::Intervallum, "value", RuntimeKind::Fn);
/// `tuple.genus_key`: Go struct value-key encoding entry, distinct from pointer identity.
pub const TUPLE_GENUS_KEY: RuntimeItem =
    carrier_row(Namespace::Tuple, "genus_key", RuntimeKind::Fn);
/// `tuple.key`: Go comparable tuple-key encoding entry.
pub const TUPLE_KEY: RuntimeItem = carrier_row(Namespace::Tuple, "key", RuntimeKind::Fn);
/// `tuple.parts`: Go comparable tuple-key decoding entry.
pub const TUPLE_PARTS: RuntimeItem = carrier_row(Namespace::Tuple, "parts", RuntimeKind::Fn);
/// `instans.parse`: Go time-value parsing entry.
pub const INSTANS_PARSE: RuntimeItem = carrier_row(Namespace::Instans, "parse", RuntimeKind::Fn);
/// `valor.struct`: Go dynamic-value-to-struct decoding entry; field extraction is not described by
/// this row.
pub const VALOR_STRUCT: RuntimeItem = carrier_row(Namespace::Valor, "struct", RuntimeKind::Fn);
/// `valor.numerus`: Go dynamic-value-to-integer extraction entry; text and non-integer values fail.
pub const VALOR_NUMERUS: RuntimeItem = carrier_row(Namespace::Valor, "numerus", RuntimeKind::Fn);

const SERMO_GO_TS: &[Target] = &[Target::HirGo, Target::HirTypeScript];

const SERMO_GO: &[Target] = &[Target::HirGo];

/// Default a conversation row to Go; shared carrier types override the target slice.
const fn sermo_row(name: &'static str, kind: RuntimeKind) -> RuntimeItem {
    RuntimeItem {
        ns: Namespace::Sermo,
        name,
        kind,
        targets: SERMO_GO,
    }
}

/// `sermo.Sermo`: Conversation handle type shared by the Go and TypeScript entries.
pub const SERMO_SERMO: RuntimeItem = RuntimeItem {
    ns: Namespace::Sermo,
    name: "Sermo",
    kind: RuntimeKind::Type,
    targets: SERMO_GO_TS,
};
/// `sermo.Meus`: One directional conversation-view type shared by Go and TypeScript.
pub const SERMO_MEUS: RuntimeItem = RuntimeItem {
    ns: Namespace::Sermo,
    name: "Meus",
    kind: RuntimeKind::Type,
    targets: SERMO_GO_TS,
};
/// `sermo.Tuus`: The complementary directional conversation-view type shared by Go and TypeScript.
pub const SERMO_TUUS: RuntimeItem = RuntimeItem {
    ns: Namespace::Sermo,
    name: "Tuus",
    kind: RuntimeKind::Type,
    targets: SERMO_GO_TS,
};
/// `sermo.Scrinium`: Typed conversation-frame carrier, kept in the conversation namespace.
pub const SERMO_SCRINIUM: RuntimeItem = RuntimeItem {
    ns: Namespace::Sermo,
    name: "Scrinium",
    kind: RuntimeKind::Type,
    targets: SERMO_GO_TS,
};
/// `sermo.Status`: Conversation status type shared by the Go and TypeScript entries.
pub const SERMO_STATUS: RuntimeItem = RuntimeItem {
    ns: Namespace::Sermo,
    name: "Status",
    kind: RuntimeKind::Type,
    targets: SERMO_GO_TS,
};
/// Status-variant values. Go spells them as types; TypeScript spells the same
/// rows as the singleton members of `sermo` (`sermo.Done`, …).
const fn sermo_variant(name: &'static str) -> RuntimeItem {
    RuntimeItem {
        ns: Namespace::Sermo,
        name,
        kind: RuntimeKind::Type,
        targets: SERMO_GO_TS,
    }
}

/// `sermo.Request`: request-frame status member.
pub const SERMO_REQUEST: RuntimeItem = sermo_variant("Request");
/// `sermo.Item`: item-frame status member.
pub const SERMO_ITEM: RuntimeItem = sermo_variant("Item");
/// `sermo.Byte`: byte-frame status member.
pub const SERMO_BYTE: RuntimeItem = sermo_variant("Byte");
/// `sermo.Bulk`: bulk-frame status member.
pub const SERMO_BULK: RuntimeItem = sermo_variant("Bulk");
/// `sermo.Done`: completion status member (`status.done`).
pub const SERMO_DONE: RuntimeItem = sermo_variant("Done");
/// `sermo.Error`: error-frame status member.
pub const SERMO_ERROR: RuntimeItem = sermo_variant("Error");
/// `sermo.Cancel`: cancellation status member.
pub const SERMO_CANCEL: RuntimeItem = sermo_variant("Cancel");
/// `sermo.Conversation`: Go served-conversation record type.
pub const SERMO_CONVERSATION: RuntimeItem = sermo_row("Conversation", RuntimeKind::Type);
/// `sermo.conv_item`: Go conversation item-frame sending entry.
pub const SERMO_CONV_ITEM: RuntimeItem = sermo_row("conv_item", RuntimeKind::Fn);
/// `sermo.open`: Go conversation opening entry.
pub const SERMO_OPEN: RuntimeItem = sermo_row("open", RuntimeKind::Fn);
/// `sermo.set_opener`: Go conversation opener installation entry.
pub const SERMO_SET_OPENER: RuntimeItem = sermo_row("set_opener", RuntimeKind::Fn);
/// `sermo.dispatch`: Go conversation dispatch entry.
pub const SERMO_DISPATCH: RuntimeItem = sermo_row("dispatch", RuntimeKind::Fn);
/// `sermo.install_routes`: Go static-route installation entry.
pub const SERMO_INSTALL_ROUTES: RuntimeItem = sermo_row("install_routes", RuntimeKind::Fn);
/// `sermo.as_meus`: Go directional-view construction entry for `Meus`.
pub const SERMO_AS_MEUS: RuntimeItem = sermo_row("as_meus", RuntimeKind::Fn);
/// `sermo.as_tuus`: Go directional-view construction entry for `Tuus`.
pub const SERMO_AS_TUUS: RuntimeItem = sermo_row("as_tuus", RuntimeKind::Fn);
/// `sermo.read_text`: Go conversation-to-text materialization entry.
pub const SERMO_READ_TEXT: RuntimeItem = sermo_row("read_text", RuntimeKind::Fn);
/// `sermo.read_text_result`: Go fallible conversation-to-text entry, paired with `read_text`.
pub const SERMO_READ_TEXT_RESULT: RuntimeItem = sermo_row("read_text_result", RuntimeKind::Fn);
/// `sermo.fault_record`: Conversation failure crossing-record entry shared by Go and TypeScript.
pub const SERMO_FAULT_RECORD: RuntimeItem = RuntimeItem {
    ns: Namespace::Sermo,
    name: "fault_record",
    kind: RuntimeKind::Fn,
    targets: SERMO_GO_TS,
};
/// `sermo.read_numerus`: Go conversation-to-integer materialization entry.
pub const SERMO_READ_NUMERUS: RuntimeItem = sermo_row("read_numerus", RuntimeKind::Fn);
/// `sermo.drain`: Go conversation draining entry.
pub const SERMO_DRAIN: RuntimeItem = sermo_row("drain", RuntimeKind::Fn);
/// `sermo.read_value`: Go conversation-to-dynamic-value materialization entry.
pub const SERMO_READ_VALUE: RuntimeItem = sermo_row("read_value", RuntimeKind::Fn);
/// `sermo.read_value_result`: Go fallible dynamic-value reader entry, paired with `read_value`.
pub const SERMO_READ_VALUE_RESULT: RuntimeItem = sermo_row("read_value_result", RuntimeKind::Fn);
/// `sermo.read_bool`: Go conversation-to-boolean materialization entry.
pub const SERMO_READ_BOOL: RuntimeItem = sermo_row("read_bool", RuntimeKind::Fn);
/// `sermo.read_bool_result`: Go fallible boolean reader entry, paired with `read_bool`.
pub const SERMO_READ_BOOL_RESULT: RuntimeItem = sermo_row("read_bool_result", RuntimeKind::Fn);
/// `sermo.read_float`: Go conversation-to-float materialization entry.
pub const SERMO_READ_FLOAT: RuntimeItem = sermo_row("read_float", RuntimeKind::Fn);
/// `sermo.read_float_result`: Go fallible float reader entry, paired with `read_float`.
pub const SERMO_READ_FLOAT_RESULT: RuntimeItem = sermo_row("read_float_result", RuntimeKind::Fn);
/// `sermo.read_bytes`: Go conversation-to-byte-buffer materialization entry.
pub const SERMO_READ_BYTES: RuntimeItem = sermo_row("read_bytes", RuntimeKind::Fn);
/// `sermo.read_bytes_result`: Go fallible byte-buffer reader entry, paired with `read_bytes`.
pub const SERMO_READ_BYTES_RESULT: RuntimeItem = sermo_row("read_bytes_result", RuntimeKind::Fn);
/// `sermo.read_strings`: Go conversation-to-text-list materialization entry.
pub const SERMO_READ_STRINGS: RuntimeItem = sermo_row("read_strings", RuntimeKind::Fn);
/// `sermo.read_strings_result`: Go fallible text-list reader entry, paired with `read_strings`.
pub const SERMO_READ_STRINGS_RESULT: RuntimeItem =
    sermo_row("read_strings_result", RuntimeKind::Fn);
/// `sermo.read_as`: Go type-directed conversation reader entry.
pub const SERMO_READ_AS: RuntimeItem = sermo_row("read_as", RuntimeKind::Fn);
/// `sermo.read_as_result`: Go fallible type-directed reader entry, paired with `read_as`.
pub const SERMO_READ_AS_RESULT: RuntimeItem = sermo_row("read_as_result", RuntimeKind::Fn);
/// `sermo.drain_result`: Go fallible conversation draining entry, paired with `drain`.
pub const SERMO_DRAIN_RESULT: RuntimeItem = sermo_row("drain_result", RuntimeKind::Fn);
/// `sermo.read_all`: Go process-stdin whole-input reader entry; spelling the row does not read stdin.
pub const SERMO_READ_ALL: RuntimeItem = sermo_row("read_all", RuntimeKind::Fn);
/// `sermo.read_line`: Go process-stdin line reader entry; spelling the row does not read stdin.
pub const SERMO_READ_LINE: RuntimeItem = sermo_row("read_line", RuntimeKind::Fn);

/// `trap.text_window`: Go Unicode-character text-window helper entry, not a byte-window operation.
pub const TRAP_TEXT_WINDOW: RuntimeItem = RuntimeItem {
    ns: Namespace::Trap,
    name: "text_window",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirGo],
};

/// Build a Go text helper row for non-native rendering or Unicode conventions.
const fn text_row(name: &'static str) -> RuntimeItem {
    RuntimeItem {
        ns: Namespace::Text,
        name,
        kind: RuntimeKind::Fn,
        targets: &[Target::HirGo],
    }
}

/// `text.split`: Go text splitting entry with Faber rather than native-library conventions.
pub const TEXT_SPLIT: RuntimeItem = text_row("split");
/// `text.upper`: Go Unicode uppercase mapping entry.
pub const TEXT_UPPER: RuntimeItem = text_row("upper");
/// `text.lower`: Go Unicode lowercase mapping entry.
pub const TEXT_LOWER: RuntimeItem = text_row("lower");
/// `text.parse_float`: Go text-to-float parsing entry.
pub const TEXT_PARSE_FLOAT: RuntimeItem = text_row("parse_float");
/// `text.float`: Go plain-digit float rendering entry.
pub const TEXT_FLOAT: RuntimeItem = text_row("float");

/// Property name for distinguishing a TypeScript assertion defect from a recoverable conversion
/// failure. This is a data key, not a helper row, so it is absent from [`TABLE`].
pub const TS_ASSERTION_MARKER: &str = "__faberAssertion";

const REGEX_RUST_SWIFT_PY: &[Target] = &[Target::HirRust, Target::HirSwift, Target::HirPython];
const REGEX_RUST_PY: &[Target] = &[Target::HirRust, Target::HirPython];
const REGEX_GO: &[Target] = &[Target::HirGo];
const REGEX_GO_SWIFT: &[Target] = &[Target::HirGo, Target::HirSwift];
const REGEX_TS: &[Target] = &[Target::HirTypeScript];
const REGEX_SWIFT_PY: &[Target] = &[Target::HirSwift, Target::HirPython];
const REGEX_GO_TS_SWIFT_PY: &[Target] = &[
    Target::HirGo,
    Target::HirTypeScript,
    Target::HirSwift,
    Target::HirPython,
];
const REGEX_ALL: &[Target] = &[
    Target::HirRust,
    Target::HirGo,
    Target::HirTypeScript,
    Target::HirSwift,
    Target::HirPython,
];

/// Build a regex row with explicit coverage; free functions and methods differ by target.
const fn regex_row(
    name: &'static str,
    kind: RuntimeKind,
    targets: &'static [Target],
) -> RuntimeItem {
    RuntimeItem {
        ns: Namespace::Regex,
        name,
        kind,
        targets,
    }
}

/// `regex.matches`: Compiled-pattern matching predicate entry.
pub const REGEX_MATCHES: RuntimeItem = regex_row("matches", RuntimeKind::Fn, REGEX_RUST_SWIFT_PY);
/// `regex.find`: First-match search entry on a compiled pattern.
pub const REGEX_FIND: RuntimeItem = regex_row("find", RuntimeKind::Fn, REGEX_RUST_SWIFT_PY);
/// `regex.find_all`: All-matches search entry on a compiled pattern.
pub const REGEX_FIND_ALL: RuntimeItem = regex_row("find_all", RuntimeKind::Fn, REGEX_RUST_SWIFT_PY);
/// `regex.split`: Compiled-pattern text splitting entry.
pub const REGEX_SPLIT: RuntimeItem = regex_row("split", RuntimeKind::Fn, REGEX_RUST_SWIFT_PY);
/// `regex.replace`: Compiled-pattern text replacement entry.
pub const REGEX_REPLACE: RuntimeItem = regex_row("replace", RuntimeKind::Fn, REGEX_RUST_SWIFT_PY);
/// `regex.replace_with`: Callback replacement entry in the Rust/Python regex families.
pub const REGEX_REPLACE_WITH: RuntimeItem =
    regex_row("replace_with", RuntimeKind::Fn, REGEX_RUST_PY);
/// `regex.match_text`: Matched-text extraction entry.
pub const REGEX_MATCH_TEXT: RuntimeItem =
    regex_row("match_text", RuntimeKind::Fn, REGEX_RUST_SWIFT_PY);
/// `regex.match_start`: Match-start position entry; offsets are intended as Unicode code points,
/// not bytes.
pub const REGEX_MATCH_START: RuntimeItem =
    regex_row("match_start", RuntimeKind::Fn, REGEX_RUST_SWIFT_PY);
/// `regex.match_end`: Match-end position entry; offsets are intended as Unicode code points, not
/// bytes.
pub const REGEX_MATCH_END: RuntimeItem =
    regex_row("match_end", RuntimeKind::Fn, REGEX_RUST_SWIFT_PY);
/// `regex.match_group`: Numbered capture extraction entry.
pub const REGEX_MATCH_GROUP: RuntimeItem =
    regex_row("match_group", RuntimeKind::Fn, REGEX_RUST_SWIFT_PY);
/// `regex.match_named`: Named capture extraction entry.
pub const REGEX_MATCH_NAMED: RuntimeItem =
    regex_row("match_named", RuntimeKind::Fn, REGEX_RUST_SWIFT_PY);

/// `regex.Regex`: Compiled-pattern carrier type for targets that name it through a namespace.
pub const REGEX_REGEX: RuntimeItem = regex_row("Regex", RuntimeKind::Type, REGEX_GO_TS_SWIFT_PY);
/// `regex.Match`: Successful-match carrier type for targets that name it through a namespace.
pub const REGEX_MATCH: RuntimeItem = regex_row("Match", RuntimeKind::Type, REGEX_GO_TS_SWIFT_PY);
/// `regex.new`: Go compiled-pattern constructor entry.
pub const REGEX_NEW: RuntimeItem = regex_row("new", RuntimeKind::Fn, REGEX_GO);
/// `regex.escape`: Pattern-metacharacter escaping entry.
pub const REGEX_ESCAPE: RuntimeItem = regex_row("escape", RuntimeKind::Fn, REGEX_ALL);
/// `regex.replace_each`: Per-match replacement entry in the Go/Swift regex families.
pub const REGEX_REPLACE_EACH: RuntimeItem =
    regex_row("replace_each", RuntimeKind::Fn, REGEX_GO_SWIFT);

/// `regex.RegexError`: TypeScript pattern-compilation failure type.
pub const REGEX_ERROR: RuntimeItem = regex_row("RegexError", RuntimeKind::Type, REGEX_TS);

/// `regex.compile`: Compiled-pattern construction entry in the Swift/Python families.
pub const REGEX_COMPILE: RuntimeItem = regex_row("compile", RuntimeKind::Fn, REGEX_SWIFT_PY);

/// `regex.compile_or_trap`: Rust pattern-conversion entry intended to trap on rejection.
pub const REGEX_COMPILE_OR_TRAP: RuntimeItem =
    regex_row("compile_or_trap", RuntimeKind::Fn, &[Target::HirRust]);
/// `regex.literal_or_trap`: Rust compiled-literal entry intended to trap on rejection.
pub const REGEX_LITERAL_OR_TRAP: RuntimeItem =
    regex_row("literal_or_trap", RuntimeKind::Fn, &[Target::HirRust]);

/// `lane_launch.run`: TypeScript deterministic chunk-semantics lane executor.
pub const LANE_LAUNCH_RUN: RuntimeItem = RuntimeItem {
    ns: Namespace::LaneLaunch,
    name: "run",
    kind: RuntimeKind::Fn,
    targets: DISPLAY_TS,
};
/// `lane_launch.publish`: TypeScript lane-write log publisher.
pub const LANE_LAUNCH_PUBLISH: RuntimeItem = RuntimeItem {
    ns: Namespace::LaneLaunch,
    name: "publish",
    kind: RuntimeKind::Fn,
    targets: DISPLAY_TS,
};
/// `lane_launch.register`: TypeScript Node worker kernel body registration.
pub const LANE_LAUNCH_REGISTER: RuntimeItem = RuntimeItem {
    ns: Namespace::LaneLaunch,
    name: "register",
    kind: RuntimeKind::Fn,
    targets: DISPLAY_TS,
};
/// `lane_launch.runNode`: TypeScript Node `worker_threads` + `SharedArrayBuffer` lane executor.
pub const LANE_LAUNCH_RUN_NODE: RuntimeItem = RuntimeItem {
    ns: Namespace::LaneLaunch,
    name: "runNode",
    kind: RuntimeKind::Fn,
    targets: DISPLAY_TS,
};
/// `lane_launch.runWorker`: TypeScript Node worker entry loop.
pub const LANE_LAUNCH_RUN_WORKER: RuntimeItem = RuntimeItem {
    ns: Namespace::LaneLaunch,
    name: "runWorker",
    kind: RuntimeKind::Fn,
    targets: DISPLAY_TS,
};
/// `lane_launch.moduleSpec`: TypeScript module URL/path resolver for `worker_threads`.
pub const LANE_LAUNCH_MODULE_SPEC: RuntimeItem = RuntimeItem {
    ns: Namespace::LaneLaunch,
    name: "moduleSpec",
    kind: RuntimeKind::Fn,
    targets: DISPLAY_TS,
};

/// `routes.table`: TypeScript route registry accessor entry.
pub const ROUTES_TABLE: RuntimeItem = RuntimeItem {
    ns: Namespace::Routes,
    name: "table",
    kind: RuntimeKind::Fn,
    targets: &[Target::HirTypeScript],
};
/// `routes.Handler`: TypeScript route handler type.
pub const ROUTES_HANDLER: RuntimeItem = RuntimeItem {
    ns: Namespace::Routes,
    name: "Handler",
    kind: RuntimeKind::Type,
    targets: &[Target::HirTypeScript],
};
/// `routes.Registry`: TypeScript route registry type.
pub const ROUTES_REGISTRY: RuntimeItem = RuntimeItem {
    ns: Namespace::Routes,
    name: "Registry",
    kind: RuntimeKind::Type,
    targets: &[Target::HirTypeScript],
};

/// Catalog slice consumed by namespace reservation and helper-identity checks.
///
/// Entries combine named constants above with inline TypeScript modulus rows. Declaration order
/// is preserved, not sorted; filter `RuntimeItem::targets` when asking about catalog coverage.
/// The slice is not a runtime export/signature manifest and neither spelling API requires
/// membership in it. Keep canonical IDs and target spellings distinct when checking collisions.
pub const TABLE: &[RuntimeItem] = &[
    LANE_LAUNCH_RUN,
    LANE_LAUNCH_PUBLISH,
    LANE_LAUNCH_REGISTER,
    LANE_LAUNCH_RUN_NODE,
    LANE_LAUNCH_RUN_WORKER,
    LANE_LAUNCH_MODULE_SPEC,
    ROUTES_TABLE,
    ROUTES_HANDLER,
    ROUTES_REGISTRY,
    modulus_ts_row("add_u8"),
    modulus_ts_row("sub_u8"),
    modulus_ts_row("mul_u8"),
    modulus_ts_row("and_u8"),
    modulus_ts_row("or_u8"),
    modulus_ts_row("xor_u8"),
    modulus_ts_row("neg_u8"),
    modulus_ts_row("bit_not_u8"),
    modulus_ts_row("div_u8"),
    modulus_ts_row("mod_u8"),
    modulus_ts_row("shl_u8"),
    modulus_ts_row("shr_u8"),
    modulus_ts_row("add_u16"),
    modulus_ts_row("sub_u16"),
    modulus_ts_row("mul_u16"),
    modulus_ts_row("and_u16"),
    modulus_ts_row("or_u16"),
    modulus_ts_row("xor_u16"),
    modulus_ts_row("neg_u16"),
    modulus_ts_row("bit_not_u16"),
    modulus_ts_row("div_u16"),
    modulus_ts_row("mod_u16"),
    modulus_ts_row("shl_u16"),
    modulus_ts_row("shr_u16"),
    modulus_ts_row("add_u32"),
    modulus_ts_row("sub_u32"),
    modulus_ts_row("mul_u32"),
    modulus_ts_row("and_u32"),
    modulus_ts_row("or_u32"),
    modulus_ts_row("xor_u32"),
    modulus_ts_row("neg_u32"),
    modulus_ts_row("bit_not_u32"),
    modulus_ts_row("div_u32"),
    modulus_ts_row("mod_u32"),
    modulus_ts_row("shl_u32"),
    modulus_ts_row("shr_u32"),
    modulus_ts_row("add_u64"),
    modulus_ts_row("sub_u64"),
    modulus_ts_row("mul_u64"),
    modulus_ts_row("and_u64"),
    modulus_ts_row("or_u64"),
    modulus_ts_row("xor_u64"),
    modulus_ts_row("neg_u64"),
    modulus_ts_row("bit_not_u64"),
    modulus_ts_row("div_u64"),
    modulus_ts_row("mod_u64"),
    modulus_ts_row("shl_u64"),
    modulus_ts_row("shr_u64"),
    modulus_ts_row("add_i8"),
    modulus_ts_row("sub_i8"),
    modulus_ts_row("mul_i8"),
    modulus_ts_row("and_i8"),
    modulus_ts_row("or_i8"),
    modulus_ts_row("xor_i8"),
    modulus_ts_row("neg_i8"),
    modulus_ts_row("bit_not_i8"),
    modulus_ts_row("div_i8"),
    modulus_ts_row("mod_i8"),
    modulus_ts_row("shl_i8"),
    modulus_ts_row("shr_i8"),
    modulus_ts_row("add_i16"),
    modulus_ts_row("sub_i16"),
    modulus_ts_row("mul_i16"),
    modulus_ts_row("and_i16"),
    modulus_ts_row("or_i16"),
    modulus_ts_row("xor_i16"),
    modulus_ts_row("neg_i16"),
    modulus_ts_row("bit_not_i16"),
    modulus_ts_row("div_i16"),
    modulus_ts_row("mod_i16"),
    modulus_ts_row("shl_i16"),
    modulus_ts_row("shr_i16"),
    modulus_ts_row("add_i32"),
    modulus_ts_row("sub_i32"),
    modulus_ts_row("mul_i32"),
    modulus_ts_row("and_i32"),
    modulus_ts_row("or_i32"),
    modulus_ts_row("xor_i32"),
    modulus_ts_row("neg_i32"),
    modulus_ts_row("bit_not_i32"),
    modulus_ts_row("div_i32"),
    modulus_ts_row("mod_i32"),
    modulus_ts_row("shl_i32"),
    modulus_ts_row("shr_i32"),
    modulus_ts_row("add_i64"),
    modulus_ts_row("sub_i64"),
    modulus_ts_row("mul_i64"),
    modulus_ts_row("and_i64"),
    modulus_ts_row("or_i64"),
    modulus_ts_row("xor_i64"),
    modulus_ts_row("neg_i64"),
    modulus_ts_row("bit_not_i64"),
    modulus_ts_row("div_i64"),
    modulus_ts_row("mod_i64"),
    modulus_ts_row("shl_i64"),
    modulus_ts_row("shr_i64"),
    // The checked word stores: an exact total landing in a 64-bit word slot
    // traps past the word's range instead of wrapping (the summa seam).
    modulus_ts_row("store_u64"),
    modulus_ts_row("store_i64"),
    DEC_CARRIER,
    DEC_ADD,
    DEC_CMP,
    DEC_DIV,
    DEC_F64,
    DEC_FLOAT_CMP,
    DEC_FMT,
    DEC_FMT_LIST,
    DEC_FMT_OPTION,
    DEC_FMT_OPTION_WITH,
    DEC_INT,
    DEC_MUL,
    DEC_NEG,
    DEC_OF,
    DEC_PARSE,
    DEC_REM,
    DEC_RHE,
    DEC_ROUND,
    DEC_SQRT,
    DEC_STORE,
    DEC_SUB,
    DEC_TO_INT,
    DEC_TRY_PARSE,
    DEC_TRY_STORE,
    DISPLAY_BIVALENS,
    DISPLAY_BIVALENS_WITH,
    DISPLAY_DISPLAY_TOKENS,
    DISPLAY_FRACTUS,
    DISPLAY_LIST,
    DISPLAY_MAP,
    DISPLAY_NUMERUS,
    DISPLAY_OPTION,
    DISPLAY_OPTION_BIVALENS,
    DISPLAY_OPTION_BIVALENS_WITH,
    DISPLAY_OPTION_FRACTUS,
    DISPLAY_OPTION_FRACTUS_WITH,
    DISPLAY_OPTION_VACUUM,
    DISPLAY_OPTION_VACUUM_WITH,
    DISPLAY_OPTION_WITH,
    DISPLAY_SPARSA,
    DISPLAY_TAGGED_VALOR,
    DISPLAY_TENSOR,
    DISPLAY_TEXT_PAYLOAD,
    DISPLAY_VALOR,
    DISPLAY_VALOR_WITH,
    DISPLAY_VALUE,
    DISPLAY_VERUM,
    EXACT_ADD,
    EXACT_ADD_WIDE,
    EXACT_APPROX_INT,
    EXACT_APPROX_F32,
    EXACT_APPROX_F64,
    EXACT_CMP_INT_FLOAT,
    EXACT_CMP_FLOAT_INT,
    EXACT_CMP_SCALED_FLOAT,
    EXACT_DIV,
    EXACT_REM_WIDE,
    EXACT_SHL_WIDE,
    EXACT_DIV_M,
    EXACT_DIV_WORD,
    EXACT_FLOOR_DIV_NATIVE,
    EXACT_FLOOR_REM_NATIVE,
    EXACT_MOD_M,
    EXACT_FIT,
    EXACT_INT,
    EXACT_MUL,
    EXACT_MUL_REM,
    EXACT_MUL_WIDE,
    EXACT_POW,
    EXACT_POW_WIDE,
    EXACT_PRODUCT_WIDE,
    EXACT_REM,
    EXACT_REM_WORD,
    EXACT_SHL,
    EXACT_SHR,
    EXACT_STORE,
    EXACT_X,
    EXACT_MK,
    EXACT_I,
    EXACT_U,
    EXACT_NEG,
    EXACT_ADD_S,
    EXACT_MOD,
    EXACT_W,
    EXACT_FROM_W,
    EXACT_AND,
    EXACT_OR,
    EXACT_XOR,
    EXACT_NOT,
    EXACT_ABS,
    EXACT_CMP,
    EXACT_APPROX,
    EXACT_CMP_F,
    EXACT_LT_F,
    EXACT_LE_F,
    EXACT_GT_F,
    EXACT_GE_F,
    EXACT_EQ_F,
    EXACT_STR,
    EXACT_TRAP,
    EXACT_TRAP_ADD_I64,
    EXACT_FLOAT,
    EXACT_FITS_I,
    EXACT_FITS_U,
    EXACT_WRAP,
    EXACT_CLAMP_I,
    EXACT_CLAMP_U,
    EXACT_RANGED,
    EXACT_RANGED_BIG,
    EXACT_STORE_INFERRED,
    EXACT_SUB,
    EXACT_SUB_WIDE,
    EXACT_CHK,
    FLOAT_POWER,
    FLOAT_ATAN2,
    FLOAT_HYPOT,
    EXACT_CHK_LITERAL,
    EXACT_HI,
    EXACT_LO,
    EXACT_JOIN,
    EXACT_FLOAT_REM,
    EXACT_TRUE_DIV,
    EXACT_TRUE_DIV_F32,
    EXACT_CLAMP,
    INF_Z,
    INF_I,
    INF_U,
    INF_S,
    INF_SIGN,
    INF_ADD,
    INF_SUB,
    INF_MUL,
    INF_NEG,
    INF_ABS,
    INF_NOT,
    INF_AND,
    INF_OR,
    INF_XOR,
    INF_DIV,
    INF_MOD,
    INF_SHL,
    INF_SHR,
    INF_POW,
    INF_SUM,
    INF_SIGNUM,
    INF_MAX,
    INF_MIN,
    INF_LIST_EQ,
    INF_CMP,
    INF_LT_F,
    INF_LE_F,
    INF_GT_F,
    INF_GE_F,
    INF_EQ_F,
    INF_APPROX,
    INF_F64,
    INF_F32,
    INF_FROM_F,
    INF_PARSE,
    INF_STR,
    INF_FROM_VALOR,
    INF_FROM_BYTES,
    INF_TO_BYTES,
    INF_PACK,
    INF_CHECK_WIDTH,
    INF_FITS_I,
    INF_FITS_U,
    INF_STORE_I,
    INF_STORE_U,
    INF_WRAP,
    INF_CLAMP_I,
    INF_CLAMP_U,
    INF_TO_DEC,
    INF_KEY,
    INF_FROM_KEY,
    INF_PART,
    INF_BIG,
    INF_CMP_DEC,
    INF_CMP_FLOAT,
    INF_NARROW,
    INF_REM,
    INF_STORE,
    INF_TRUE_DIV,
    GEN_GEN,
    GEN_YIELD,
    GEN_ASYNC_CURSOR,
    GEN_ASYNC_CURSOR_SHARED,
    GEN_BLOCK_ON,
    GEN_BLOCK_ON_TOKIO,
    GEN_SEND_OR_DROP,
    FLOAT_SINCOS,
    FLOAT_SINCOS_F16,
    FLOAT_SINCOS_BF16,
    FLOAT_F16_BITS_TO_F32,
    FLOAT_BF16_BITS_TO_F32,
    FLOAT_F32_TO_F16_BITS,
    FLOAT_F32_TO_BF16_BITS,
    FLOAT_F64_TO_F16_BITS,
    FLOAT_F64_TO_BF16_BITS,
    FLOAT_INT_TO_F16_BITS,
    FLOAT_INT_TO_BF16_BITS,
    TRAP_TRAP,
    TRAP_FAIL,
    TRAP_ABORT,
    TRAP_FAIL_RESULT,
    TRAP_EXIT_ON_TRAP,
    TRAP_RAISE,
    TRAP_SOME,
    TRAP_OK,
    TRAP_OK_STATIC,
    TRAP_REQUIRE,
    TRAP_UNREACHABLE,
    INF_TO_NUMBER,
    INF_CLAMP,
    FORMAT_FMT,
    FORMAT_SPEC,
    FORMAT_DECIMAL,
    FORMAT_FLOAT,
    FORMAT_INSTANS,
    FORMAT_INT,
    FORMAT_MAGNUS,
    FORMAT_MAGNUS_SCI,
    FORMAT_PAD,
    FORMAT_SCI,
    FORMAT_SIGNED,
    FORMAT_TEXT,
    JSON_VALUE,
    JSON_PARSE,
    JSON_STRINGIFY,
    JSON_PARSE_BIG_INT,
    JSON_STRINGIFY_BIG_INT,
    VALOR_BOX,
    VALOR_PAYLOAD,
    VALOR_IS,
    VALOR_IS_INTEGER,
    VARIANT_VALUE,
    TUPLE_MAP,
    ATOMIC_ATOMIC,
    TENSOR_TENSOR,
    MATRIX_MATRIX,
    MATRIX_NEW,
    MATRIX_FROM_LIST,
    MATRIX_INDEX,
    MATRIX_INDEX_VALUE,
    MATRIX_INDEX_RANGE,
    MATRIX_SELECT,
    MATRIX_ELEMENT_COUNT,
    VECTOR_NORMALIZE,
    VECTOR_NORM,
    TENSOR_ELEMENT_COUNT,
    TENSOR_SHAPE_MATCHES_BYTE_COUNT,
    TENSOR_TO_SPARSA,
    TENSOR_EDGE_CLAMP,
    TENSOR_EDGE_REFLECT,
    TENSOR_EDGE_WRAP,
    TENSOR_DISLOCO,
    TENSOR_DISLOCO_PTR,
    TENSOR_LIMES,
    TENSOR_LIMES_PTR,
    TENSOR_COALESCE_OPTIONAL,
    TENSOR_COALESCE_OPTIONAL_TENSOR,
    TENSOR_COALESCE_OPTIONAL_PTR,
    TENSOR_COALESCE_OPTIONAL_PTR_TENSOR,
    VECTOR_VECTOR,
    VECTOR_FROM_LIST,
    SPARSA_SPARSA,
    SPARSA_NEW,
    ORDER_ORDER,
    ORDER_COMPARE,
    ORDER_FLOAT_LESS,
    ORDER_EQUAL,
    ORDER_TEXT_COMPARE,
    DUP_DUPLICATE,
    INTERVALLUM_INTERVALLUM,
    INTERVALLUM_VALUE,
    TUPLE_GENUS_KEY,
    TUPLE_KEY,
    TUPLE_PARTS,
    INSTANS_PARSE,
    VALOR_STRUCT,
    VALOR_NUMERUS,
    SERMO_SERMO,
    SERMO_MEUS,
    SERMO_TUUS,
    SERMO_SCRINIUM,
    SERMO_STATUS,
    SERMO_REQUEST,
    SERMO_ITEM,
    SERMO_BYTE,
    SERMO_BULK,
    SERMO_DONE,
    SERMO_ERROR,
    SERMO_CANCEL,
    SERMO_CONVERSATION,
    SERMO_CONV_ITEM,
    SERMO_OPEN,
    SERMO_SET_OPENER,
    SERMO_DISPATCH,
    SERMO_INSTALL_ROUTES,
    SERMO_AS_MEUS,
    SERMO_AS_TUUS,
    SERMO_READ_TEXT,
    SERMO_READ_TEXT_RESULT,
    SERMO_FAULT_RECORD,
    SERMO_READ_NUMERUS,
    SERMO_DRAIN,
    SERMO_READ_VALUE,
    SERMO_READ_VALUE_RESULT,
    SERMO_READ_BOOL,
    SERMO_READ_BOOL_RESULT,
    SERMO_READ_FLOAT,
    SERMO_READ_FLOAT_RESULT,
    SERMO_READ_BYTES,
    SERMO_READ_BYTES_RESULT,
    SERMO_READ_STRINGS,
    SERMO_READ_STRINGS_RESULT,
    SERMO_READ_AS,
    SERMO_READ_AS_RESULT,
    SERMO_DRAIN_RESULT,
    SERMO_READ_ALL,
    SERMO_READ_LINE,
    TRAP_TEXT_WINDOW,
    TEXT_SPLIT,
    TEXT_UPPER,
    TEXT_LOWER,
    TEXT_PARSE_FLOAT,
    TEXT_FLOAT,
    REGEX_MATCHES,
    REGEX_FIND,
    REGEX_FIND_ALL,
    REGEX_SPLIT,
    REGEX_REPLACE,
    REGEX_REPLACE_WITH,
    REGEX_ESCAPE,
    REGEX_MATCH_TEXT,
    REGEX_MATCH_START,
    REGEX_MATCH_END,
    REGEX_MATCH_GROUP,
    REGEX_MATCH_NAMED,
    REGEX_REGEX,
    REGEX_MATCH,
    REGEX_NEW,
    REGEX_REPLACE_EACH,
    REGEX_ERROR,
    REGEX_COMPILE,
    REGEX_COMPILE_OR_TRAP,
    REGEX_LITERAL_OR_TRAP,
];

/// Build a TypeScript word-ring operation row, not a width-policy store.
///
/// Ring arithmetic already names a width in the helper ID; it is not the boundary where an
/// unstored integer enters a bounded destination, so spelling needs no `HirStoreSite`.
const fn modulus_ts_row(name: &'static str) -> RuntimeItem {
    RuntimeItem {
        ns: Namespace::Modulus,
        name,
        kind: RuntimeKind::Fn,
        targets: &[Target::HirTypeScript],
    }
}

/// Logical helper family used to derive paths, reservation names and imports.
///
/// Namespace identity is target-independent, not proof that a runtime exports any member.
/// Declaration order is used by [`Self::ALL`]; `Ord` instead compares [`Self::as_str`] so sets
/// iterate alphabetically. Rust type paths can omit this namespace, unlike function paths.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Namespace {
    /// Exact integer intermediates and bounded-slot stores.
    Exact,
    /// Decimal arithmetic and stored-carrier conversions.
    Dec,
    /// Unbounded integers and their representation conversions.
    Inf,
    /// Format-operator rendering and layout specifications.
    Format,
    /// Width-specific word-ring arithmetic, distinct from store policies.
    Modulus,
    /// Value display and locale token carriers.
    Display,
    /// Comparison, equality and sorting helpers.
    Order,
    /// Dense tensor carriers and free functions.
    Tensor,
    /// Sparse tensor carriers and constructors.
    Sparsa,
    /// Vector carriers and free functions.
    Vector,
    /// Matrix carriers.
    Matrix,
    /// Interval carriers and construction.
    Intervallum,
    /// Deterministic chunk-semantics lane execution and write publication.
    LaneLaunch,
    /// Time-value parsing and representation.
    Instans,
    /// Compiled patterns, match carriers and regex operations.
    Regex,
    /// JSON carriers, parsing and serialization.
    Json,
    /// Dynamic-value boxing, classification and decoding.
    Valor,
    /// Tuple carriers and comparable composite keys.
    Tuple,
    /// Atomic carriers.
    Atomic,
    /// Value duplication at copy boundaries.
    Dup,
    /// Result-family identities; this namespace currently has no row in `TABLE`.
    Result,
    /// Variant-value helpers.
    Variant,
    /// Conversation handles, frames, directional views and materialization.
    Sermo,
    /// Route handlers and registry access.
    Routes,
    /// Generator carriers and executor helpers; Rust uses the raw module segment `r#gen`.
    Gen,
    /// Float bit-representation conversions.
    Float,
    /// Failure helpers and trap-kind carriers.
    Trap,
    /// Text transformations and numeric rendering/parsing.
    Text,
}

impl Namespace {
    /// Every logical namespace in declaration order, including families with no catalog rows.
    /// This order is not alphabetical and does not imply target availability.
    pub const ALL: [Namespace; 28] = [
        Namespace::Exact,
        Namespace::Dec,
        Namespace::Inf,
        Namespace::Format,
        Namespace::Modulus,
        Namespace::Display,
        Namespace::Order,
        Namespace::Tensor,
        Namespace::Sparsa,
        Namespace::Vector,
        Namespace::Matrix,
        Namespace::Intervallum,
        Namespace::LaneLaunch,
        Namespace::Instans,
        Namespace::Regex,
        Namespace::Json,
        Namespace::Valor,
        Namespace::Tuple,
        Namespace::Atomic,
        Namespace::Dup,
        Namespace::Result,
        Namespace::Variant,
        Namespace::Sermo,
        Namespace::Routes,
        Namespace::Gen,
        Namespace::Float,
        Namespace::Trap,
        Namespace::Text,
    ];

    /// Canonical nonempty lowercase namespace ID used as the ordering key and path input.
    /// Target-specific casing and raw Rust identifiers are applied later by the spelling rule.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Namespace::Exact => "exact",
            Namespace::Dec => "dec",
            Namespace::Inf => "inf",
            Namespace::Format => "format",
            Namespace::Modulus => "modulus",
            Namespace::Display => "display",
            Namespace::Order => "order",
            Namespace::Tensor => "tensor",
            Namespace::Sparsa => "sparsa",
            Namespace::Vector => "vector",
            Namespace::Matrix => "matrix",
            Namespace::Intervallum => "intervallum",
            Namespace::LaneLaunch => "lane_launch",
            Namespace::Instans => "instans",
            Namespace::Regex => "regex",
            Namespace::Json => "json",
            Namespace::Valor => "valor",
            Namespace::Tuple => "tuple",
            Namespace::Atomic => "atomic",
            Namespace::Dup => "dup",
            Namespace::Result => "result",
            Namespace::Variant => "variant",
            Namespace::Sermo => "sermo",
            Namespace::Routes => "routes",
            Namespace::Gen => "gen",
            Namespace::Float => "float",
            Namespace::Trap => "trap",
            Namespace::Text => "text",
        }
    }
}

impl PartialOrd for Namespace {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Namespace {
    fn cmp(&self, other: &Self) -> Ordering {
        self.as_str().cmp(other.as_str())
    }
}

/// Syntactic role of a helper row and the spelling API it may use.
///
/// This is not a function signature or effect classification: a plain function can still trap,
/// allocate, or perform runtime I/O. Only integer store-family rows require a store witness.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RuntimeKind {
    /// An ordinary helper function.
    Fn,
    /// A store-family helper (`store`, `wrap` or `clamp`): spellable only at a
    /// store site, through [`spell_store`].
    StoreFn,
    /// A runtime type; target spelling can use a different path rule than for functions.
    Type,
}

/// Static metadata for one canonical helper identity.
///
/// Public fields permit synthetic rows. Callers must provide canonical names and compatible
/// target coverage; construction does not validate either. The row carries no parameter types,
/// arity, trap policy, feature requirements or implementation body.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeItem {
    /// Logical family; combined with `name` to form the canonical `<namespace>.<name>` ID.
    pub ns: Namespace,
    /// Member ID, conventionally `lower_snake_case` for functions and `UpperCamelCase` for types.
    /// Type spelling also normalizes lowercase IDs such as `inf.part` to a capitalized name.
    /// Empty or noncanonical names are not rejected by the spelling APIs.
    pub name: &'static str,
    /// Syntactic role and whether spelling requires a store-site witness.
    pub kind: RuntimeKind,
    /// Catalog target coverage, consulted by [`reserved_names`] for namespace-based targets.
    /// Empty means no catalog target is listed. [`spell`] and [`spell_store`] do not inspect it.
    pub targets: &'static [Target],
}

/// Rejection from the spelling API before any namespace is recorded.
///
/// These errors describe API misuse or an absent target rule, not missing helper exports or
/// unavailable runtime features. They contain no source span and emit no diagnostic by themselves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpellError {
    /// A `StoreFn` row went through [`spell`]; use [`spell_store`].
    StoreOnly,
    /// A non-`StoreFn` row went through [`spell_store`]; use [`spell`].
    NotStore,
    /// The target has no spelling rule; the payload is the rejected target identity.
    NoRuntime(Target),
}

/// Return an owned source path for an ordinary function or type row.
///
/// Checks `kind` before the target rule. Does not check `item.targets`, catalog membership,
/// identifier validity or exports; callers must select a helper available in their runtime.
/// No references are recorded; use [`RuntimeRefs::spell`] when import bookkeeping is needed.
///
/// # Errors
///
/// [`SpellError::StoreOnly`] for a `StoreFn` row, [`SpellError::NoRuntime`]
/// for a target outside Rust, TypeScript, Go, Swift and Python.
pub fn spell(target: Target, item: &RuntimeItem) -> Result<String, SpellError> {
    if item.kind == RuntimeKind::StoreFn {
        return Err(SpellError::StoreOnly);
    }
    spelling(target, item)
}

/// Return an owned source path for a store-family helper with a caller-supplied witness.
///
/// The borrowed [`HirStoreSite`] is required by the API but its fields are not inspected: it
/// neither changes the spelling nor validates the store's width, policy or attachment to HIR.
/// The caller must establish a real store boundary and runtime availability. Like [`spell`],
/// this does not inspect `item.targets` or record import references; use [`RuntimeRefs::note`]
/// after successful store spelling to record the namespace when needed.
///
/// # Errors
///
/// [`SpellError::NotStore`] for a row that is not a `StoreFn`,
/// [`SpellError::NoRuntime`] for a target without a spelling rule.
pub fn spell_store(
    target: Target,
    item: &RuntimeItem,
    _site: &HirStoreSite,
) -> Result<String, SpellError> {
    if item.kind != RuntimeKind::StoreFn {
        return Err(SpellError::NotStore);
    }
    spelling(target, item)
}

/// Apply path/case conventions only, after the public entry point has checked the row kind.
/// Target coverage is intentionally separate so synthetic rows can use the same spelling rules.
fn spelling(target: Target, item: &RuntimeItem) -> Result<String, SpellError> {
    let ns = item.ns.as_str();
    let is_type = item.kind == RuntimeKind::Type;
    match target {
        // Display types are the exception to the generated crate-root type convention.
        // Keeping this in the rule avoids requiring every caller to special-case DisplayTokens.
        Target::HirRust if is_type && item.ns == Namespace::Display => {
            Ok(format!("faber::display::{}", upper_camel(item.name)))
        }
        Target::HirRust if is_type => Ok(format!("faber::{}", upper_camel(item.name))),
        Target::HirRust => Ok(format!("faber::{}::{}", rust_module(ns), item.name)),
        Target::HirTypeScript | Target::HirPython if is_type => {
            Ok(format!("{ns}.{}", upper_camel(item.name)))
        }
        Target::HirTypeScript => Ok(format!("{ns}.{}", lower_camel(item.name))),
        Target::HirGo => Ok(format!("rt.{}{}", upper_camel(ns), upper_camel(item.name))),
        Target::HirSwift if is_type => {
            Ok(format!("{}.{}", upper_camel(ns), upper_camel(item.name)))
        }
        Target::HirSwift => Ok(format!("{}.{}", upper_camel(ns), lower_camel(item.name))),
        Target::HirPython => Ok(format!("{ns}.{}", item.name)),
        _ => Err(SpellError::NoRuntime(target)),
    }
}

/// A namespace as a Rust module path segment: `gen` is a reserved keyword of the
/// 2024 edition, so the crate's module is `r#gen` and the path spells it raw.
fn rust_module(ns: &str) -> String {
    match ns {
        "gen" => format!("r#{ns}"),
        _ => ns.to_owned(),
    }
}

/// The names a user binding must not take in `target`'s generated source,
/// sorted lexicographically and without duplicates. This function does not rename bindings;
/// the caller's naming policy decides how to escape a collision.
///
/// Rust reserves the crate name `faber` and Go the package name `rt`. The
/// other targets reserve the identifier each namespace is spelled by (the
/// lower-case namespace in TypeScript and Python, the `UpperCamel` enum name in
/// Swift) for every namespace that has a row carried by `target` in the supplied slice.
/// Empty slices still reserve `faber` for Rust and `rt` for Go. Other targets with no spelling
/// rule return an empty vector; this is not an availability error or a target keyword list.
#[must_use]
pub fn reserved_names(target: Target, items: &[RuntimeItem]) -> Vec<String> {
    let namespaces = || {
        items
            .iter()
            .filter(|item| item.targets.contains(&target))
            .map(|item| item.ns.as_str())
    };
    let names: BTreeSet<String> = match target {
        Target::HirRust => BTreeSet::from(["faber".to_owned()]),
        Target::HirGo => BTreeSet::from(["rt".to_owned()]),
        Target::HirTypeScript | Target::HirPython => namespaces().map(str::to_owned).collect(),
        Target::HirSwift => namespaces().map(upper_camel).collect(),
        _ => BTreeSet::new(),
    };
    names.into_iter().collect()
}

/// Per-emission set of referenced namespaces used to assemble imports.
///
/// Shared-reference methods mutate an internal `RefCell`; there is no global cache or reset.
/// Start a fresh recorder for each output whose imports should be independent. This set has no
/// target tag or availability validation, so callers must not mix unrelated emission contexts.
#[derive(Debug, Default)]
pub struct RuntimeRefs {
    // Namespace ordering is lexical, independent of enum discriminants and declaration order.
    used: RefCell<BTreeSet<Namespace>>,
}

impl RuntimeRefs {
    /// Create an empty recorder, equivalent to `Default`; no runtime imports are initially needed.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a namespace idempotently without checking target coverage or spelling any helper.
    /// Use this after successful [`spell_store`] or for other caller-managed namespace references.
    pub fn note(&self, ns: Namespace) {
        self.used.borrow_mut().insert(ns);
    }

    /// Spell a non-store helper and, only on success, record its namespace.
    ///
    /// Inherits [`crate::runtime_api::spell`]'s caller obligations, including runtime coverage
    /// checks.
    /// Existing entries are preserved and repeated successful calls add no duplicates.
    ///
    /// # Errors
    ///
    /// The errors of [`crate::runtime_api::spell`]; nothing is recorded on an error.
    pub fn spell(&self, target: Target, item: &RuntimeItem) -> Result<String, SpellError> {
        let spelled = spell(target, item)?;
        self.note(item.ns);
        Ok(spelled)
    }

    /// Return an owned snapshot of recorded namespaces, sorted by canonical spelling, each once.
    /// Empty means nothing has been noted; taking this snapshot does not drain the recorder.
    #[must_use]
    pub fn used(&self) -> Vec<Namespace> {
        self.used.borrow().iter().copied().collect()
    }
}

/// The Go import the recorded references need: [`GO_RUNTIME_IMPORT`] when any
/// namespace was recorded, otherwise `None`.
///
/// Returns only a borrowed path, not an `import` declaration. No target tag or namespace exports
/// are checked: callers must use a recorder for the Go output they are assembling.
#[must_use]
pub fn go_imports(refs: &RuntimeRefs) -> Option<&'static str> {
    if refs.used.borrow().is_empty() {
        None
    } else {
        Some(GO_RUNTIME_IMPORT)
    }
}

/// The TypeScript import the recorded references need: one named import of
/// every recorded namespace from [`TS_RUNTIME_IMPORT`], sorted by spelling, or
/// `None` when nothing was recorded. The owned declaration includes a semicolon but no newline.
///
/// Does not filter by target coverage: use a recorder containing only namespaces valid for this
/// TypeScript output. This constructs text; it does not load or resolve the named package.
#[must_use]
pub fn ts_imports(refs: &RuntimeRefs) -> Option<String> {
    let used = refs.used();
    if used.is_empty() {
        return None;
    }
    let names: Vec<&str> = used.iter().map(|ns| ns.as_str()).collect();
    Some(format!(
        "import {{ {} }} from \"{TS_RUNTIME_IMPORT}\";",
        names.join(", ")
    ))
}

/// Join underscore-separated segments after capitalizing each initial character.
/// Existing internal capitals are retained, preserving multiword type names such as `TupleMap`.
/// Empty input or empty segments add no characters; this is not identifier validation.
fn upper_camel(name: &str) -> String {
    name.split('_').map(capitalize).collect()
}

/// Lowercase the first segment's initial character and capitalize subsequent segment initials.
/// Empty segments add nothing; internal capitals are retained rather than acronym-normalized.
fn lower_camel(name: &str) -> String {
    let mut segments = name.split('_');
    let mut out = String::new();
    if let Some(first) = segments.next() {
        let mut chars = first.chars();
        if let Some(head) = chars.next() {
            out.extend(head.to_lowercase());
            out.push_str(chars.as_str());
        }
    }
    out.extend(segments.map(capitalize));
    out
}

/// Uppercase the first Unicode character, retaining the remainder; empty input stays empty.
/// Unicode case expansion is allowed, though canonical catalog identifiers are ASCII.
fn capitalize(segment: &str) -> String {
    let mut chars = segment.chars();
    match chars.next() {
        Some(head) => head.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

#[cfg(test)]
#[path = "runtime_api_test.rs"]
mod tests;
