//! Integer range-loop and Cartesian range-product statement emission for C.
//!
//! `stmt.rs` supplies analyzed `Intervallum` expressions, binder definition/symbol pairs, and a
//! body from the same HIR/name/type context. This module appends scoped C statements to `out`,
//! installs integer binder locals, and updates indentation, loop depth, temporaries, and runtime
//! requirements. Range membership expressions belong to `expr.rs`, not this loop path.
//!
//! Bounds are held once before any loop, axis by axis: start, end, then written stride. Each
//! written stride is checked before preparing the next axis, even if the eventual nest is empty.
//! Direction follows the bounds (`start <= end` ascends); a written stride is a positive magnitude,
//! with zero/negative values aborting in generated code. The default stride is one. The first
//! axis is outermost, so ordinary C break/continue target the innermost axis, not the entire nest.
//!
//! Counters use exact `faber_i128` arithmetic unless their bounds and step prove a native walk.
//! Constant bounds and constant offsets of an enclosing immutable range binder retain a direct
//! step only when the post-body update stays in range; other fully narrow inputs use a checked
//! update that suppresses terminal overflow. An implied zero start (`exclusive n` / `inclusive n`)
//! always ascends, so a negative end holds no members; explicit two-bound walks keep the bounds'
//! direction. Each visible
//! binder is an `int64_t` value refreshed at the top of its iteration, separately from the counter;
//! changing a mutable binder does not change the walk. Entry locals and IDs must already agree
//! with the name catalog. On success indentation and loop depth are restored; binder entries
//! remain in the emitter's local map for their HIR identities.
//!
//! Invalid range shapes, noninteger bounds, and missing binder metadata return `CodegenError`.
//! Failure can leave partial text/state: the caller must abandon emission, not reuse it as output.
//! No files or processes are touched. Bounds/store/overflow checks run later in generated C via
//! `runtime/c/faber.h`; `lib.rs` owns final output assembly and runtime-header selection.

use crate::Emitter;
use crate::Local;
use crate::error::{not_yet, unsupported};
use crate::expr::Value;
use crate::helpers::Helper;
use crate::ty::{Ty, classify};
use radix_codegen_shared::CodegenError;
use radix_codegen_shared::names::prefixed_binding_name;
use radix_hir::{
    DefId, HirBinOp, HirBlock, HirExpression, HirExpressionKind, HirLiteral, HirRangeKind, HirUnOp,
};
use radix_lexer::Symbol;

/// Facts about one emitted bound, whose value is held in a `const faber_i128` temporary.
/// Used separately for safe binder casts and the narrower counter proof; neither fact is a
/// substitute for the generated bound expression.
struct RangeBound {
    /// The bound's read form is `int64_t`, so it is known to fit the visible integer binder.
    fits: bool,
    /// Folded integer value, or `None` when emission has no constant fact for the expression.
    constant: Option<i128>,
    /// Conservative value interval when the expression is constant, an immutable
    /// range binder, or a constant offset of one; `None` with no such proof.
    interval: Option<(i128, i128)>,
}

/// Whether a range visits its far bound.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Boundary {
    Exclusive,
    Inclusive,
}

impl Boundary {
    fn inclusive(self) -> bool {
        self == Self::Inclusive
    }
}

/// Integer representation used for the induction variable and range bounds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Carrier {
    Exact,
    Magnus,
}

/// One prepared loop axis, referring to bound/stride temporaries emitted before the nest.
/// A missing narrow proof selects checked exact arithmetic rather than assuming a safe C step.
pub(crate) struct Axis {
    /// Private induction-variable expression, distinct from the user-visible binder.
    counter: String,
    /// Declaration in ordinary mode or frame-cell expression in a generator.
    counter_init: String,
    /// Temporary holding the first value.
    start: String,
    /// Temporary holding the far bound; `inclusive` decides whether it is visited.
    end: String,
    /// Runtime direction flag, or an empty string when `narrow` fixes direction at emit time.
    up: String,
    /// Runtime completion flag for a checked walk, empty when `narrow` makes it needless.
    done: String,
    /// The stride magnitude: a variable for a written step, `1` otherwise.
    step: String,
    /// Include the far bound when true; otherwise stop before it in either direction.
    boundary: Boundary,
    /// Both bounds have an `int64_t` read form, so condition-satisfying counter values fit the
    /// visible binder. This does not prove the post-body update fits; `narrow` carries that
    /// stronger proof. It is safe to cast only inside the loop body, after the condition.
    fits: bool,
    /// Every bound and the stride have `int64_t` read forms. A checked native update suppresses
    /// terminal overflow; axes without this complete proof retain the exact counter.
    native: bool,
    /// Compile-time proof of an `int64_t` walk, including its final post-body step.
    /// `Some(true)` means ascending, `Some(false)` descending, and `None` requires runtime
    /// direction selection; it does not mean the axis is invalid.
    narrow: Option<bool>,
    /// Conservative value interval for the visible binder, when provable. Only an
    /// immutable binder records this for enclosing nested ranges.
    binder_bounds: Option<(i128, i128)>,
    /// The bounds and binder use the arbitrary-precision Magnus carrier.
    carrier: Carrier,
    /// Runtime far-bound flag read from a stored range value. When set, the loop
    /// condition uses inclusive-style bounds and the advance helper receives this
    /// expression, so the stored struct's tag decides the endpoint at run time.
    inclusive_expr: Option<String>,
    /// A literal implied range whose held bounds prove it holds no member. An
    /// aligned walk over such a head visits nothing, so an unequal companion
    /// length is not a mismatch there.
    empty_implied: bool,
}

impl Axis {
    /// Length and indexed members use exact arithmetic over the held, capped bounds.
    /// Magnus axes cannot use the fixed-width lockstep index.
    pub(crate) fn lockstep_length(&self) -> Result<String, CodegenError> {
        if self.carrier == Carrier::Magnus {
            return Err(not_yet("magnus range lockstep"));
        }
        let up = self
            .narrow
            .map_or_else(|| self.up.clone(), |up| up.to_string());
        let inclusive = self
            .inclusive_expr
            .clone()
            .unwrap_or_else(|| u8::from(self.boundary.inclusive()).to_string());
        let distance = format!(
            "({up} ? (faber_i128){end} - (faber_i128){start} : (faber_i128){start} - (faber_i128){end})",
            start = self.start,
            end = self.end
        );
        Ok(format!(
            "(({up} ? {start} <= {end} : {start} >= {end}) && ({inclusive} || {start} != {end}) ? ({distance} - !({inclusive})) / ({step}) + 1 : 0)",
            start = self.start,
            end = self.end,
            step = self.step
        ))
    }

    pub(crate) fn lockstep_counter(&self, index: &str) -> String {
        let up = self
            .narrow
            .map_or_else(|| self.up.clone(), |up| up.to_string());
        format!(
            "{} = ({up} ? {} + {index} * ({}) : {} - {index} * ({}));",
            self.counter_init, self.start, self.step, self.start, self.step
        )
    }

    /// Form an opening C `for` header using only this axis's already-held inputs.
    /// `narrow` permits an ordinary signed update. `native` uses the checked 64-bit advance;
    /// otherwise the update stays exact. The caller emits the body/brace.
    fn head(&self) -> String {
        let runtime_inclusive = self.inclusive_expr.is_some();
        let (below, above) = if self.boundary.inclusive() || runtime_inclusive {
            ("<=", ">=")
        } else {
            ("<", ">")
        };
        let inclusive_flag = match &self.inclusive_expr {
            Some(expr) => expr.clone(),
            None => u8::from(self.boundary.inclusive()).to_string(),
        };
        if self.carrier == Carrier::Magnus {
            return format!(
                "for ({counter_init} = {start}; {up} ? \
                 faber_magnus_cmp({counter}, {end}) {below} 0 : \
                 faber_magnus_cmp({counter}, {end}) {above} 0; {counter} = \
                 {up} ? faber_magnus_add(faber_a, {counter}, {step}) : \
                 faber_magnus_sub(faber_a, {counter}, {step})) {{",
                counter = self.counter,
                counter_init = self.counter_init,
                start = self.start,
                end = self.end,
                up = self.up,
                step = self.step,
            );
        }
        let Self {
            counter,
            counter_init,
            start,
            end,
            up,
            done,
            step,
            ..
        } = self;
        if let Some(rising) = self.narrow {
            let (test, stride) = if rising { (below, "+=") } else { (above, "-=") };
            let stride = if step == "1" {
                format!("{stride} {step}")
            } else {
                format!("{stride} (int64_t){step}")
            };
            return format!(
                "for ({counter_init} = (int64_t){start}; {counter} {test} (int64_t){end}; {counter} {stride}) {{"
            );
        }
        let done = done.as_str();
        if self.native {
            return format!(
                "for ({counter_init} = (int64_t){start}; !{done} && ({up} ? {counter} {below} (int64_t){end} : {counter} {above} (int64_t){end}); {counter} = faber_range_advance_i64({counter}, (int64_t){end}, (int64_t){step}, {up}, {inclusive_flag}, &{done})) {{",
            );
        }
        format!(
            "for ({counter_init} = {start}; !{done} && ({up} ? {counter} {below} {end} : {counter} {above} {end}); {counter} = faber_range_advance({counter}, {end}, {step}, {up}, {inclusive_flag}, &{done})) {{",
        )
    }
}

/// Prove a conservative `int64_t` counter walk and return its direction (true means ascending).
/// Both endpoints are closed `[lo, hi]` intervals; a positive stride is required. `None` means
/// no proof, including unknown inputs, an unresolved direction, or an overshoot that might leave
/// the range; it does not mean the range itself is invalid. Intermediate calculations use the
/// wider `i128` domain.
///
/// The C update runs before the next condition, so even the step after the last body execution
/// must fit. Bounding that step by the far boundary plus/minus the stride avoids needing an
/// exact iteration count; this may conservatively reject safe, non-divisible strides.
fn bounded_walk(
    start: Option<(i128, i128)>,
    end: Option<(i128, i128)>,
    stride: Option<i128>,
    inclusive: bool,
    force_ascending: bool,
) -> Option<bool> {
    let (start_lo, start_hi) = start?;
    let (end_lo, end_hi) = end?;
    let stride = stride?;
    if start_lo > start_hi
        || end_lo > end_hi
        || stride <= 0
        || !fits_i64(start_lo)
        || !fits_i64(start_hi)
        || !fits_i64(end_lo)
        || !fits_i64(end_hi)
        || !fits_i64(stride)
    {
        return None;
    }
    // An implied zero start only ever ascends: a negative end simply holds no
    // members, so the proved walk stays rising whatever the end's sign. Otherwise
    // the whole endpoint intervals must order one way; equality is safe in either.
    let rising = force_ascending || start_hi <= end_lo;
    let descending = !force_ascending && start_lo >= end_hi;
    if !rising && !descending {
        return None;
    }
    // Bound the last visited value by the far endpoint (or its interior neighbour for an
    // exclusive range). A stride need not land exactly there, so this is a conservative bound.
    let boundary = if inclusive {
        if rising { end_hi } else { end_lo }
    } else if rising {
        end_hi.checked_sub(1)?
    } else {
        end_lo.checked_add(1)?
    };
    let overshoot = if rising {
        boundary.checked_add(stride)?
    } else {
        boundary.checked_sub(stride)?
    };
    fits_i64(overshoot).then_some(rising)
}

fn fits_i64(value: i128) -> bool {
    i64::try_from(value).is_ok()
}

/// Conservative value interval for an immutable range binder. Endpoints are closed. An
/// exclusive far bound lies one interior neighbour inside the held end. When direction is
/// fixed, the interval is that walk's members; when the endpoint intervals straddle both
/// orders, the union of both endpoints remains a safe superset.
fn binder_interval(
    start: Option<(i128, i128)>,
    end: Option<(i128, i128)>,
    inclusive: bool,
    force_ascending: bool,
) -> Option<(i128, i128)> {
    let (start_lo, start_hi) = start?;
    let (end_lo, end_hi) = end?;
    if start_lo > start_hi || end_lo > end_hi {
        return None;
    }
    let rising = force_ascending || start_hi <= end_lo;
    let descending = !force_ascending && start_lo >= end_hi;
    if rising {
        let hi = if inclusive {
            end_hi
        } else {
            end_hi.checked_sub(1)?
        };
        (hi >= start_lo).then_some((start_lo, hi))
    } else if descending {
        let lo = if inclusive {
            end_lo
        } else {
            end_lo.checked_add(1)?
        };
        (lo <= start_hi).then_some((lo, start_hi))
    } else {
        Some((start_lo.min(end_lo), start_hi.max(end_hi)))
    }
}

fn interval_add(a: (i128, i128), b: (i128, i128)) -> Option<(i128, i128)> {
    Some((a.0.checked_add(b.0)?, a.1.checked_add(b.1)?))
}

fn interval_sub(a: (i128, i128), b: (i128, i128)) -> Option<(i128, i128)> {
    Some((a.0.checked_sub(b.1)?, a.1.checked_sub(b.0)?))
}

/// Whether a literal implied range provably holds no member. An implied zero start
/// only ascends, so a far bound at or below the start holds nothing: equal bounds
/// are empty when exclusive, and a lower far bound is empty either way. A known
/// nonpositive stride is left to the entry abort instead of being folded in.
fn implied_empty(
    start: Option<i128>,
    end: Option<i128>,
    stride: Option<i128>,
    inclusive: bool,
) -> bool {
    let (Some(start), Some(end)) = (start, end) else {
        return false;
    };
    if stride.is_some_and(|stride| stride <= 0) {
        return false;
    }
    end < start || (!inclusive && end == start)
}

impl Emitter<'_> {
    /// Emit aligned finite integer-range sources for one reduction fold or statement walk.
    /// All source expressions are held before exact lengths are known; an all-range
    /// statement walks to the shortest axis, while other mismatches trap before the body.
    /// Each range step is checked while its axis is prepared, before emptiness can skip the walk. A missing binding is used for bodyless folds; the primary
    /// value is always supplied to the callback. Companions may be ranges, lists, or integer
    /// tensors; they share one index rather than forming a Cartesian product. A statement walk
    /// (`statement`) declares list companions at their own element class, while a reduction fold
    /// keeps integer companions.
    fn range_lockstep_walk(
        &mut self,
        out: &mut String,
        sources: &[(&HirExpression, Option<(DefId, Symbol)>)],
        coordinates: &[(DefId, Symbol)],
        mutable: bool,
        statement: bool,
        body: impl FnOnce(&mut Self, &mut String, &str) -> Result<(), CodegenError>,
    ) -> Result<(), CodegenError> {
        if sources.len() < 2 {
            return Err(not_yet("range lockstep reduction without companions"));
        }
        if coordinates.len() > 1 {
            return Err(not_yet("range lockstep reduction with several coordinates"));
        }
        self.support.need(Helper::Trap);
        self.support.need(Helper::Types);
        self.support.need(Helper::Add);
        self.support.need(Helper::Sub);
        self.support.need_bool();
        let base = self.depth;
        self.line(out, "{");
        self.depth = base + 1;
        // A companion may be an aligned integer list or tensor instead of a
        // range; the walk still needs one range axis to drive the shared member
        // index, and list/tensor members are taken in flat order.
        enum Walk {
            Range(Axis),
            List { name: String, class: Ty },
            Tensor { name: String, marker: String },
        }
        let mut held = Vec::with_capacity(sources.len());
        for (source, _) in sources {
            let is_range = matches!(source.kind, HirExpressionKind::Range { .. })
                || source
                    .ty
                    .map(|ty| classify(self.type_view(), ty))
                    .transpose()?
                    == Some(Ty::Range);
            if is_range {
                let axis = self.range_axis(out, source)?;
                // Validate support before emitting the rest of the sources.
                axis.lockstep_length()?;
                held.push(Walk::Range(axis));
            } else {
                let value = self.expr(source)?;
                match value.value {
                    Value::List(elem) => {
                        let class = self.list_element_class(source.ty, elem)?;
                        if !statement && class != Ty::Int {
                            return Err(not_yet(
                                "lockstep list reduction outside integer elements",
                            ));
                        }
                        let name = format!("faber_t{}", self.temps);
                        self.temps += 1;
                        self.line(
                            out,
                            &format!(
                                "faber_list_{} *const {name} = {};",
                                self.elem_suffix(elem)?,
                                value.text
                            ),
                        );
                        held.push(Walk::List { name, class });
                    }
                    Value::Tensor(elem) => {
                        if elem.ty() != Ty::Int {
                            return Err(not_yet(
                                "lockstep tensor reduction outside integer elements",
                            ));
                        }
                        self.support.need(Helper::Tensor(elem.family()));
                        let name = format!("faber_t{}", self.temps);
                        self.temps += 1;
                        let marker = elem.marker();
                        self.line(
                            out,
                            &format!("faber_tensor_{marker} {name} = {};", value.text),
                        );
                        held.push(Walk::Tensor { name, marker });
                    }
                    _ => {
                        return Err(not_yet("lockstep source that is not a list or range"));
                    }
                }
            }
        }
        // A statically empty implied range on an all-range head walks no member:
        // the checker admits it and the MIR runner drops the walk, so an unequal
        // companion length must not reach the runtime equal-length guard. Every
        // source's bounds and written stride were still evaluated and validated
        // above, including the entry stride abort on an empty axis.
        if statement
            && held.iter().all(|walk| matches!(walk, Walk::Range(_)))
            && held
                .iter()
                .any(|walk| matches!(walk, Walk::Range(axis) if axis.empty_implied))
        {
            self.depth = base;
            self.line(out, "}");
            return Ok(());
        }
        let lengths = held
            .iter()
            .map(|walk| {
                let name = format!("faber_t{}", self.temps);
                self.temps += 1;
                let count = match walk {
                    Walk::Range(axis) => axis.lockstep_length()?,
                    Walk::List { name, .. } => format!("{name}->len"),
                    Walk::Tensor { name, marker } => {
                        format!("faber_tensor_{marker}_length({name})")
                    }
                };
                self.line(out, &format!("const faber_i128 {name} = {count};"));
                Ok(name)
            })
            .collect::<Result<Vec<_>, CodegenError>>()?;
        let all_ranges = held.iter().all(|walk| matches!(walk, Walk::Range(_)));
        let trip_count = if statement && all_ranges {
            let count = format!("faber_t{}", self.temps);
            self.temps += 1;
            self.line(out, &format!("faber_i128 {count} = {};", lengths[0]));
            for length in &lengths[1..] {
                self.line(out, &format!("if ({length} < {count}) {count} = {length};"));
            }
            count
        } else {
            for length in &lengths[1..] {
                self.line(
                    out,
                    &format!(
                        "if ({length} != {}) {{ {}; }}",
                        lengths[0],
                        crate::trap::c_abort_lit(
                            "iteration sources must have equal length",
                            radix_runtime_contract::trap::TrapKind::ProgramLogic
                        ),
                    ),
                );
            }
            lengths[0].clone()
        };
        let index = format!("faber_i{}", self.temps);
        self.temps += 1;
        self.line(
            out,
            &format!("for (faber_i128 {index} = 0; {index} < {trip_count}; {index}++) {{"),
        );
        self.depth = base + 2;
        for (walk, (_, binding)) in held.iter().zip(sources) {
            match walk {
                Walk::Range(axis) => {
                    self.line(out, &axis.lockstep_counter(&index));
                    let Some((id, name)) = binding else { continue };
                    let local = self.range_binder(out, axis, *id, *name, mutable)?;
                    self.locals.insert(*id, local);
                    if mutable {
                        self.mutable_defs.insert(*id);
                    }
                }
                Walk::List { name, class } => {
                    let Some((id, name_symbol)) = binding else {
                        continue;
                    };
                    let Some(kind) = self.names.binding_kind(*id) else {
                        return Err(unsupported(
                            "loop binding the name catalog does not classify",
                        ));
                    };
                    let raw = self.names.resolve_symbol(*name_symbol);
                    let c_name = self.scope.claim(&prefixed_binding_name(kind, raw));
                    self.need_class(*class);
                    let declaration = self.declare(*class, &c_name, mutable)?;
                    self.line(out, &format!("{declaration} = {name}->items[{index}];"));
                    self.locals.insert(
                        *id,
                        Local {
                            name: c_name,
                            ty: *class,
                            constant: None,
                        },
                    );
                    if mutable {
                        self.mutable_defs.insert(*id);
                    }
                }
                Walk::Tensor { name, marker } => {
                    let Some((id, sym)) = binding else { continue };
                    let Some(kind) = self.names.binding_kind(*id) else {
                        return Err(unsupported(
                            "loop binding the name catalog does not classify",
                        ));
                    };
                    let raw = self.names.resolve_symbol(*sym);
                    let c_name = self.scope.claim(&prefixed_binding_name(kind, raw));
                    self.need_class(Ty::Int);
                    let declaration = self.declare(Ty::Int, &c_name, mutable)?;
                    self.line(
                        out,
                        &format!("{declaration} = faber_tensor_{marker}_flat_at({name}, {index});"),
                    );
                    self.locals.insert(
                        *id,
                        Local {
                            name: c_name,
                            ty: Ty::Int,
                            constant: None,
                        },
                    );
                    if mutable {
                        self.mutable_defs.insert(*id);
                    }
                }
            }
        }
        if let Some((position, position_name)) = coordinates.first() {
            let Some(kind) = self.names.binding_kind(*position) else {
                return Err(unsupported(
                    "loop coordinate the name catalog does not classify",
                ));
            };
            let raw = self.names.resolve_symbol(*position_name);
            let c_name = self.scope.claim(&prefixed_binding_name(kind, raw));
            let declaration = self.declare(Ty::Int, &c_name, false)?;
            self.support.need(Helper::StoreI64);
            self.line(
                out,
                &format!("{declaration} = faber_store_i64({index}, \"loop coordinate\");"),
            );
            self.locals.insert(
                *position,
                Local {
                    name: c_name,
                    ty: Ty::Int,
                    constant: None,
                },
            );
        }
        // A statement walk ignores the primary member; only folds consume it.
        let value = if statement {
            String::new()
        } else {
            match &held[0] {
                Walk::List { name, .. } => format!("{name}->items[{index}]"),
                Walk::Tensor { name, marker } => {
                    format!("faber_tensor_{marker}_flat_at({name}, {index})")
                }
                Walk::Range(primary) => {
                    if primary.narrow.is_some() || primary.native {
                        primary.counter.clone()
                    } else if primary.fits {
                        format!("(int64_t){}", primary.counter)
                    } else {
                        self.support.need(Helper::StoreI64);
                        format!("faber_store_i64({}, \"range binding\")", primary.counter)
                    }
                }
            }
        };
        self.loops += 1;
        body(self, out, &value)?;
        self.loops -= 1;
        self.depth = base + 1;
        self.line(out, "}");
        self.depth = base;
        self.line(out, "}");
        Ok(())
    }

    /// Reduction counterpart of `range_loop_with_body`, adding aligned range binders when
    /// lockstep companions are present while retaining the single-axis path unchanged.
    pub(crate) fn range_reduction_with_body(
        &mut self,
        out: &mut String,
        binding: (DefId, Symbol),
        source: &HirExpression,
        lockstep: &[radix_hir::HirReductionLockstep],
        raw_binding: Option<(DefId, Symbol)>,
        prelude: &[radix_hir::HirStatement],
        filter: Option<&HirExpression>,
        coordinates: &[(DefId, Symbol)],
        mutable: bool,
        body: impl FnOnce(&mut Self, &mut String) -> Result<(), CodegenError>,
    ) -> Result<(), CodegenError> {
        if lockstep.is_empty() {
            return self.range_loop_with_body(
                out,
                raw_binding.unwrap_or(binding),
                source,
                mutable,
                |emitter, out| {
                    for statement in prelude {
                        emitter.statement(out, statement)?;
                    }
                    if let Some(filter) = filter {
                        let predicate = emitter.expr(filter)?;
                        if predicate.value != Value::Truth {
                            return Err(unsupported("reduction filter that is not boolean"));
                        }
                        emitter.line(out, &format!("if (!({})) continue;", predicate.text));
                    }
                    body(emitter, out)
                },
            );
        }
        let sources = std::iter::once((source, Some(raw_binding.unwrap_or(binding))))
            .chain(lockstep.iter().map(|extra| {
                (
                    &extra.source,
                    Some(extra.raw_binding.unwrap_or(extra.binding)),
                )
            }))
            .collect::<Vec<_>>();
        self.range_lockstep_walk(
            out,
            &sources,
            coordinates,
            mutable,
            false,
            |emitter, out, _| {
                for statement in prelude {
                    emitter.statement(out, statement)?;
                }
                if let Some(filter) = filter {
                    let predicate = emitter.expr(filter)?;
                    if predicate.value != Value::Truth {
                        return Err(unsupported("reduction filter that is not boolean"));
                    }
                    emitter.line(out, &format!("if (!({})) continue;", predicate.text));
                }
                body(emitter, out)
            },
        )
    }

    /// Reduction counterpart of `range_loop_with_value`; companions are still held and checked
    /// even though a bodyless fold consumes only the primary range's value.
    pub(crate) fn range_reduction_with_value(
        &mut self,
        out: &mut String,
        source: &HirExpression,
        lockstep: &[radix_hir::HirReductionLockstep],
        coordinates: &[(DefId, Symbol)],
        mutable: bool,
        body: impl FnOnce(&mut Self, &mut String, &str) -> Result<(), CodegenError>,
    ) -> Result<(), CodegenError> {
        if lockstep.is_empty() {
            return self.range_loop_with_value(out, source, body);
        }
        let sources = std::iter::once((source, None))
            .chain(
                lockstep
                    .iter()
                    .map(|extra| (&extra.source, Some(extra.binding))),
            )
            .collect::<Vec<_>>();
        self.range_lockstep_walk(
            out,
            &sources,
            coordinates,
            mutable,
            false,
            |emitter, out, value| body(emitter, out, value),
        )
    }

    /// Emit a lockstep statement walk whose head holds at least one range source.
    ///
    /// The head keeps the statement lockstep shape laws (at least two sources,
    /// one binder per source, at most one shared coordinate) and reuses the
    /// reduction walk's ordered source holding, per-axis step validation, exact
    /// length handling, binder installation, and coordinate handling; the body
    /// is the loop's statement block, and list companions bind at their own
    /// element class.
    ///
    /// # Errors
    /// Propagates head-shape, axis, binder, and body errors; partial output and
    /// state must be discarded by the caller, as for the reduction walk.
    pub(crate) fn range_lockstep_stmt(
        &mut self,
        out: &mut String,
        sources: &[HirExpression],
        coordinates: &[(DefId, Symbol)],
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
        mutable: bool,
    ) -> Result<(), CodegenError> {
        if sources.len() < 2 || sources.len() != bindings.len() {
            return Err(unsupported(
                "lockstep iteration without at least two sources, one per binder",
            ));
        }
        if coordinates.len() > 1 {
            return Err(unsupported("lockstep iteration with several coordinates"));
        }
        let held: Vec<(&HirExpression, Option<(DefId, Symbol)>)> = sources
            .iter()
            .zip(bindings)
            .map(|(source, binding)| (source, Some(*binding)))
            .collect();
        self.range_lockstep_walk(out, &held, coordinates, mutable, true, |emitter, out, _| {
            emitter.block(out, body)
        })
    }

    /// Emit one range loop by using the range-product machinery with one axis/binder.
    /// `iter` must be analyzed integer-range HIR; `binding` must name a catalogued local.
    /// `mutable` controls the visible binder declaration, not the induction variable.
    /// Appends statements with the state policy of `range_product`.
    ///
    /// # Errors
    /// Propagates invalid-axis, noninteger-bound, missing-binder, and body-emission errors from
    /// `range_product`; partial text/state must be discarded.
    pub(crate) fn range_loop(
        &mut self,
        out: &mut String,
        binding: (DefId, Symbol),
        iter: &HirExpression,
        body: &HirBlock,
        mutable: bool,
    ) -> Result<(), CodegenError> {
        if let HirExpressionKind::Range {
            start, end, step, ..
        } = &iter.kind
            && let Some(direction) = radix_hir::unbounded_range_direction(end)
        {
            return self.unbounded_range_loop(
                out,
                binding,
                iter,
                start,
                step.as_deref(),
                direction,
                body,
                mutable,
            );
        }
        self.range_product(out, &[iter], &[binding], body, mutable)
    }

    /// Emit an unbounded host range loop (`for ∞ [step k] [let i]` or `for range start ‥ ±∞`).
    #[allow(clippy::too_many_arguments)]
    fn unbounded_range_loop(
        &mut self,
        out: &mut String,
        binding: (DefId, Symbol),
        iter: &HirExpression,
        start: &HirExpression,
        step: Option<&HirExpression>,
        direction: radix_hir::HirUnboundedRangeDirection,
        body: &HirBlock,
        mutable: bool,
    ) -> Result<(), CodegenError> {
        let track_counter = block_uses_def(body, binding.0);
        let magnus = [Some(start), step]
            .into_iter()
            .flatten()
            .filter_map(|expression| expression.ty)
            .any(|ty| matches!(classify(self.type_view(), ty), Ok(Ty::BigInt)))
            || iter.ty.is_some_and(|ty| {
                matches!(
                    self.type_view().get(ty),
                    radix_types::Type::Range(bound, _)
                        if matches!(classify(self.type_view(), *bound), Ok(Ty::BigInt))
                )
            });
        self.support.need(Helper::Types);
        self.support.need(Helper::Add);
        self.support.need(Helper::Sub);
        self.support.need_bool();
        let base = self.depth;
        self.line(out, "{");
        self.depth = base + 1;
        let n = self.temps;
        self.temps += 1;
        let start_raw = format!("faber_a{n}");
        self.range_bound(out, start, &start_raw, magnus)?;
        let start_name = if self.frame.is_some() {
            format!("faber_g->{start_raw}")
        } else {
            start_raw
        };
        let step_name = match step {
            Some(step_expr) => {
                let step_raw = format!("faber_s{n}");
                self.range_bound(out, step_expr, &step_raw, magnus)?;
                let name = if self.frame.is_some() {
                    format!("faber_g->{step_raw}")
                } else {
                    step_raw
                };
                self.support.need(Helper::Trap);
                if magnus {
                    self.support.need(Helper::BigInt);
                    self.line(
                        out,
                        &format!(
                            "if (!(faber_magnus_cmp({name}, (faber_magnus){{0}}) > 0)) {{ {abort}; }}",
                            abort = crate::trap::c_abort_lit(
                                "range step must be positive",
                                radix_runtime_contract::trap::TrapKind::ProgramLogic,
                            )
                        ),
                    );
                } else {
                    self.line(
                        out,
                        &format!(
                            "if (!({name} > 0)) {{ {abort}; }}",
                            abort = crate::trap::c_abort_lit(
                                "range step must be positive",
                                radix_runtime_contract::trap::TrapKind::ProgramLogic,
                            )
                        ),
                    );
                }
                name
            }
            None if magnus && track_counter => {
                self.support.need(Helper::BigInt);
                let step_raw = format!("faber_s{n}");
                let held = self.hold(Ty::BigInt, &step_raw, true)?;
                self.line(out, &format!("{held} = faber_magnus_from_i64(faber_a, 1);"));
                if self.frame.is_some() { held } else { step_raw }
            }
            None => "1".to_owned(),
        };
        if !track_counter {
            self.line(out, &format!("(void){start_name};"));
            self.line(out, "for (;;) {");
            self.depth = base + 2;
            self.loops += 1;
            self.block(out, body)?;
            self.loops -= 1;
            self.depth = base + 1;
            self.line(out, "}");
            self.depth = base;
            self.line(out, "}");
            return Ok(());
        }
        let counter_raw = format!("faber_i{n}");
        let (counter, counter_init) = if magnus {
            let held = self.hold(Ty::BigInt, &counter_raw, true)?;
            if self.frame.is_some() {
                (held.clone(), held)
            } else {
                (counter_raw, held)
            }
        } else if self.frame.is_some() {
            let held = self.hold_c_type("faber_i128", &counter_raw);
            (held.clone(), held)
        } else {
            (counter_raw.clone(), format!("faber_i128 {counter_raw}"))
        };
        let update = if magnus {
            let fn_name = match direction {
                radix_hir::HirUnboundedRangeDirection::Ascending => "faber_magnus_add",
                radix_hir::HirUnboundedRangeDirection::Descending => "faber_magnus_sub",
            };
            format!("{counter} = {fn_name}(faber_a, {counter}, {step_name})")
        } else {
            let fn_name = match direction {
                radix_hir::HirUnboundedRangeDirection::Ascending => "faber_add",
                radix_hir::HirUnboundedRangeDirection::Descending => "faber_sub",
            };
            format!("{counter} = {fn_name}({counter}, (faber_i128){step_name})")
        };
        self.line(
            out,
            &format!("for ({counter_init} = {start_name}; ; {update}) {{"),
        );
        self.depth = base + 2;
        let (bind_def, bind_sym) = binding;
        let Some(kind) = self.names.binding_kind(bind_def) else {
            return Err(unsupported(
                "loop binding the name catalog does not classify",
            ));
        };
        let raw = self.names.resolve_symbol(bind_sym);
        let c_name = self.scope.claim(&prefixed_binding_name(kind, raw));
        let local = if magnus {
            self.support.need(Helper::BigInt);
            let held = self.hold(Ty::BigInt, &c_name, mutable)?;
            self.line(out, &format!("{held} = {counter};"));
            Local {
                name: if self.frame.is_some() { held } else { c_name },
                ty: Ty::BigInt,
                constant: None,
            }
        } else {
            self.support.need_ints();
            self.support.need(Helper::StoreI64);
            let held = self.hold(Ty::Int, &c_name, mutable)?;
            self.line(
                out,
                &format!("{held} = faber_store_i64({counter}, \"range binding\");"),
            );
            Local {
                name: if self.frame.is_some() { held } else { c_name },
                ty: Ty::Int,
                constant: None,
            }
        };
        self.locals.insert(bind_def, local);
        self.loops += 1;
        self.block(out, body)?;
        self.loops -= 1;
        self.depth = base + 1;
        self.line(out, "}");
        self.depth = base;
        self.line(out, "}");
        Ok(())
    }

    /// Emit one range loop with a backend-generated per-element value action instead of a
    /// statement block. The reduction emitter uses this to evaluate its term with the range
    /// binder installed, then update an expression-local accumulator. Shape checks, held bounds,
    /// binder declarations, loop state and runtime support match `range_loop`.
    ///
    /// # Errors
    /// Propagates invalid-range, bound, binder, and callback errors. As with other emitter paths,
    /// a failed callback leaves partial output/state which the caller must discard.
    pub(crate) fn range_loop_with_body(
        &mut self,
        out: &mut String,
        binding: (DefId, Symbol),
        iter: &HirExpression,
        mutable: bool,
        body: impl FnOnce(&mut Self, &mut String) -> Result<(), CodegenError>,
    ) -> Result<(), CodegenError> {
        self.support.need(Helper::Types);
        self.support.need(Helper::Add);
        self.support.need(Helper::Sub);
        self.support.need_bool();
        let base = self.depth;
        self.line(out, "{");
        self.depth = base + 1;
        let axis = self.range_axis(out, iter)?;
        self.line(out, &axis.head());
        self.depth = base + 2;
        let local = self.range_binder(out, &axis, binding.0, binding.1, mutable)?;
        self.locals.insert(binding.0, local);
        self.loops += 1;
        body(self, out)?;
        self.loops -= 1;
        self.depth = base + 1;
        self.line(out, "}");
        self.depth = base;
        self.line(out, "}");
        Ok(())
    }

    /// Emit a range fold without a source binder, passing the current integer element to
    /// the callback. Magnus ranges remain refused by the scalar exact-integer fold.
    pub(crate) fn range_loop_with_value(
        &mut self,
        out: &mut String,
        iter: &HirExpression,
        body: impl FnOnce(&mut Self, &mut String, &str) -> Result<(), CodegenError>,
    ) -> Result<(), CodegenError> {
        self.support.need(Helper::Types);
        self.support.need(Helper::Add);
        self.support.need(Helper::Sub);
        self.support.need_bool();
        let base = self.depth;
        self.line(out, "{");
        self.depth = base + 1;
        let axis = self.range_axis(out, iter)?;
        if axis.carrier == Carrier::Magnus {
            return Err(not_yet("magnus range reduction"));
        }
        self.line(out, &axis.head());
        self.depth = base + 2;
        let value = if axis.narrow.is_some() || axis.native {
            axis.counter.clone()
        } else if axis.fits {
            format!("(int64_t){}", axis.counter)
        } else {
            self.support.need(Helper::StoreI64);
            format!("faber_store_i64({}, \"range binding\")", axis.counter)
        };
        self.loops += 1;
        body(self, out, &value)?;
        self.loops -= 1;
        self.depth = base + 1;
        self.line(out, "}");
        self.depth = base;
        self.line(out, "}");
        Ok(())
    }

    /// Emit a nonempty Cartesian product with one binder per range, first axis outermost.
    /// Requires equal nonzero slice lengths, `Intervallum` axes, integer bounds/strides, and
    /// catalogued binding IDs/symbols from this emitter's context. All axis setup precedes the
    /// loop nest; the body runs only in the innermost loop. Registers exact arithmetic support
    /// and installs each visible binder as an integer local, mutable only when requested.
    ///
    /// Success restores indentation/loop depth but retains local-map entries. The entire nest
    /// installs one loop context for statement emission; C's innermost loop receives jumps from
    /// the body. Shape, type, binder, or body failures can leave partial output/state. Nonpositive
    /// strides and numeric failures abort/trap at runtime, not as Rust emission errors.
    ///
    /// # Errors
    /// Rejects empty/unequal slices, non-range axes, noninteger bounds/strides, or missing binder
    /// metadata. Bound, binder-declaration, and body errors propagate; discard partial emission.
    pub(crate) fn range_product(
        &mut self,
        out: &mut String,
        ranges: &[&HirExpression],
        bindings: &[(DefId, Symbol)],
        body: &HirBlock,
        mutable: bool,
    ) -> Result<(), CodegenError> {
        if ranges.len() != bindings.len() || ranges.is_empty() {
            return Err(not_yet(
                "range product with unequal range and binder counts",
            ));
        }
        self.support.need(Helper::Types);
        self.support.need(Helper::Add);
        self.support.need(Helper::Sub);
        self.support.need_bool();
        let base = self.depth;
        self.line(out, "{");
        self.depth = base + 1;
        let mut axes = Vec::with_capacity(ranges.len());
        // Prepare every axis outside the nest: an inner bound must not be reevaluated once per
        // outer iteration, and setup must still run when an earlier axis has no iterations.
        for range in ranges {
            axes.push(self.range_axis(out, range)?);
        }
        for (level, (axis, (binding, name))) in axes.iter().zip(bindings).enumerate() {
            self.depth = base + 1 + level;
            self.line(out, &axis.head());
            self.depth += 1;
            let local = self.range_binder(out, axis, *binding, *name, mutable)?;
            self.locals.insert(*binding, local);
        }
        // `block` writes the body one level below the depth it is given.
        self.depth = base + axes.len();
        self.loops += 1;
        self.block(out, body)?;
        self.loops -= 1;
        for level in (0..axes.len()).rev() {
            self.depth = base + 1 + level;
            self.line(out, "}");
        }
        self.depth = base;
        self.line(out, "}");
        Ok(())
    }

    /// Emit one axis's held start/end/stride and choose a proved narrow or runtime direction.
    /// Accepts a stored `intervallum<int>` value as well as a literal range node; a stored
    /// value drives every bound, the stride, and the far-bound tag at run time. Rejects
    /// non-range HIR or noninteger bound expressions. Written strides receive a runtime
    /// positivity check even when known constants; omitted strides use literal one. Reserves
    /// one temporary-number group before lowering bounds, which may themselves allocate more names.
    /// Returned names refer to declarations already in `out`; folding never skips their evaluation.
    pub(crate) fn range_axis(
        &mut self,
        out: &mut String,
        range: &HirExpression,
    ) -> Result<Axis, CodegenError> {
        if !matches!(&range.kind, HirExpressionKind::Range { .. }) {
            return self.stored_range_axis(out, range);
        }
        let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            implied_start,
            ..
        } = &range.kind
        else {
            return Err(unsupported("range loop over a value that is not a range"));
        };
        // A loop head whose zero start was implied (`exclusive n` / `inclusive n`)
        // never walks downward: an end below zero simply holds no members.
        let implied = *implied_start;
        let n = self.temps;
        self.temps += 1;
        let start_raw = format!("faber_a{n}");
        let end_raw = format!("faber_e{n}");
        let magnus = [Some(start), Some(end), step.as_ref()]
            .into_iter()
            .flatten()
            .filter_map(|expression| expression.ty)
            .any(|ty| matches!(classify(self.type_view(), ty), Ok(Ty::BigInt)));
        let start = self.range_bound(out, start, &start_raw, magnus)?;
        let end = self.range_bound(out, end, &end_raw, magnus)?;
        let start_name = if self.frame.is_some() {
            format!("faber_g->{start_raw}")
        } else {
            start_raw
        };
        let end_name = if self.frame.is_some() {
            format!("faber_g->{end_raw}")
        } else {
            end_raw
        };
        let (step_text, stride, step_fits) = match step {
            Some(step) => {
                let step_raw = format!("faber_s{n}");
                let bound = self.range_bound(out, step, &step_raw, magnus)?;
                let step_name = if self.frame.is_some() {
                    format!("faber_g->{step_raw}")
                } else {
                    step_raw
                };
                if magnus {
                    self.support.need(Helper::BigInt);
                    self.support.need(Helper::Trap);
                    self.line(out, &format!("if (!(faber_magnus_cmp({step_name}, (faber_magnus){{0}}) > 0)) {{ {abort}; }}", abort = crate::trap::c_abort_lit("range step must be positive", radix_runtime_contract::trap::TrapKind::ProgramLogic)));
                } else {
                    self.support.need(Helper::Trap);
                    self.line(
                        out,
                        &format!(
                            "if (!({step_name} > 0)) {{ {abort}; }}",
                            abort = crate::trap::c_abort_lit(
                                "range step must be positive",
                                radix_runtime_contract::trap::TrapKind::ProgramLogic
                            )
                        ),
                    );
                }
                (step_name, bound.constant, bound.fits)
            }
            None if magnus => {
                self.support.need(Helper::BigInt);
                let step_raw = format!("faber_s{n}");
                let held = self.hold(Ty::BigInt, &step_raw, true)?;
                if self.frame.is_some() {
                    self.line(
                        out,
                        &format!("{held} = faber_magnus_from_u64(faber_a, UINT64_C(1));"),
                    );
                } else {
                    self.line(out, &format!("const faber_magnus {step_raw} = faber_magnus_from_u64(faber_a, UINT64_C(1));"));
                }
                (
                    if self.frame.is_some() { held } else { step_raw },
                    Some(1),
                    false,
                )
            }
            None => ("1".to_owned(), Some(1), true),
        };
        let inclusive = matches!(kind, HirRangeKind::Inclusive);
        let narrow = if magnus {
            None
        } else {
            bounded_walk(start.interval, end.interval, stride, inclusive, implied)
        };
        let binder_bounds = if magnus {
            None
        } else {
            binder_interval(start.interval, end.interval, inclusive, implied)
        };
        let native = !magnus && narrow.is_none() && start.fits && end.fits && step_fits;
        if native {
            self.support.need(Helper::RangeAdvanceI64);
        }
        let up = if narrow.is_some() {
            String::new()
        } else {
            let up_raw = format!("faber_u{n}");
            let held = self.hold(Ty::Bool, &up_raw, true)?;
            let up_expr = if self.frame.is_some() {
                held.clone()
            } else {
                up_raw.clone()
            };
            let condition = if implied {
                "true".to_owned()
            } else if magnus {
                self.support.need(Helper::BigInt);
                format!("faber_magnus_cmp({start_name}, {end_name}) <= 0")
            } else {
                format!("{start_name} <= {end_name}")
            };
            if self.frame.is_some() {
                self.line(out, &format!("{held} = {condition};"));
            } else {
                self.line(out, &format!("const bool {up_raw} = {condition};"));
            }
            up_expr
        };
        let done = if narrow.is_none() && !magnus {
            let done_raw = format!("faber_done{n}");
            let held = self.hold(Ty::Bool, &done_raw, true)?;
            if self.frame.is_some() {
                self.line(out, &format!("{held} = false;"));
                held
            } else {
                self.line(out, &format!("bool {done_raw} = false;"));
                done_raw
            }
        } else {
            String::new()
        };
        let counter_raw = format!("faber_r{n}");
        let counter_ty = if magnus || (narrow.is_some() || native) {
            Some(if magnus { Ty::BigInt } else { Ty::Int })
        } else {
            None
        };
        let counter_init = if let Some(ty) = counter_ty {
            self.hold(ty, &counter_raw, true)?
        } else {
            self.hold_c_type("faber_i128", &counter_raw)
        };
        let counter = if self.frame.is_some() {
            counter_init.clone()
        } else {
            counter_raw
        };
        Ok(Axis {
            counter,
            counter_init,
            start: start_name,
            end: end_name,
            up,
            done,
            step: step_text,
            boundary: if matches!(kind, HirRangeKind::Inclusive) {
                Boundary::Inclusive
            } else {
                Boundary::Exclusive
            },
            fits: start.fits && end.fits,
            native,
            narrow,
            binder_bounds,
            carrier: if magnus {
                Carrier::Magnus
            } else {
                Carrier::Exact
            },
            inclusive_expr: None,
            empty_implied: implied
                && implied_empty(
                    start.constant,
                    end.constant,
                    stride,
                    matches!(kind, HirRangeKind::Inclusive),
                ),
        })
    }

    /// Emit one axis whose bounds, stride, and far-bound tag are read from a stored range
    /// value. The carrier struct is held once, its stride receives the loop positivity abort,
    /// and the walk is the checked native form: every field already has an `int64_t` read
    /// form, so condition-satisfying counters fit the binder. The `done` flag starts at the
    /// start value's non-membership, because the loop condition uses inclusive-style bounds and
    /// the advance helper owns the stored endpoint tag afterward.
    ///
    /// # Errors
    /// Rejects a non-range value; declaration and expression failures propagate.
    fn stored_range_axis(
        &mut self,
        out: &mut String,
        range: &HirExpression,
    ) -> Result<Axis, CodegenError> {
        let class = range
            .ty
            .map(|ty| classify(self.type_view(), ty))
            .transpose()?;
        if class != Some(Ty::Range) {
            return Err(not_yet("range loop over a value that is not a range"));
        }
        self.support.need(Helper::Types);
        self.support.need_bool();
        let value = self.expr(range)?;
        let Value::Range = value.value else {
            return Err(unsupported("range loop over a value that is not a range"));
        };
        let n = self.temps;
        self.temps += 1;
        let holder = format!("faber_v{n}");
        let held = self.hold(Ty::Range, &holder, true)?;
        let name = if self.frame.is_some() {
            held.clone()
        } else {
            holder.clone()
        };
        self.line(out, &format!("{held} = {};", value.text));
        self.support.need(Helper::Trap);
        let step_check = format!(
            "if (!({name}.step > 0)) {{ {abort}; }}",
            abort = crate::trap::c_abort_lit(
                "range step must be positive",
                radix_runtime_contract::trap::TrapKind::ProgramLogic
            )
        );
        self.line(out, &step_check);
        let up_raw = format!("faber_u{n}");
        let up_held = self.hold(Ty::Bool, &up_raw, true)?;
        let up = if self.frame.is_some() {
            self.line(out, &format!("{up_held} = {name}.start <= {name}.end;"));
            up_held
        } else {
            self.line(
                out,
                &format!("const bool {up_raw} = {name}.start <= {name}.end;"),
            );
            up_raw.clone()
        };
        let done_raw = format!("faber_done{n}");
        let done_held = self.hold(Ty::Bool, &done_raw, true)?;
        let non_membership = format!(
            "{up} ? ({name}.inclusive ? {name}.start > {name}.end : {name}.start >= {name}.end) \
             : ({name}.inclusive ? {name}.start < {name}.end : {name}.start <= {name}.end)"
        );
        let done = if self.frame.is_some() {
            self.line(out, &format!("{done_held} = {non_membership};"));
            done_held
        } else {
            self.line(out, &format!("bool {done_raw} = {non_membership};"));
            done_raw.clone()
        };
        let counter_raw = format!("faber_r{n}");
        let counter_init = self.hold(Ty::Int, &counter_raw, true)?;
        let counter = if self.frame.is_some() {
            counter_init.clone()
        } else {
            counter_raw
        };
        Ok(Axis {
            counter,
            counter_init,
            start: format!("{name}.start"),
            end: format!("{name}.end"),
            up,
            done,
            step: format!("{name}.step"),
            boundary: Boundary::Exclusive,
            fits: true,
            native: true,
            narrow: None,
            binder_bounds: None,
            carrier: Carrier::Exact,
            inclusive_expr: Some(format!("{name}.inclusive")),
            empty_implied: false,
        })
    }

    /// Conservative value interval for a bound expression. A constant fact, an immutable
    /// range binder, or a constant `+`/`-` offset of either yields a closed interval; any
    /// wider or effectful expression yields `None`.
    fn range_interval(&self, expr: &HirExpression) -> Option<(i128, i128)> {
        match &expr.kind {
            HirExpressionKind::Literal(HirLiteral::Int(value)) => {
                let value = i128::from(*value);
                Some((value, value))
            }
            HirExpressionKind::Literal(HirLiteral::BigInt(text)) => {
                let value = text.parse::<i128>().ok()?;
                Some((value, value))
            }
            HirExpressionKind::Path(def) => self.range_bounds.get(def).copied().or_else(|| {
                self.locals
                    .get(def)
                    .and_then(|local| local.constant)
                    .map(|c| (c, c))
            }),
            HirExpressionKind::Binary(HirBinOp::Add, left, right) => {
                interval_add(self.range_interval(left)?, self.range_interval(right)?)
            }
            HirExpressionKind::Binary(HirBinOp::Sub, left, right) => {
                interval_sub(self.range_interval(left)?, self.range_interval(right)?)
            }
            HirExpressionKind::Unary(HirUnOp::Neg, inner) => {
                let (lo, hi) = self.range_interval(inner)?;
                Some((hi.checked_neg()?, lo.checked_neg()?))
            }
            _ => None,
        }
    }

    /// Lower an integer bound once into a `const faber_i128` declaration named by the caller.
    /// `name` must be a fresh C identifier. Returns read-form, constant and interval facts for
    /// later proofs; a missing constant or interval fact is normal. Noninteger values and
    /// expression failures reject.
    fn range_bound(
        &mut self,
        out: &mut String,
        expr: &HirExpression,
        name: &str,
        magnus: bool,
    ) -> Result<RangeBound, CodegenError> {
        let value = self.expr(expr)?;
        let held = if magnus {
            self.hold(Ty::BigInt, name, true)?
        } else {
            self.hold_c_type("faber_i128", name)
        };
        if magnus {
            if !matches!(value.value, Value::Int | Value::Exact | Value::BigInt) {
                return Err(unsupported("range bound that is not an integer"));
            }
            let text = self.magnus_value(&value);
            if self.frame.is_some() {
                self.line(out, &format!("{held} = {text};"));
            } else {
                self.line(out, &format!("const faber_magnus {name} = {text};"));
            }
        } else {
            if !matches!(value.value, Value::Int | Value::Exact) {
                return Err(unsupported("range bound that is not an integer"));
            }
            if self.frame.is_some() {
                self.line(out, &format!("{held} = {};", value.text));
            } else {
                self.line(out, &format!("const faber_i128 {name} = {};", value.text));
            }
        }
        let interval = if magnus {
            None
        } else {
            value
                .constant
                .map(|constant| (constant, constant))
                .or_else(|| self.range_interval(expr))
        };
        Ok(RangeBound {
            fits: !magnus && value.value == Value::Int,
            constant: value.constant,
            interval,
        })
    }

    /// Declare the user-visible integer binder initialized from this iteration's counter.
    /// Requires a catalogued `binding` and matching symbol. Claims a prefixed name and returns
    /// its `Local` for the caller to install. A narrow counter or two known-i64 bounds justify
    /// a direct read/cast; otherwise `faber_store_i64` checks the value at runtime. The returned
    /// local has no constant fact, even when the range bounds were constant. Declaration or
    /// metadata failures return `CodegenError`; `mutable` only controls binder assignability.
    pub(crate) fn range_binder(
        &mut self,
        out: &mut String,
        axis: &Axis,
        binding: DefId,
        name: Symbol,
        mutable: bool,
    ) -> Result<Local, CodegenError> {
        let Some(kind) = self.names.binding_kind(binding) else {
            return Err(unsupported(
                "loop binding the name catalog does not classify",
            ));
        };
        let raw = self.names.resolve_symbol(name);
        let c_name = self.scope.claim(&prefixed_binding_name(kind, raw));
        if mutable {
            self.range_bounds.remove(&binding);
        } else if axis.carrier == Carrier::Magnus {
            self.range_bounds.remove(&binding);
        } else if let Some(bounds) = axis.binder_bounds {
            self.range_bounds.insert(binding, bounds);
        } else {
            self.range_bounds.remove(&binding);
        }
        if axis.carrier == Carrier::Magnus {
            self.support.need(Helper::BigInt);
            let held = self.hold(Ty::BigInt, &c_name, mutable)?;
            self.line(out, &format!("{held} = {};", axis.counter));
            return Ok(Local {
                name: if self.frame.is_some() { held } else { c_name },
                ty: Ty::BigInt,
                constant: None,
            });
        }
        self.support.need_ints();
        let value = if axis.narrow.is_some() || axis.native {
            // Both native counter forms already hold the visible integer directly.
            axis.counter.clone()
        } else if axis.fits {
            // Between two i64 bounds, every value admitted by the loop condition fits the binder,
            // even though the counter's final update may need the wider representation.
            format!("(int64_t){}", axis.counter)
        } else {
            self.support.need(Helper::StoreI64);
            format!("faber_store_i64({}, \"range binding\")", axis.counter)
        };
        let held = self.hold(Ty::Int, &c_name, mutable)?;
        self.line(out, &format!("{held} = {value};"));
        Ok(Local {
            name: if self.frame.is_some() { held } else { c_name },
            ty: Ty::Int,
            constant: None,
        })
    }
}

fn block_uses_def(block: &HirBlock, target: DefId) -> bool {
    struct DefUseFinder {
        target: DefId,
        found: bool,
    }
    impl radix_hir::visit::HirVisitor for DefUseFinder {
        fn visit_expr(&mut self, expr: &HirExpression) {
            if self.found {
                return;
            }
            if matches!(expr.kind, HirExpressionKind::Path(def_id) if def_id == self.target) {
                self.found = true;
                return;
            }
            radix_hir::visit::walk_expr(self, expr);
        }
    }
    let mut finder = DefUseFinder {
        target,
        found: false,
    };
    radix_hir::visit::walk_block(&mut finder, block);
    finder.found
}
