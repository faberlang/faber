//! Range-led lockstep walk emission for the Swift backend.
//!
//! [`super::control::generate_lockstep_walk`] classifies a lockstep head and
//! routes every range-bearing source set here: a written `Intervallum` head
//! (`a ‥ b`, `a … b`, `exclusive n`, `inclusive n`) or a range-typed value.
//! Each source entry — every range bound, written step, and list companion —
//! is evaluated exactly once, in source order, before any length is read. A
//! written step is validated at entry even when its range holds no members.
//! Every head keeps the equal-length law, matching the collection and
//! reduction locksteps: an unequal pair of sources is a program-logic trap
//! before the body, never `zip`-style truncation to a shortest source.
//!
//! An all-range head compares exact extent keys instead of counts: each axis
//! contributes whether it holds no members and its member count minus one, a
//! pair that stays exact at every width a range can reach (the widest
//! inclusive span holds exactly one more member than `UInt` can count, and
//! removing the one member every nonempty count has brings that largest count
//! back inside `UInt`, so no clamp, wrap, or narrowing can hide a difference).
//! Matching keys admit the walk — two empty axes walk zero times together,
//! while an empty axis beside a nonempty one traps — and the walk itself runs
//! guarded cursors, the shape of the MIR lowering: each axis carries an
//! unsigned offset cursor admitted per iteration against its exact distance,
//! a full-span axis keeps admitting its last member (its distance is
//! `UInt.max`, never a clamped count), and no total count is ever narrowed to
//! the index carrier. Cursors advance in a Swift `defer`, so a `continue`
//! still steps every axis and the coordinate counter. A head with a list
//! companion compares the same exact extent keys, and the list count drives
//! the shared index after those comparisons. Ranges bind members
//! arithmetically from their held start and offset, and
//! lists by subscript. Implied-zero ranges ascend only; explicit two-bound
//! ranges keep the direction of their bounds.

use crate::SwiftCodegen;
use crate::stmt::generate_block_stmts;
use radix_codegen_shared::{CodeWriter, CodegenError};
use radix_diagnostics::DiagnosticArg;
use radix_hir::{DefId, HirBlock, HirExpression, HirExpressionKind, HirLiteral, HirRangeKind};
use radix_lexer::Symbol;
use radix_types::{Type, TypeId};

use super::control::{
    for_keyword, intervallum_element_swift, is_intervallum_type, write_range_bound,
};
use super::generate_expr;

mod inf;

/// One classified lockstep source.
pub(super) enum Source<'a> {
    /// A written range: bounds, an optional written stride, an endpoint, and
    /// the written direction.
    Written {
        start: &'a HirExpression,
        end: &'a HirExpression,
        step: Option<&'a HirExpression>,
        kind: HirRangeKind,
        descending: bool,
        wide: Wide,
        binder_swift: Option<String>,
    },
    /// A range-typed value, held once as a `(start, end, inclusive, stride)`
    /// tuple.
    Stored {
        temp: String,
        wide: Wide,
        binder_swift: Option<String>,
    },
    /// A list companion captured whole and read by subscript.
    List { temp: String },
}

/// The domain a source's held bounds and computed length live in. `Int` covers
/// every signed carrier and every unsigned carrier narrower than `UInt64`;
/// `UInt` keeps `UInt64` walks full-width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wide {
    Int,
    UInt,
}

impl Wide {
    /// The Swift type held bounds are coerced into.
    pub(super) fn held(self) -> &'static str {
        match self {
            Self::Int => "Int",
            Self::UInt => "UInt",
        }
    }
}

/// Resolve the arithmetic domain and binder Swift type of a range source.
/// `None` carries no type fact (a directly built expression), so the bounds
/// are held in the `Int` domain.
pub(super) fn wide_of(
    codegen: &SwiftCodegen<'_>,
    ty: Option<TypeId>,
) -> Result<(Wide, Option<String>), CodegenError> {
    let Some(ty) = ty else {
        return Ok((Wide::Int, None));
    };
    let Some(elem) = intervallum_element_swift(codegen, ty) else {
        return Err(super::inf::unsupported("a lockstep range source"));
    };
    let wide = match elem.as_str() {
        "UInt64" => Wide::UInt,
        "Int" | "Int64" | "Int32" | "Int16" | "Int8" | "UInt32" | "UInt16" | "UInt8" => Wide::Int,
        _ => {
            return Err(CodegenError::not_yet(
                "Swift lockstep walk needs an integer range element".to_owned(),
                vec![DiagnosticArg::new("issue", "swift_lockstep_range_element")],
            ));
        }
    };
    Ok((wide, Some(elem)))
}

/// Whether a range's far bound is visited, and where that fact lives: a
/// written range knows it at emit time, a stored range reads its tuple's tag
/// at run time.
pub(super) enum Endpoint {
    /// The far bound is (`true`) or is not (`false`) a member.
    Written(bool),
    /// The stored range tuple whose `.2` tag decides at run time.
    Stored(String),
}

/// One source's held facts, referring to temporaries emitted before the walk.
pub(super) struct Held {
    /// Held start bound in the source's domain.
    pub(super) from: String,
    /// Held far bound in the source's domain.
    pub(super) to: String,
    /// Held stride, or `1` when none was written.
    pub(super) step: String,
    /// True when the positive stride exceeds the offset domain.
    pub(super) oversized_step: Option<String>,
    /// Whether the far bound is visited, and where that fact lives.
    pub(super) endpoint: Endpoint,
    pub(super) wide: Wide,
    /// The binder's Swift element type when the source carried a type fact.
    pub(super) binder_swift: Option<String>,
    /// Reverse heads count offsets from the last included member.
    pub(super) descending: bool,
    /// The stored tuple's implied tag when the fact lives at run time;
    /// `None` when the walk already knows its direction at emit time.
    pub(super) implied_expr: Option<String>,
}

impl Held {
    /// The unsigned distance from `from` toward `to` in the taken direction,
    /// exact for a full-span `Int` range through the bit-pattern difference.
    fn distance(&self, up: bool) -> String {
        match self.wide {
            Wide::Int => {
                let (low, high) = if up {
                    (&self.from, &self.to)
                } else {
                    (&self.to, &self.from)
                };
                format!("UInt(bitPattern: {high}) &- UInt(bitPattern: {low})")
            }
            Wide::UInt => {
                if up {
                    format!("{} &- {}", self.to, self.from)
                } else {
                    format!("{} &- {}", self.from, self.to)
                }
            }
        }
    }

    /// The already-validated stride as a `UInt` divisor.
    fn stride(&self) -> String {
        self.step.clone()
    }

    /// The member at shared index `index`, an `Int` position subscripting
    /// list-led sources; the member sits at the offset `index * stride`.
    fn member(&self, index: &str) -> String {
        self.member_at_offset(&format!("UInt({index}) &* {}", self.stride()))
    }

    /// The member at unsigned offset `offset` from the held start; the
    /// walk's admission already kept the offset inside the axis's distance,
    /// so the bit-pattern arithmetic never wraps. The offset converts to
    /// the source's domain when needed.
    fn member_at_offset(&self, offset: &str) -> String {
        let from = match self.wide {
            Wide::Int => format!("UInt(bitPattern: {})", self.from),
            Wide::UInt => self.from.clone(),
        };
        let bits = if let Endpoint::Written(inclusive) = self.endpoint
            && self.descending
        {
            let upper = match self.wide {
                Wide::Int => format!("UInt(bitPattern: {})", self.to),
                Wide::UInt => self.to.clone(),
            };
            let adjust = if inclusive { "" } else { " &- 1" };
            format!("{upper}{adjust} &- ({offset})")
        } else if matches!(self.endpoint, Endpoint::Written(_)) {
            format!("{from} &+ ({offset})")
        } else {
            format!(
                "({} <= {}) ? ({from} &+ ({offset})) : ({from} &- ({offset}))",
                self.from, self.to
            )
        };
        // A stored implied tag ascends only, whatever the bounds' order; an
        // explicit stored interval keeps the bounds' direction.
        let bits = match &self.implied_expr {
            Some(expr) => format!("({expr}) ? ({from} &+ ({offset})) : ({bits})"),
            None => bits,
        };
        match self.wide {
            Wide::Int => format!("Int(bitPattern: {bits})"),
            Wide::UInt => format!("({bits})"),
        }
    }

    /// Whether offset `offset` from the held start is still a member. The
    /// facts a count would have baked in stay per-iteration guards instead:
    /// a full-span axis keeps admitting at its `UInt.max` distance, and an
    /// empty axis admits nothing. An inclusive far bound admits its exact
    /// distance; an exclusive one stops below it, and an equal pair admits
    /// nothing except an inclusive bound's single member.
    fn admits(&self, offset: &str) -> String {
        let up = self.distance(true);
        let down = self.distance(false);
        let member = |inclusive: bool, distance: &str| {
            if inclusive {
                format!("{offset} <= {distance}")
            } else {
                format!("{offset} < {distance}")
            }
        };
        // An implied zero start ascends only: a far bound below the start
        // holds no members, it never walks downward.
        let ascending = |member: &str| {
            format!(
                "(({guard}) && ({member}))",
                guard = self.empty_guard(),
                member = member
            )
        };
        // An explicit two-bound range keeps the bounds' direction; the
        // direction's own distance guards its emptiness.
        let bidirectional = |up_member: &str, down_member: &str| {
            format!(
                "(({from} <= {to}) ? ({up_member}) : ({down_member}))",
                from = self.from,
                to = self.to,
                up_member = up_member,
                down_member = down_member
            )
        };
        match (&self.endpoint, &self.implied_expr) {
            // A written implied start has no runtime tag; its facts are
            // all known here.
            (Endpoint::Written(inclusive), implied) => {
                debug_assert!(implied.is_none(), "a written range has no implied tag");
                ascending(&member(*inclusive, &up))
            }
            // A stored range reads its endpoint tag at run time, and its
            // implied tag keeps the walk ascending: a far bound below the
            // start holds no members, it never walks downward.
            (Endpoint::Stored(name), implied) => {
                let tag = format!("{name}.2");
                let tagged = |distance: &str| {
                    format!(
                        "({tag}) ? ({at}) : ({below})",
                        tag = tag,
                        at = member(true, distance),
                        below = member(false, distance)
                    )
                };
                let runtime = bidirectional(&tagged(&up), &tagged(&down));
                match implied {
                    // The tag also picks the emptiness guard: an exclusive
                    // equal pair holds no member, an inclusive one holds
                    // its single member at offset zero.
                    Some(expr) => format!(
                        "({expr}) ? {ascending} : {runtime}",
                        ascending = ascending(&format!(
                            "({tag}) ? ({at}) : ({below})",
                            tag = tag,
                            at = member(true, &up),
                            below = member(false, &up)
                        ))
                    ),
                    None => runtime,
                }
            }
        }
    }

    /// The guard an ascending axis's emptiness takes: an inclusive far
    /// bound empties only below the start, an exclusive one also empties
    /// at an equal pair. A stored range's tag decides at run time, so the
    /// guard reads it and keeps both cases exact.
    fn empty_guard(&self) -> String {
        let (from, to) = (&self.from, &self.to);
        match &self.endpoint {
            Endpoint::Written(inclusive) => {
                if *inclusive {
                    format!("{from} <= {to}")
                } else {
                    format!("{from} < {to}")
                }
            }
            Endpoint::Stored(name) => format!(
                "({name}.2) ? ({from} <= {to}) : ({from} < {to})",
                name = name
            ),
        }
    }

    /// One deferred stride step of the unsigned offset: the walk ends
    /// when the step wraps the unsigned offset domain, since no member sits
    /// past it.
    fn step_lines(&self, run: &str, offset: &str, prev: &str) -> [String; 3] {
        let stride = self.stride();
        [
            format!("let {prev} = {offset}"),
            format!("{offset} = {offset} &+ {stride}"),
            format!(
                "if {}{offset} < {prev} {{ {run} = false }}",
                self.oversized_step
                    .as_ref()
                    .map_or(String::new(), |large| format!("({large}) || "))
            ),
        ]
    }
}

/// Whether `source` carries a tensor type after peeling aliases and references.
pub(super) fn is_tensor_source(codegen: &SwiftCodegen<'_>, source: &HirExpression) -> bool {
    source.ty.is_some_and(|mut ty| {
        loop {
            match codegen.ty(ty) {
                Type::Alias(_, inner) | Type::Ref(_, inner) => ty = *inner,
                Type::Tensor(..) => break true,
                _ => break false,
            }
        }
    })
}

/// Preflight every source before writing code or enabling trap helpers.
pub(super) fn classify_sources<'a>(
    codegen: &SwiftCodegen<'_>,
    sources: &'a [HirExpression],
    seed: u32,
) -> Result<Vec<Source<'a>>, CodegenError> {
    // Classify every source and refuse un-emittable heads before any write
    // or trap-helper marking.
    let mut classified: Vec<Source<'_>> = Vec::with_capacity(sources.len());
    for (index, source) in sources.iter().enumerate() {
        if let HirExpressionKind::Range {
            start,
            end,
            step,
            kind,
            descending,
            ..
        } = &source.kind
        {
            if [Some(&**start), Some(&**end), step.as_deref()]
                .into_iter()
                .flatten()
                .any(|part| super::inf::is_inf_expr(codegen, part))
            {
                return Err(super::inf::unsupported("a lockstep range bound"));
            }
            let (wide, binder_swift) = wide_of(codegen, source.ty)?;
            classified.push(Source::Written {
                start,
                end,
                step: step.as_deref(),
                kind: *kind,
                descending: *descending,
                wide,
                binder_swift,
            });
        } else if source.ty.is_some_and(|ty| is_intervallum_type(codegen, ty)) {
            let (wide, binder_swift) = wide_of(codegen, source.ty)?;
            classified.push(Source::Stored {
                temp: format!("_fablockstep{seed}_r{index}"),
                wide,
                binder_swift,
            });
        } else if is_tensor_source(codegen, source) {
            return Err(CodegenError::not_yet(
                "Swift lockstep walk cannot walk tensor sources".to_owned(),
                vec![DiagnosticArg::new("issue", "swift_lockstep_tensor_source")],
            ));
        } else {
            classified.push(Source::List {
                temp: format!("_fablockstep{seed}_l{index}"),
            });
        }
    }

    Ok(classified)
}

/// Emit a written range's bounds and optional validated step once in order.
/// Returns the step temporary name (if written) and whether it used an exact operand.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_written_range_capture(
    codegen: &SwiftCodegen<'_>,
    start: &HirExpression,
    end: &HirExpression,
    step: Option<&HirExpression>,
    target: Option<&str>,
    from_name: &str,
    to_name: &str,
    by_name: &str,
    writer: &mut CodeWriter,
) -> Result<(Option<String>, bool), CodegenError> {
    writer.write("let ");
    writer.write(from_name);
    writer.write(" = ");
    write_range_bound(codegen, start, target, writer)?;
    writer.newline();
    writer.write("let ");
    writer.write(to_name);
    writer.write(" = ");
    write_range_bound(codegen, end, target, writer)?;
    writer.newline();
    match step {
        Some(step_expr) => {
            codegen.uses_trap_helpers.set(true);
            writer.write("let ");
            writer.write(by_name);
            // Swift defaults integer literals to Int even when the
            // Faber step needs the full unsigned carrier.
            if matches!(step_expr.kind, HirExpressionKind::Literal(HirLiteral::Int(n)) if n > i64::MAX as u64)
            {
                writer.write(": UInt64");
            }
            writer.write(" = ");
            // Validate in the step's own carrier before any unsigned
            // conversion, which would trap on a negative stride.
            // An exact step node keeps its full carrier value: the
            // root emission would store it through its own
            // (narrower) slot type and trap a legal cap-typed
            // intermediate before the guard (ruling 17b).
            let is_exact = super::exact::is_exact_node(codegen, step_expr);
            if is_exact {
                super::exact::generate_exact_operand(codegen, step_expr, writer)?;
            } else {
                write_range_bound(codegen, step_expr, None, writer)?;
            }
            writer.newline();
            // A written step is validated at entry, before any
            // length is read, so it traps even for an empty
            // range.
            writer.write("if ");
            writer.write(by_name);
            writer.writeln(" <= 0 { faberFail(\"range step must be positive\", 70) }");
            Ok((Some(by_name.to_owned()), is_exact))
        }
        None => Ok((None, false)),
    }
}

/// Emit a stored range tuple and validate its stride immediately at entry.
pub(super) fn emit_stored_range_capture(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    temp: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    codegen.uses_trap_helpers.set(true);
    writer.write("let ");
    writer.write(temp);
    writer.write(" = ");
    generate_expr(codegen, source, writer)?;
    writer.newline();
    writer.write("if ");
    writer.write(temp);
    writer.write(".3");
    writer.writeln(" <= 0 { faberFail(\"range step must be positive\", 70) }");
    Ok(())
}

/// Construct a held lockstep range descriptor from an already-captured stored tuple.
fn stored_range_to_held(temp: &str, wide: Wide, binder_swift: Option<String>) -> Held {
    // The tuple's components arrive in the element's own
    // carrier; read them into the held domain. A stored
    // stride is validated at entry like a written one, and
    // the endpoint tag stays a runtime fact.
    let (from, to, step) = match (wide, binder_swift.as_deref()) {
        (Wide::Int, None) | (Wide::Int, Some("Int")) => (
            format!("{temp}.0"),
            format!("{temp}.1"),
            format!("UInt({temp}.3)"),
        ),
        (Wide::Int, Some(_)) => (
            format!("Int({temp}.0)"),
            format!("Int({temp}.1)"),
            format!("UInt({temp}.3)"),
        ),
        (Wide::UInt, _) => (
            format!("UInt({temp}.0)"),
            format!("UInt({temp}.1)"),
            format!("UInt({temp}.3)"),
        ),
    };
    Held {
        from,
        to,
        step,
        oversized_step: None,
        endpoint: Endpoint::Stored(temp.to_owned()),
        wide,
        binder_swift,
        descending: false,
        implied_expr: Some(format!("{temp}.4")),
    }
}

/// Emit a collection source capture once into `temp`.
pub(super) fn emit_list_capture(
    codegen: &SwiftCodegen<'_>,
    source: &HirExpression,
    temp: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    writer.write("let ");
    writer.write(temp);
    writer.write(" = ");
    generate_expr(codegen, source, writer)?;
    writer.newline();
    Ok(())
}

/// A captured range or list available to length and walk emission.
enum Walk {
    Range(Held),
    List(String),
}

/// Capture each source in order and validate its stride at entry, reusing any
/// entry already held by an enclosing product capture frame when enabled.
fn capture_entries(
    codegen: &SwiftCodegen<'_>,
    sources: &[HirExpression],
    classified: &[Source<'_>],
    seed: u32,
    use_product_frame: bool,
    writer: &mut CodeWriter,
) -> Result<Vec<Walk>, CodegenError> {
    // Entries are held once, in source order; list companions keep their
    // own `let`, so a later source's side effects observe earlier ones.
    // A held entry is either a range's held facts or a captured list.
    let mut held: Vec<Walk> = Vec::with_capacity(sources.len());
    for (index, source) in sources.iter().enumerate() {
        let existing = use_product_frame
            .then(|| codegen.product_entry(source.id))
            .flatten();
        match &classified[index] {
            Source::Written {
                start,
                end,
                step,
                kind,
                descending,
                wide,
                binder_swift,
            } => {
                if let Some(super::product::HeldEntry::Range(held_range)) = existing {
                    held.push(Walk::Range(held_range.to_lockstep_held()));
                    continue;
                }
                let from = format!("_fablockstep{seed}_from{index}");
                let to = format!("_fablockstep{seed}_to{index}");
                let by = format!("_fablockstep{seed}_by{index}");
                let (step_temp, is_exact_step) = emit_written_range_capture(
                    codegen,
                    start,
                    end,
                    *step,
                    Some(wide.held()),
                    &from,
                    &to,
                    &by,
                    writer,
                )?;
                let (stride, oversized_step) = match step_temp {
                    // A stride wider than UInt still admits the first member,
                    // but cannot advance within any representable distance.
                    Some(by) if is_exact_step => (
                        format!("(UInt(exactly: {by}) ?? UInt.max)"),
                        Some(format!("UInt(exactly: {by}) == nil")),
                    ),
                    Some(by) => (format!("UInt({by})"), None),
                    None => ("1".to_owned(), None),
                };
                held.push(Walk::Range(Held {
                    from,
                    to,
                    step: stride,
                    oversized_step,
                    endpoint: Endpoint::Written(*kind == HirRangeKind::Inclusive),
                    wide: *wide,
                    binder_swift: binder_swift.clone(),
                    descending: *descending,
                    implied_expr: None,
                }));
            }
            Source::Stored {
                temp,
                wide,
                binder_swift,
            } => {
                if let Some(super::product::HeldEntry::StoredRange {
                    temp,
                    wide,
                    binder_swift,
                }) = existing
                {
                    held.push(Walk::Range(stored_range_to_held(&temp, wide, binder_swift)));
                    continue;
                }
                emit_stored_range_capture(codegen, source, temp, writer)?;
                held.push(Walk::Range(stored_range_to_held(
                    temp,
                    *wide,
                    binder_swift.clone(),
                )));
            }
            Source::List { temp } => {
                if let Some(super::product::HeldEntry::Collection { temp }) = existing {
                    held.push(Walk::List(temp));
                    continue;
                }
                emit_list_capture(codegen, source, temp, writer)?;
                held.push(Walk::List(temp.clone()));
            }
        }
    }
    Ok(held)
}

/// Compare mixed heads with the same exact extent keys used by range-only
/// walks. A list count fits in UInt, but a full-width inclusive range can
/// contain UInt.max + 1 members and must not be clamped to a list-sized count.
/// Return the first list's count as the indexed walk bound.
fn emit_mixed_extent_checks(
    held: &[Walk],
    seed: u32,
    writer: &mut CodeWriter,
) -> Result<String, CodegenError> {
    let mut list_bound = None;
    let mut empties = Vec::with_capacity(held.len());
    let mut keys = Vec::with_capacity(held.len());
    for (axis, entry) in held.iter().enumerate() {
        let empty = format!("_fablockstep{seed}_empty{axis}");
        let key = format!("_fablockstep{seed}_key{axis}");
        let extent = match entry {
            Walk::Range(range) => extent_key(range),
            Walk::List(temp) => {
                let count = format!("_fablockstep{seed}_len{axis}");
                writer.writeln(&format!("let {count} = UInt({temp}.count)"));
                if list_bound.is_none() {
                    list_bound = Some(count.clone());
                }
                ExtentKey {
                    empty: format!("{count} == 0"),
                    count_less_one: format!("({count} == 0) ? 0 : {count} &- 1"),
                }
            }
        };
        writer.writeln(&format!("let {empty} = {}", extent.empty));
        writer.writeln(&format!("let {key}: UInt = {}", extent.count_less_one));
        empties.push(empty);
        keys.push(key);
    }
    for axis in 1..held.len() {
        writer.writeln(&format!(
            "if {} != {} || (!{} && {} != {}) {{ faberFail(\"iteration sources must have equal length\", 70) }}",
            empties[0], empties[axis], empties[0], keys[0], keys[axis]
        ));
    }
    list_bound
        .ok_or_else(|| CodegenError::not_yet("mixed lockstep requires a list".to_owned(), vec![]))
}

/// An axis's exact extent key for the all-range equal-length comparison:
/// whether the axis holds no members, and its member count minus one when it
/// does. The pair is exact at every width a range can reach: the widest
/// inclusive span holds exactly one more member than `UInt` can count, and
/// subtracting the one member every nonempty count has brings that largest
/// count back inside `UInt`, so comparing keys is comparing counts with no
/// clamp, wrap, or narrowing that could hide a difference or invent one.
struct ExtentKey {
    /// `true` when the axis holds no members at all.
    empty: String,
    /// The member count minus one, in `UInt`; read only when not empty.
    count_less_one: String,
}

/// The exact extent key of one held range: `count - 1` is the distance in the
/// taken direction, less one when the far bound is exclusive, divided by the
/// already-validated stride. Every formula guards its dividing distance on
/// the axis's emptiness, so a wrapped or directed distance never divides,
/// and an empty axis keeps a benign zero.
fn extent_key(h: &Held) -> ExtentKey {
    let from = &h.from;
    let to = &h.to;
    let stride = h.stride();
    let mut key = match &h.endpoint {
        // An implied zero start ascends only: a far bound below the start
        // holds no members, it never walks downward.
        Endpoint::Written(true) => ExtentKey {
            empty: format!("{from} > {to}"),
            count_less_one: format!(
                "(({from} <= {to}) ? ({dist}) / {stride} : 0)",
                dist = h.distance(true)
            ),
        },
        Endpoint::Written(false) => ExtentKey {
            empty: format!("{from} >= {to}"),
            count_less_one: format!(
                "(({from} < {to}) ? (({dist}) &- 1) / {stride} : 0)",
                dist = h.distance(true)
            ),
        },
        // A stored range reads its endpoint and implied tags at run time;
        // its implied tag keeps the walk ascending, so the same guards run
        // under whichever branch the tags select.
        Endpoint::Stored(tag) => {
            let incl = format!("{tag}.2");
            let divided =
                |distance: &str| format!("((({distance}) &- (({incl}) ? 0 : 1)) / {stride})");
            let bidirectional = format!(
                "((({incl}) || ({from} != {to})) ? {count} : 0)",
                count = divided(&format!(
                    "(({from} <= {to}) ? {up} : {down})",
                    up = h.distance(true),
                    down = h.distance(false)
                ))
            );
            let bidirectional_empty = format!("(!({incl}) && ({from} == {to}))");
            match &h.implied_expr {
                Some(expr) => ExtentKey {
                    empty: format!(
                        "(({expr}) ? (({incl}) ? {from} > {to} : {from} >= {to}) : {bidirectional_empty})"
                    ),
                    count_less_one: format!(
                        "(({expr}) ? ((({from} <= {to}) ? ((({incl}) || ({from} != {to})) ? {up_count} : 0) : 0) : {bidirectional})",
                        up_count = divided(&h.distance(true))
                    ),
                },
                None => ExtentKey {
                    empty: bidirectional_empty,
                    count_less_one: bidirectional,
                },
            }
        }
    };
    if let Some(large) = &h.oversized_step {
        key.count_less_one = format!("({large}) ? 0 : ({})", key.count_less_one);
    }
    key
}

/// Emit every axis's extent key and trap before the walk when any pair
/// differs. Keys are read only after every source entry is evaluated and
/// every written step is validated, and the comparison precedes the walk, so
/// a mismatch is program logic rather than truncation; two empty axes hold
/// equal keys and walk zero times together.
fn emit_extent_key_checks(held: &[&Held], seed: u32, writer: &mut CodeWriter) {
    let empties: Vec<String> = (0..held.len())
        .map(|axis| format!("_fablockstep{seed}_empty{axis}"))
        .collect();
    let keys: Vec<String> = (0..held.len())
        .map(|axis| format!("_fablockstep{seed}_key{axis}"))
        .collect();
    for (axis, h) in held.iter().enumerate() {
        let key = extent_key(h);
        writer.write("let ");
        writer.write(&empties[axis]);
        writer.write(" = ");
        writer.write(&key.empty);
        writer.newline();
        writer.write("let ");
        writer.write(&keys[axis]);
        writer.write(": UInt = ");
        writer.write(&key.count_less_one);
        writer.newline();
    }
    // A differing emptiness or a differing nonempty count is the same
    // mismatch, reported before the body like the list-companion trap.
    for axis in 1..held.len() {
        writer.write("if ");
        writer.write(&empties[0]);
        writer.write(" != ");
        writer.write(&empties[axis]);
        writer.write(" || (!");
        writer.write(&empties[0]);
        writer.write(" && ");
        writer.write(&keys[0]);
        writer.write(" != ");
        writer.write(&keys[axis]);
        writer.writeln(") { faberFail(\"iteration sources must have equal length\", 70) }");
    }
}

/// The walk's bound. An `Int` index converts the unsigned count exactly; a
/// count it cannot address is a program-logic trap, never a narrowing. A
/// list's count is exact and is used only after the extent-key checks succeed.
fn walk_bound(count: &str) -> String {
    format!(
        "(Int(exactly: {count}) ?? faberFailOr(\"iteration source length exceeds the index carrier\", 70))"
    )
}

/// Emit the indexed body using already captured sources and a checked bound.
#[allow(clippy::too_many_arguments)]
fn emit_walk(
    codegen: &SwiftCodegen<'_>,
    held: &[Walk],
    bound: &str,
    index: &str,
    bindings: &[(DefId, Symbol)],
    mutable: bool,
    block: &HirBlock,
    carried: Option<(&str, &HirExpression)>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let mut result = Ok(());
    writer.write(for_keyword(mutable));
    writer.write(index);
    writer.write(" in 0..<");
    writer.write(bound);
    writer.writeln(" {");
    writer.indented(|writer| {
        for ((binding, _), held_entry) in bindings.iter().zip(held) {
            writer.write(if mutable { "var " } else { "let " });
            writer.write(&codegen.resolve_def(*binding));
            writer.write(" = ");
            match held_entry {
                Walk::List(temp) => {
                    writer.write(temp);
                    writer.write("[");
                    writer.write(index);
                    writer.writeln("]");
                }
                Walk::Range(h) => {
                    let member = h.member(index);
                    let value = match h.binder_swift.as_deref() {
                        None => member,
                        Some(binder) if binder == h.wide.held() => member,
                        Some(binder) => format!("{binder}({member})"),
                    };
                    writer.write(&value);
                    writer.newline();
                }
            }
        }
        result = emit_body(codegen, block, carried, writer);
    });
    result?;
    writer.write("}");
    writer.newline();
    Ok(())
}

/// Emit the all-range walk over guarded offset cursors: every axis carries
/// an unsigned offset admitted per iteration against its exact distance
/// and advanced in a `defer`, so a `continue` still steps every axis and
/// the coordinate counter, a full-span axis keeps admitting its last
/// member (its distance is `UInt.max`, never a clamped count), and the
/// first iteration runs whenever every axis holds a member — a total
/// count is never computed, let alone narrowed to an index carrier.
#[allow(clippy::too_many_arguments)]
fn emit_cursor_walk(
    codegen: &SwiftCodegen<'_>,
    held: &[Walk],
    seed: u32,
    coordinates: &[(DefId, Symbol)],
    bindings: &[(DefId, Symbol)],
    mutable: bool,
    block: &HirBlock,
    carried: Option<(&str, &HirExpression)>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    let ranges: Vec<&Held> = held
        .iter()
        .filter_map(|entry| match entry {
            Walk::Range(range) => Some(range),
            Walk::List(_) => None,
        })
        .collect();
    debug_assert_eq!(ranges.len(), held.len());
    let run = format!("_fablockstep{seed}_run");
    let position = format!("_fablockstep{seed}_at");
    writer.write("var ");
    writer.write(&run);
    writer.writeln(" = true");
    let offsets: Vec<String> = (0..held.len())
        .map(|axis| format!("_fablockstep{seed}_off{axis}"))
        .collect();
    for offset in &offsets {
        writer.write("var ");
        writer.write(offset);
        writer.writeln(": UInt = 0");
    }
    // The coordinate counts iterations from zero like the MIR lowering's
    // coordinate local; it advances in the `defer` so a `continue` keeps
    // the count exact. It exists only when a coordinate binder needs it.
    let counted = !coordinates.is_empty();
    if counted {
        writer.write("var ");
        writer.write(&position);
        writer.writeln(" = 0");
    }
    writer.write("while ");
    writer.write(&run);
    writer.writeln(" {");
    let mut result = Ok(());
    writer.indented(|writer| {
        // The advance runs at body scope exit: a `break` may leave it
        // behind harmlessly, and a `continue` still takes the step.
        writer.writeln("defer {");
        writer.indented(|writer| {
            if counted {
                writer.write(&position);
                writer.writeln(" &+= 1");
            }
            for (axis, h) in ranges.iter().enumerate() {
                let offset = &offsets[axis];
                let prev = format!("_fablockstep{seed}_prev{axis}");
                for line in h.step_lines(&run, offset, &prev) {
                    writer.writeln(&line);
                }
            }
        });
        writer.writeln("}");
        // Admission decides the iteration: every axis must still hold a
        // member at its offset. The extent keys already proved the counts
        // equal, so the axes end together; the per-axis guard stays the
        // walk's full-width-exact shape.
        let admitted = offsets
            .iter()
            .zip(&ranges)
            .map(|(offset, h)| format!("({})", h.admits(offset)))
            .collect::<Vec<_>>()
            .join(" && ");
        writer.write("if !(");
        writer.write(&admitted);
        writer.writeln(") { break }");
        if counted {
            writer.write(if mutable { "var " } else { "let " });
            writer.write(&codegen.resolve_def(coordinates[0].0));
            writer.write(" = ");
            writer.write(&position);
            writer.newline();
        }
        for (axis, ((binding, _), h)) in bindings.iter().zip(&ranges).enumerate() {
            writer.write(if mutable { "var " } else { "let " });
            writer.write(&codegen.resolve_def(*binding));
            writer.write(" = ");
            let member = h.member_at_offset(&offsets[axis]);
            let value = match h.binder_swift.as_deref() {
                None => member,
                Some(binder) if binder == h.wide.held() => member,
                Some(binder) => format!("{binder}({member})"),
            };
            writer.write(&value);
            writer.newline();
        }
        result = emit_body(codegen, block, carried, writer);
    });
    result?;
    writer.writeln("}");
    Ok(())
}

fn emit_body(
    codegen: &SwiftCodegen<'_>,
    block: &HirBlock,
    carried: Option<(&str, &HirExpression)>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if let Some((name, value)) = carried {
        writer.write(name);
        writer.write(" = ");
        generate_expr(codegen, value, writer)?;
        writer.newline();
        Ok(())
    } else {
        generate_block_stmts(codegen, block, writer)
    }
}

/// Capture written reduction axes once, validate their strides, and compare
/// exact extents before exposing any iterator to the reduction body.
pub(super) fn generate_reduction_ranges(
    codegen: &SwiftCodegen<'_>,
    sources: &[HirExpression],
    seed: u32,
    range_name: &str,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if inf::needs_magnus(codegen, sources) {
        return inf::generate_reduction_ranges(codegen, sources, seed, range_name, writer);
    }
    let classified = classify_sources(codegen, sources, seed)?;
    if classified
        .iter()
        .any(|source| !matches!(source, Source::Written { .. }))
    {
        return Err(CodegenError::not_yet(
            "Swift reduction requires written ranges".to_owned(),
            vec![DiagnosticArg::new(
                "issue",
                "swift_reduction_source_unsupported",
            )],
        ));
    }
    codegen.uses_trap_helpers.set(true);
    let held = capture_entries(codegen, sources, &classified, seed, false, writer)?;
    let ranges: Vec<&Held> = held
        .iter()
        .filter_map(|entry| match entry {
            Walk::Range(range) => Some(range),
            Walk::List(_) => None,
        })
        .collect();
    emit_extent_key_checks(&ranges, seed, writer);
    for (axis, range) in ranges.iter().enumerate() {
        let name = if axis == 0 {
            range_name.to_owned()
        } else {
            format!("_fabreduce_join{seed}_{}", axis - 1)
        };
        let member = range.member_at_offset("state.offset");
        let ty = range.binder_swift.as_deref().unwrap_or(range.wide.held());
        writer.write(if axis == 0 { "let " } else { "var " });
        writer.write(&name);
        writer.write(" = sequence(state: (offset: UInt(0), run: true), next: { (state: inout (offset: UInt, run: Bool)) -> ");
        writer.write(ty);
        writer.write("? in if !state.run || !(");
        writer.write(&range.admits("state.offset"));
        writer.write(") { return nil }; let value = ");
        if ty == range.wide.held() {
            writer.write(&member);
        } else {
            writer.write(&format!("{ty}({member})"));
        }
        writer.write("; ");
        for line in range.step_lines("state.run", "state.offset", "previous") {
            writer.write(&line);
            writer.write("; ");
        }
        writer.write("return value })");
        if axis != 0 {
            writer.write(".makeIterator()");
        }
        writer.newline();
    }
    Ok(())
}

/// Emit a range-bearing lockstep walk. The caller has checked the arity and
/// classified the head as range-led; this walk holds every entry once and
/// validates written steps, compares exact extent keys under the equal-length
/// trap, and takes the guarded-cursor walk over equal-count axes — or, beside
/// a list companion, one shared index under the same trap.
#[allow(clippy::too_many_arguments)]
pub(super) fn generate_range_lockstep_walk(
    codegen: &SwiftCodegen<'_>,
    sources: &[HirExpression],
    coordinates: &[(DefId, Symbol)],
    bindings: &[(DefId, Symbol)],
    mutable: bool,
    block: &HirBlock,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    generate_range_lockstep_body(
        codegen,
        sources,
        coordinates,
        bindings,
        mutable,
        block,
        None,
        writer,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn generate_range_lockstep_body(
    codegen: &SwiftCodegen<'_>,
    sources: &[HirExpression],
    coordinates: &[(DefId, Symbol)],
    bindings: &[(DefId, Symbol)],
    mutable: bool,
    block: &HirBlock,
    carried: Option<(&str, &HirExpression)>,
    writer: &mut CodeWriter,
) -> Result<(), CodegenError> {
    if inf::needs_magnus(codegen, sources) {
        if carried.is_some() {
            return Err(radix_codegen_shared::carried_reduce_target_unsupported_named("swift"));
        }
        return inf::generate(
            codegen,
            sources,
            coordinates,
            bindings,
            mutable,
            block,
            writer,
        );
    }
    let seed = bindings[0].0.0;
    let classified = classify_sources(codegen, sources, seed)?;

    // An all-range head compares exact extent keys and traps on a mismatch
    // before the walk, then walks guarded cursors; equal keys — including
    // two empty axes — walk together. A list companion keeps its count
    // comparison, trap, and shared index walk. Every source's bounds and
    // written stride were already evaluated and validated before any key
    // is read.
    let all_ranges = classified
        .iter()
        .all(|source| !matches!(source, Source::List { .. }));

    // The mismatch is a Faber program-logic trap, not a Swift collection
    // precondition. Mark the helper even when a case happens to be statically
    // equal length: the same generated code handles runtime-sized inputs.
    codegen.uses_trap_helpers.set(true);
    writer.writeln("do {");
    let mut result = Ok(());
    writer.indented(|writer| {
        result = (|| {
            let held = capture_entries(
                codegen,
                sources,
                &classified,
                seed,
                carried.is_none(),
                writer,
            )?;
            if all_ranges {
                let ranges: Vec<&Held> = held
                    .iter()
                    .filter_map(|entry| match entry {
                        Walk::Range(range) => Some(range),
                        Walk::List(_) => None,
                    })
                    .collect();
                emit_extent_key_checks(&ranges, seed, writer);
                return emit_cursor_walk(
                    codegen,
                    &held,
                    seed,
                    coordinates,
                    bindings,
                    mutable,
                    block,
                    carried,
                    writer,
                );
            }
            // A list leads the shared index; its companions' counts only
            // feed the mismatch trap, which fires before the bound is read.
            let list_count = emit_mixed_extent_checks(&held, seed, writer)?;
            let index = coordinates.first().map_or_else(
                || format!("_fablockstep{seed}_index"),
                |(def, _)| codegen.resolve_def(*def).into_owned(),
            );
            let bound = walk_bound(&list_count);
            emit_walk(
                codegen, &held, &bound, &index, bindings, mutable, block, carried, writer,
            )
        })();
    });
    result?;
    writer.write("}");
    writer.newline();
    Ok(())
}

#[cfg(test)]
#[path = "lockstep_stored_implied_test.rs"]
mod lockstep_stored_implied_test;
