//! Matrix fragments for the MSL KIR printer: `simdgroup_float8x8` and `simdgroup_half8x8`.
//!
//! The target table supports `f32` and `f16` inputs with `f32` accumulation
//! at shape `8x8x8`, with exact input precision. A fragment is a register tile owned by
//! the whole SIMD group, so every statement here runs under subgroup-uniform
//! control flow (a builder keeps fragments out of lane-varying branches).
//! `FragFill` starts an accumulator, `FragLoad` is `simdgroup_load` (with the
//! `transpose` flag as `transpose_matrix`), `FragStore` is `simdgroup_store`
//! and `TileMma` is `simdgroup_multiply_accumulate`, whose accumulation order
//! is the hardware's (target-defined, within the kernel tolerance). Any other
//! element type or shape is refused by name, and so is a store of a fragment
//! to anything but an `f32` element.

use super::*;
use radix_kir::{FragId, FragShape, FragmentSpec};

/// The one fragment shape the Metal row has.
const SHAPE: FragShape = FragShape { m: 8, n: 8, k: 8 };

fn name(frag: FragId) -> String {
    format!("kir_frag{}", frag.0)
}

fn admit(spec: FragmentSpec) -> Result<(), PrintError> {
    if !matches!(spec.elem, ScalarType::F32 | ScalarType::F16) || spec.shape != SHAPE {
        return Err(not_yet(format!(
            "a {} {}x{}x{} fragment (Metal has f32 and f16 8x8x8)",
            spec.elem, spec.shape.m, spec.shape.n, spec.shape.k
        )));
    }
    Ok(())
}

impl KernelPrinter<'_> {
    /// Whether this is `frag`'s first definition in sight. A fragment is one
    /// register tile: defining it again (a fill or load under a branch, say)
    /// writes the variable its first definition declared, so a store or
    /// multiply after the branch reads the right tile on every path. The first
    /// definition declares it in the block it is printed in.
    fn declares_fragment(&mut self, frag: FragId) -> bool {
        if self.frag_scopes.iter().any(|scope| scope.contains(&frag)) {
            return false;
        }
        if let Some(scope) = self.frag_scopes.last_mut() {
            scope.insert(frag);
        }
        true
    }

    /// The address of a fragment's memory: a pointer to the place's element,
    /// and its element type.
    fn fragment_pointer(
        &mut self,
        place: &Place,
        expected: Ty,
    ) -> Result<(String, Ty), PrintError> {
        if matches!(place, Place::Private { .. }) {
            return Err(not_yet("a fragment in private memory"));
        }
        let (lvalue, elem) = self.place(place)?;
        if elem != expected {
            return Err(not_yet(format!(
                "a fragment access to a {} element",
                elem.name()
            )));
        }
        Ok((format!("&{lvalue}"), elem))
    }

    pub(super) fn frag_fill(
        &mut self,
        frag: FragId,
        spec: FragmentSpec,
        value: &Expr,
    ) -> Result<(), PrintError> {
        admit(spec)?;
        let (text, ty) = self.expr(value)?;
        if ty != Ty::F32 {
            return Err(not_yet("a fragment fill that is not an f32"));
        }
        let declaration = if self.declares_fragment(frag) {
            "simdgroup_float8x8 "
        } else {
            ""
        };
        self.line(&format!(
            "{declaration}{} = make_filled_simdgroup_matrix<float, 8>({text});",
            name(frag)
        ));
        Ok(())
    }

    pub(super) fn frag_load(
        &mut self,
        frag: FragId,
        spec: FragmentSpec,
        from: &Place,
        pitch: &Expr,
        transpose: bool,
    ) -> Result<(), PrintError> {
        admit(spec)?;
        let elem = if spec.elem == ScalarType::F16 {
            Ty::F16
        } else {
            Ty::F32
        };
        let (pointer, _) = self.fragment_pointer(from, elem)?;
        let (pitch, pitch_ty) = self.expr(pitch)?;
        if !pitch_ty.is_integer() {
            return Err(internal("a fragment pitch that is not an integer"));
        }
        let id = name(frag);
        if self.declares_fragment(frag) {
            let kind = if spec.elem == ScalarType::F16 {
                "half"
            } else {
                "float"
            };
            self.line(&format!("simdgroup_{kind}8x8 {id};"));
        }
        let origin = if transpose {
            ", ulong2(0, 0), true"
        } else {
            ""
        };
        self.line(&format!(
            "simdgroup_load({id}, {pointer}, (ulong)({pitch}){origin});"
        ));
        Ok(())
    }

    pub(super) fn frag_store(
        &mut self,
        frag: FragId,
        to: &Place,
        pitch: &Expr,
        epilogue: Option<&radix_kir::FragEpilogue>,
    ) -> Result<(), PrintError> {
        let (pointer, _) = self.fragment_pointer(to, Ty::F32)?;
        let (pitch_text, pitch_ty) = self.expr(pitch)?;
        if !pitch_ty.is_integer() {
            return Err(internal("a fragment pitch that is not an integer"));
        }
        // Translate the KIR epilogue's places/expressions to MSL lvalues; the
        // owned texts outlive the `store_lines` call below.
        let ptr = |printer: &mut Self, place: &Place| -> Result<String, PrintError> {
            Ok(format!("&{}", printer.place(place)?.0))
        };
        let (bias_text, ba_text, bb_text, residual_text, scale_text);
        let translated = match epilogue {
            None => None,
            Some(radix_kir::FragEpilogue::Silu) => Some(FragEpilogue::Silu),
            Some(radix_kir::FragEpilogue::Bias { place }) => {
                bias_text = ptr(self, place)?;
                Some(FragEpilogue::Bias { bias: &bias_text })
            }
            Some(radix_kir::FragEpilogue::BiasSilu { place }) => {
                bias_text = ptr(self, place)?;
                Some(FragEpilogue::BiasSilu { bias: &bias_text })
            }
            Some(radix_kir::FragEpilogue::ScaledResidual { residual, scale }) => {
                residual_text = ptr(self, residual)?;
                scale_text = self.expr(scale)?.0;
                Some(FragEpilogue::ScaledResidual {
                    residual: &residual_text,
                    pitch: &pitch_text,
                    scale: &scale_text,
                })
            }
            Some(radix_kir::FragEpilogue::PairedSwiGLU {
                gate,
                bias_a,
                bias_b,
            }) => {
                ba_text = match bias_a {
                    Some(pl) => Some(ptr(self, pl)?),
                    None => None,
                };
                bb_text = match bias_b {
                    Some(pl) => Some(ptr(self, pl)?),
                    None => None,
                };
                Some(FragEpilogue::PairedSwiGLU {
                    gate: *gate,
                    bias_a: ba_text.as_deref(),
                    bias_b: bb_text.as_deref(),
                })
            }
            Some(radix_kir::FragEpilogue::PairedGlu {
                gate,
                bias_a,
                bias_b,
            }) => {
                ba_text = match bias_a {
                    Some(pl) => Some(ptr(self, pl)?),
                    None => None,
                };
                bb_text = match bias_b {
                    Some(pl) => Some(ptr(self, pl)?),
                    None => None,
                };
                Some(FragEpilogue::PairedGlu {
                    gate: *gate,
                    bias_a: ba_text.as_deref(),
                    bias_b: bb_text.as_deref(),
                })
            }
        };
        for line in store_lines(
            &name(frag),
            translated,
            StoreElem::F32,
            &pointer,
            &pitch_text,
        ) {
            self.line(&line);
        }
        Ok(())
    }

    pub(super) fn tile_mma(
        &mut self,
        spec: FragmentSpec,
        a: FragId,
        b: FragId,
        acc: FragId,
    ) -> Result<(), PrintError> {
        admit(spec)?;
        let acc = name(acc);
        self.line(&format!(
            "simdgroup_multiply_accumulate({acc}, {}, {}, {acc});",
            name(a),
            name(b)
        ));
        Ok(())
    }
}

/// A register-level GEMM epilogue applied to an accumulator fragment before its store.
///
/// Every variant works on the thread's own element slice of the fragment, so the two fragments
/// of a paired product must share one distribution (the same subgroup, shape and tile): the
/// gate's element `(i, j)` is then the accumulator's element `(i, j)`. Tile operands name
/// Metal lvalues already positioned at the tile's origin: `bias` is its first bias element
/// (`bias + n0`), `residual` its first element (`residual + m0 * pitch + n0`), and `scale`
/// a scalar `float`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FragEpilogue<'a> {
    /// `acc = acc + bias`.
    Bias {
        /// First bias element of the tile's columns.
        bias: &'a str,
    },
    /// `acc = silu(acc + bias)`: the bias is applied before the activation.
    BiasSilu {
        /// First bias element of the tile's columns.
        bias: &'a str,
    },
    /// `acc = silu(acc)`.
    Silu,
    /// `residual[m, n] = residual[m, n] + scale * acc[m, n]`, accumulated in `f32`.
    ScaledResidual {
        /// First residual element of the tile.
        residual: &'a str,
        /// Residual row pitch, in elements.
        pitch: &'a str,
        /// Applied to the accumulator before the accumulate.
        scale: &'a str,
    },
    /// `acc = silu(acc) * gate`.
    PairedSwiGLU {
        /// The gating accumulator.
        gate: FragId,
        /// Optional bias of the gated accumulator (`acc + bias_a`), applied first.
        bias_a: Option<&'a str>,
        /// Optional bias of the gating accumulator, applied before the product.
        bias_b: Option<&'a str>,
    },
    /// `acc = acc * sigmoid(gate)`.
    PairedGlu {
        /// The gating accumulator.
        gate: FragId,
        /// Optional bias of the linear accumulator, applied first.
        bias_a: Option<&'a str>,
        /// Optional bias of the gating accumulator, applied before the sigmoid.
        bias_b: Option<&'a str>,
    },
}

/// The element the fused store writes. The accumulator is `f32`; an `f16` store narrows
/// each element after the epilogue.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StoreElem {
    /// `float`.
    F32,
    /// `half`.
    F16,
}

const FRAGMENT_ROWS: u8 = SHAPE.m;
const FRAGMENT_COLUMNS: u8 = SHAPE.n;

/// `bias` loaded as the tile's eight bias columns, once for every row.
fn bias_line(bias: &str) -> String {
    bias_named_line("b", bias)
}

fn bias_named_line(var: &str, bias: &str) -> String {
    let elements = (0..FRAGMENT_COLUMNS)
        .map(|j| format!("({bias})[{j}]"))
        .collect::<Vec<_>>()
        .join(", ");
    format!("    float8 {var} = float8({elements});")
}

/// The Metal statements of `epilogue` over the fragment named `acc`: the bias, activation,
/// paired product or residual accumulate on the thread's `float8` slice of each of the eight
/// rows, in row order.
pub fn epilogue_lines<'a>(acc: &str, epilogue: FragEpilogue<'a>) -> Vec<String> {
    // Scaled residual goes through a fragment load-modify-store so the
    // simdgroup handles element ownership; a per-thread pointer would race.
    if let FragEpilogue::ScaledResidual {
        residual,
        pitch,
        scale,
    } = epilogue
    {
        let tmp = format!("{acc}_r");
        return vec![
            format!("simdgroup_float8x8 {tmp};"),
            format!("simdgroup_load({tmp}, {residual}, (ulong)({pitch}));"),
            format!("for (uint i = 0; i < {FRAGMENT_ROWS}; i++) {{"),
            format!("    {tmp}[i] += ({scale}) * {acc}[i];"),
            "}".to_owned(),
            format!("simdgroup_store({tmp}, {residual}, (ulong)({pitch}));"),
        ];
    }
    let mut lines = Vec::new();
    if let FragEpilogue::PairedSwiGLU {
        bias_a: Some(bias), ..
    }
    | FragEpilogue::PairedGlu {
        bias_a: Some(bias), ..
    } = epilogue
    {
        lines.push(bias_named_line("ba", bias));
    }
    if let FragEpilogue::PairedSwiGLU {
        bias_b: Some(bias), ..
    }
    | FragEpilogue::PairedGlu {
        bias_b: Some(bias), ..
    } = epilogue
    {
        lines.push(bias_named_line("bb", bias));
    }
    match epilogue {
        FragEpilogue::Bias { bias } | FragEpilogue::BiasSilu { bias } => {
            lines.push(bias_line(bias));
        }
        _ => {}
    }
    lines.push(format!("for (uint i = 0; i < {FRAGMENT_ROWS}; i++) {{"));
    lines.push(format!("    float8 v = {acc}[i];"));
    let gate_lines = |gate: FragId| vec![format!("    float8 g = {}[i];", name(gate))];
    match epilogue {
        FragEpilogue::Silu => lines.push(format!("    {acc}[i] = v / (1.0f + exp(-v));")),
        FragEpilogue::Bias { .. } => lines.push(format!("    {acc}[i] = v + b;")),
        FragEpilogue::BiasSilu { .. } => {
            lines.push("    v = v + b;".to_owned());
            lines.push(format!("    {acc}[i] = v / (1.0f + exp(-v));"));
        }
        FragEpilogue::ScaledResidual { .. } => {} // handled above via fragment load-modify-store
        FragEpilogue::PairedSwiGLU {
            gate,
            bias_a,
            bias_b,
        } => {
            if bias_a.is_some() {
                lines.push("    v = v + ba;".to_owned());
            }
            lines.extend(gate_lines(gate));
            if bias_b.is_some() {
                lines.push("    g = g + bb;".to_owned());
            }
            lines.push(format!("    {acc}[i] = (v / (1.0f + exp(-v))) * g;"));
        }
        FragEpilogue::PairedGlu {
            gate,
            bias_a,
            bias_b,
        } => {
            if bias_a.is_some() {
                lines.push("    v = v + ba;".to_owned());
            }
            lines.extend(gate_lines(gate));
            if bias_b.is_some() {
                lines.push("    g = g + bb;".to_owned());
            }
            lines.push(format!("    {acc}[i] = v * (1.0f / (1.0f + exp(-g)));"));
        }
    }
    lines.push("}".to_owned());
    lines
}

/// The Metal statements that apply `epilogue` to the fragment `acc` and store it to the place
/// whose first element is `to`, with row pitch `pitch` in elements. A residual accumulate is
/// its own store (the residual is read and written in place), so it emits no `simdgroup_store`;
/// an `f16` store converts the thread's slices into a `half8` fragment first.
pub fn store_lines<'a>(
    acc: &str,
    epilogue: Option<FragEpilogue<'a>>,
    elem: StoreElem,
    to: &str,
    pitch: &str,
) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(epilogue) = epilogue {
        lines.extend(epilogue_lines(acc, epilogue));
        if let FragEpilogue::ScaledResidual { .. } = epilogue {
            return lines;
        }
    }
    if elem == StoreElem::F16 {
        let half = half_name(acc);
        lines.push(format!("simdgroup_half8x8 {half};"));
        lines.push(format!("for (uint i = 0; i < {FRAGMENT_ROWS}; i++) {{"));
        lines.push(format!("    {half}[i] = half8({acc}[i]);"));
        lines.push("}".to_owned());
        lines.push(format!("simdgroup_store({half}, {to}, (ulong)({pitch}));"));
        return lines;
    }
    lines.push(format!("simdgroup_store({acc}, {to}, (ulong)({pitch}));"));
    lines
}

/// The half fragment a narrowed store of `acc` writes.
fn half_name(acc: &str) -> String {
    format!("{acc}_h")
}
