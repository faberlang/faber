//! Capability report: the named operations a [`Program`] requires and what a consumer [`Target`] lacks.
//!
//! Validation does not consult this module. A consumer calls [`report`] with its own target.
//! There is no `Intrinsic` or `TargetOp` escape hatch.

use crate::ir::{IntBinOp, IntOvfOp, Op};
use crate::program::Program;
use crate::target::{Target, TargetId};
use crate::types::Ty;
use std::collections::BTreeSet;
use std::fmt;

/// A named operation or type family that a CPU backend may or may not lower.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Feature {
    /// 64-bit integer scalar values and operations (`Ty::I64`).
    Int64,
    /// Hardware or lowered integer division/remainder (`sdiv.floor`, `srem.floor`, `udiv`, `urem`).
    IntDiv,
    /// IEEE binary32 scalar values and operations (`Ty::F32`).
    Float32,
    /// IEEE binary64 scalar values and operations (`Ty::F64`).
    Float64,
    /// Native or legalized 128-bit integer arithmetic (used in cold exact-arithmetic replay).
    I128Arith,
    /// Explicit fused multiply-add ([`Op::Fma`]).
    Fma,
    /// Fixed 128-bit SIMD vector values ([`Ty::V128`]).
    Simd128,
    /// Two-value register returns for [`crate::types::CallConv::FaberFast`] (`⇥` error channel).
    MultiReturn,
    /// Atomic memory operations ([`Op::Atomic`]).
    Atomics,
    /// First-class saturating integer arithmetic ([`Op::IntBinSat`]).
    SaturatingArith,
    /// Native or lowered 64-bit overflow-checked multiplication (`smul.ovf`/`umul.ovf` on `i64`).
    ///
    /// Lowering always emits the op. A consumer that cannot lower it omits this feature and
    /// [`report`] names the gap; validation still accepts the program.
    MulOvf64,
    /// First-class function address materialization ([`Op::FuncAddr`]).
    FuncAddr,
}

impl Feature {
    /// All named LIR features in canonical order.
    pub const fn all() -> &'static [Self] {
        &[
            Self::Atomics,
            Self::Float32,
            Self::Float64,
            Self::Fma,
            Self::FuncAddr,
            Self::I128Arith,
            Self::Int64,
            Self::IntDiv,
            Self::MulOvf64,
            Self::MultiReturn,
            Self::SaturatingArith,
            Self::Simd128,
        ]
    }

    /// Stable feature name used in capability reports and diagnostics.
    pub const fn name(self) -> &'static str {
        match self {
            Self::Int64 => "int-64",
            Self::IntDiv => "int-div",
            Self::Float32 => "float-32",
            Self::Float64 => "float-64",
            Self::I128Arith => "i128-arith",
            Self::Fma => "fma",
            Self::Simd128 => "simd-128",
            Self::MultiReturn => "multi-return",
            Self::Atomics => "atomics",
            Self::SaturatingArith => "saturating-arith",
            Self::MulOvf64 => "mul-ovf-64",
            Self::FuncAddr => "func-addr",
        }
    }

    /// Canonical versioned feature tag used in `(requires (...))` envelopes.
    pub const fn tag(self) -> &'static str {
        match self {
            Self::Int64 => "int-64-v1",
            Self::IntDiv => "int-div-v1",
            Self::Float32 => "float-32-v1",
            Self::Float64 => "float-64-v1",
            Self::I128Arith => "i128-arith-v1",
            Self::Fma => "fma-v1",
            Self::Simd128 => "simd-128-v1",
            Self::MultiReturn => "multi-return-v1",
            Self::Atomics => "atomics-v1",
            Self::SaturatingArith => "saturating-arith-v1",
            Self::MulOvf64 => "mul-ovf-64-v1",
            Self::FuncAddr => "func-addr-v1",
        }
    }

    /// Parse a canonical versioned feature tag back into its [`Feature`].
    pub fn from_tag(tag: &str) -> Option<Self> {
        match tag {
            "int-64-v1" => Some(Self::Int64),
            "int-div-v1" => Some(Self::IntDiv),
            "float-32-v1" => Some(Self::Float32),
            "float-64-v1" => Some(Self::Float64),
            "i128-arith-v1" => Some(Self::I128Arith),
            "fma-v1" => Some(Self::Fma),
            "simd-128-v1" => Some(Self::Simd128),
            "multi-return-v1" => Some(Self::MultiReturn),
            "atomics-v1" => Some(Self::Atomics),
            "saturating-arith-v1" => Some(Self::SaturatingArith),
            "mul-ovf-64-v1" => Some(Self::MulOvf64),
            "func-addr-v1" => Some(Self::FuncAddr),
            _ => None,
        }
    }
}

impl fmt::Display for Feature {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One capability requirement discovered in a [`Program`].
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Requirement {
    pub feature: Feature,
    pub context: String,
}

/// Result of checking a [`Program`]'s requirements against a [`Target`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CapabilityReport {
    pub target: TargetId,
    pub required: Vec<Requirement>,
    pub missing: Vec<Requirement>,
}

impl Requirement {
    /// `name (context)`.
    pub fn render(&self) -> String {
        format!("{} ({})", self.feature.name(), self.context)
    }
}

impl CapabilityReport {
    /// Returns `true` when every required feature is supported by the target.
    pub fn is_supported(&self) -> bool {
        self.missing.is_empty()
    }

    /// One `needs:` line, then `supported on <target>` or `missing on <target>: ...`.
    pub fn render(&self) -> String {
        let join = |list: &[Requirement]| {
            list.iter()
                .map(Requirement::render)
                .collect::<Vec<_>>()
                .join(", ")
        };
        let mut out = format!(
            "needs: {}\n",
            if self.required.is_empty() {
                "nothing named".to_owned()
            } else {
                join(&self.required)
            }
        );
        if self.missing.is_empty() {
            out.push_str(&format!("supported on {}\n", self.target));
        } else {
            out.push_str(&format!(
                "missing on {}: {}\n",
                self.target,
                join(&self.missing)
            ));
        }
        out
    }
}

fn note_ty(ty: Ty, ctx: &str, out: &mut BTreeSet<Requirement>) {
    let feature = match ty {
        Ty::I64 => Some(Feature::Int64),
        Ty::I128 => Some(Feature::I128Arith),
        Ty::F32 => Some(Feature::Float32),
        Ty::F64 => Some(Feature::Float64),
        Ty::V128(_) => Some(Feature::Simd128),
        Ty::I8 | Ty::I16 | Ty::I32 | Ty::Ptr => None,
    };
    if let Some(feature) = feature {
        out.insert(Requirement {
            feature,
            context: ctx.to_owned(),
        });
    }
}

/// Walk `program` and collect every [`Requirement`] it depends on.
pub fn required(program: &Program) -> Vec<Requirement> {
    let mut reqs = BTreeSet::new();

    for import in &program.imports {
        for &ty in &import.sig.params {
            note_ty(ty, &format!("import {}", import.name), &mut reqs);
        }
        for &ty in &import.sig.rets {
            note_ty(ty, &format!("import {}", import.name), &mut reqs);
        }
    }

    for func in &program.functions {
        if func.sig.rets.len() > 1 {
            reqs.insert(Requirement {
                feature: Feature::MultiReturn,
                context: format!("fn {}", func.name),
            });
        }
        for &ty in &func.sig.params {
            note_ty(ty, &format!("fn {}", func.name), &mut reqs);
        }
        for &ty in &func.sig.rets {
            note_ty(ty, &format!("fn {}", func.name), &mut reqs);
        }
        for block in &func.blocks {
            for &(_, ty) in &block.params {
                note_ty(ty, &format!("fn {}", func.name), &mut reqs);
            }
            for inst in &block.insts {
                for &(_, ty) in &inst.results {
                    note_ty(ty, &format!("fn {}", func.name), &mut reqs);
                }
                match &inst.op {
                    Op::IntBin {
                        op:
                            IntBinOp::SDivFloor | IntBinOp::SRemFloor | IntBinOp::UDiv | IntBinOp::URem,
                        ..
                    } => {
                        reqs.insert(Requirement {
                            feature: Feature::IntDiv,
                            context: format!("fn {}", func.name),
                        });
                    }
                    Op::Fma { .. } => {
                        reqs.insert(Requirement {
                            feature: Feature::Fma,
                            context: format!("fn {}", func.name),
                        });
                    }
                    Op::IntBinOvf {
                        op: IntOvfOp::SMulOvf | IntOvfOp::UMulOvf,
                        ..
                    } if matches!(
                        inst.results.first().map(|(_, ty)| *ty),
                        Some(Ty::I64 | Ty::I128)
                    ) =>
                    {
                        reqs.insert(Requirement {
                            feature: Feature::MulOvf64,
                            context: format!("fn {}", func.name),
                        });
                    }
                    Op::IntBinSat { .. } => {
                        reqs.insert(Requirement {
                            feature: Feature::SaturatingArith,
                            context: format!("fn {}", func.name),
                        });
                    }
                    Op::CallIndirect { sig, .. } => {
                        let ctx = format!("fn {} (call.indirect)", func.name);
                        if sig.rets.len() > 1 {
                            reqs.insert(Requirement {
                                feature: Feature::MultiReturn,
                                context: ctx.clone(),
                            });
                        }
                        for &ty in &sig.params {
                            note_ty(ty, &ctx, &mut reqs);
                        }
                        for &ty in &sig.rets {
                            note_ty(ty, &ctx, &mut reqs);
                        }
                    }
                    Op::Atomic { .. } => {
                        reqs.insert(Requirement {
                            feature: Feature::Atomics,
                            context: format!("fn {}", func.name),
                        });
                    }
                    Op::FuncAddr(_) => {
                        reqs.insert(Requirement {
                            feature: Feature::FuncAddr,
                            context: format!("fn {}", func.name),
                        });
                    }
                    Op::Load { ty, .. } | Op::Convert { dst: ty, .. } => {
                        note_ty(*ty, &format!("fn {}", func.name), &mut reqs);
                    }
                    _ => {}
                }
            }
        }
    }

    reqs.into_iter().collect()
}

/// Return the minimal, sorted, deduplicated canonical feature tags required by `program`.
pub fn required_feature_tags(program: &Program) -> Vec<String> {
    let mut tags = BTreeSet::new();
    for req in required(program) {
        tags.insert(req.feature.tag().to_owned());
    }
    tags.into_iter().collect()
}

/// Check `program`'s required features against `target`.
pub fn report(program: &Program, target: &Target) -> CapabilityReport {
    let reqs = required(program);
    let missing = reqs
        .iter()
        .filter(|req| !target.supports(req.feature))
        .cloned()
        .collect();
    CapabilityReport {
        target: target.id.clone(),
        required: reqs,
        missing,
    }
}
