//! The hardware-ordered fold for the MSL KIR printer.

use super::*;

impl KernelPrinter<'_> {
    /// A `Target`-order `Sum` over `f32` on one SIMD group: lane `l` adds
    /// elements `l, l + S, l + 2S, ...` ascending into one register, then
    /// `simd_sum` combines the lanes in the hardware's order; every lane
    /// reads the result.
    pub(super) fn hardware_fold(&mut self, fold: &Fold) -> Result<(), PrintError> {
        if fold.scope != FoldScope::Subgroup {
            return Err(not_yet(format!(
                "a hardware-ordered {} fold (subgroup folds only)",
                fold.scope.name()
            )));
        }
        if fold.op != FoldOp::Sum || Ty::of_scalar(fold.ty)? != Ty::F32 {
            return Err(not_yet("a hardware-ordered fold other than an f32 sum"));
        }
        let id = self.folds;
        self.folds += 1;
        let count = self.size(&fold.domain.count)?;
        let simd = self.simd;
        let element = format!("v{}", fold.domain.index.0);
        self.var_types.insert(fold.domain.index, Ty::U32);
        let value = format!("f{id}_v0");
        self.line(&format!("float {value} = 0.0f;"));
        let base = format!("f{id}_base");
        self.line(&format!(
            "for (uint {base} = 0u; {base} < {count}; {base} += {simd}u) {{"
        ));
        self.depth += 1;
        self.line(&format!("const uint {element} = {base} + kir_sl;"));
        self.line(&format!("if ({element} < {count}) {{"));
        self.depth += 1;
        let (text, ty) = self.expr(&fold.domain.elem)?;
        if ty != Ty::F32 {
            return Err(internal("a fold element of a different type than the fold"));
        }
        self.line(&format!("{value} = {value} + {text};"));
        self.depth -= 1;
        self.line("}");
        self.depth -= 1;
        self.line("}");
        let result = format!("v{}", fold.result.0);
        self.line(&format!("const float {result} = simd_sum({value});"));
        self.var_types.insert(fold.result, Ty::F32);
        Ok(())
    }
}
