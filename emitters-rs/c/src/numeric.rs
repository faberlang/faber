//! Integer receiver-method emission, separate from operators in `expr.rs` and floats in `float.rs`.
//!
//! `expr.rs` supplies a lowered integer receiver, its analyzed `TypeId`, and method/argument HIR
//! from the same type table and interner. Its dispatch admits ordinary and sized integers here,
//! not modular words, saturating words, raw bits, or decimals. The shared intrinsic catalog selects
//! absolute value, sign, minimum, and maximum; power is selected by the `potentia` spelling after
//! catalog lookup. This module returns exact-form C operands and records nonallocating
//! integer-helper support. Narrowing belongs to a later store, not the receiver's declared width.
//!
//! `runtime/c/faber.h` computes these operations with the runner's integer method behavior: the
//! `i64::MIN` absolute-value result remains in the signed `int` cell. Power uses checked repeated
//! squaring; negative exponents abort and overflow traps in the generated program. Unsupported methods, argument forms, or noninteger operands return
//! `CodegenError` during emission. Helper requests and temporary claims are pass-local and are not
//! rolled back after a later error. This module performs no constant folding, file I/O, or tool
//! execution. `lib.rs` assembles the returned expressions with the selected runtime header.

use crate::Emitter;
use crate::error::{not_yet, unsupported};
use crate::expr::{Operand, Value, wrap};
use crate::helpers::Helper;
use radix_codegen_shared::CodegenError;
use radix_hir::HirCallArg;
use radix_intrinsics::IntrinsicMirKind;
use radix_lexer::Symbol;
use radix_types::{MirCollectionOp, TypeId};

impl Emitter<'_> {
    /// Emit a supported method on a lowered integer receiver using the intrinsic catalog.
    /// `receiver_ty` and `method` must belong to this emitter's type table and symbol catalog,
    /// and describe the supplied operand. Requires an integer read form and positional,
    /// unspread, unmarked arguments. Results are exact intermediates, not stored cells;
    /// binary methods sequence receiver and argument effects before the helper call. Even sign
    /// returns `Value::Exact` although its mathematical range is only -1 through 1; the result
    /// carries no constant-fold or stored-width proof. Method spelling is the resolved intrinsic
    /// symbol, not a reader-locale keyword to translate here.
    ///
    /// # Errors
    /// Rejects catalog misses, noninteger receivers, unsupported methods, argument modifiers,
    /// bad binary arity, and noninteger arguments. Operand/sequencing errors propagate.
    pub(crate) fn int_method(
        &mut self,
        receiver: Operand,
        receiver_ty: TypeId,
        method: Symbol,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let name = self.names.resolve_symbol(method).to_owned();
        let lookup_name = if name == "__faber_glyph_power:direct" {
            "power"
        } else {
            &name
        };
        let Some(entry) = radix_intrinsics::lookup_method_for_type_id(
            receiver_ty,
            self.types,
            lookup_name,
            args.len(),
        ) else {
            return Err(not_yet("method call"));
        };
        if !receiver.is_integer() {
            return Err(unsupported("integer method on a non-integer"));
        }
        if args
            .iter()
            .any(|arg| arg.name.is_some() || arg.spread || arg.marker.is_some())
        {
            return Err(not_yet("named, spread, or marked argument"));
        }
        let effect = receiver.effect;
        // Catalog admission still applies to power: the spelling fallback is not permission
        // to emit an unknown method merely because it has an integer receiver.
        match entry.mir_kind {
            IntrinsicMirKind::Collection(MirCollectionOp::Absolute) => {
                self.support.need(Helper::IntMethod);
                Ok(Self::exact_call("faber_abs", &receiver, effect))
            }
            IntrinsicMirKind::Collection(MirCollectionOp::Signum) => {
                self.support.need(Helper::IntMethod);
                Ok(Self::exact_call("faber_sign", &receiver, effect))
            }
            IntrinsicMirKind::Collection(MirCollectionOp::Minimum | MirCollectionOp::Maximum) => {
                let minimum =
                    entry.mir_kind == IntrinsicMirKind::Collection(MirCollectionOp::Minimum);
                self.int_binary_method(receiver, effect, minimum, args)
            }
            _ => Err(not_yet(
                "failable scalar arithmetic or unsupported integer method",
            )),
        }
    }

    /// Form an exact-result call to a unary runtime helper without registering support.
    /// The caller chooses a compatible helper, registers `IntMethod`, and supplies the effect
    /// flag to carry; this neither validates the operand nor folds a constant receiver.
    fn exact_call(helper: &str, receiver: &Operand, effect: bool) -> Operand {
        Operand::new(format!("{helper}({})", receiver.text), Value::Exact).with_effect(effect)
    }

    /// Emit minimum when `minimum` is true, otherwise maximum, over two integer operands.
    /// Requires exactly one integer argument; failures in lowering or class/arity checks return
    /// `CodegenError`. The receiver must already be an integer and `effect` its effect flag.
    /// Sequencing is necessary even though min/max are pure, because their arguments may call.
    /// Equal inputs yield that same integer value; selecting a minimum/maximum does not constrain
    /// the result to the receiver's original cell width.
    fn int_binary_method(
        &mut self,
        receiver: Operand,
        effect: bool,
        minimum: bool,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let [arg] = args else {
            return Err(unsupported("integer method without one argument"));
        };
        let argument = self.expr(&arg.expr)?;
        if !argument.is_integer() {
            return Err(unsupported(
                "integer method argument that is not an integer",
            ));
        }
        self.support.need(Helper::IntMethod);
        let helper = if minimum {
            "faber_min_i128"
        } else {
            "faber_max_i128"
        };
        let mut operands = [receiver, argument];
        let prelude = self.sequence(&mut operands)?;
        let [left, right] = operands;
        let effect = effect || right.effect;
        let call = format!("{helper}({}, {})", left.text, right.text);
        Ok(Operand::new(wrap(&prelude, &call), Value::Exact).with_effect(effect))
    }

    /// Emit integer power with one integer exponent and an already-checked integer receiver.
    /// `effect` carries the receiver's flag; exponent effects are combined after sequencing.
    /// Bad arity or a noninteger exponent rejects during emission. Generated `faber_pow`
    /// returns one for exponent zero (including zero to the zero power), aborts for negative
    /// exponents, and traps with `integer overflow` if a checked multiplication leaves the
    /// representation window. Repeated squaring is implemented in the runtime rather than emitted
    /// here, and the final unused square is skipped so it cannot introduce an unnecessary trap.
    #[expect(
        dead_code,
        reason = "failable scalar arithmetic fails closed until error-channel lowering"
    )]
    fn int_power(
        &mut self,
        receiver: Operand,
        effect: bool,
        args: &[HirCallArg],
    ) -> Result<Operand, CodegenError> {
        let [arg] = args else {
            return Err(unsupported("integer potentia without one argument"));
        };
        let exponent = self.expr(&arg.expr)?;
        if !exponent.is_integer() {
            return Err(unsupported(
                "integer potentia exponent that is not an integer",
            ));
        }
        self.support.need(Helper::IntMethod);
        let mut operands = [receiver, exponent];
        let prelude = self.sequence(&mut operands)?;
        let [base, exponent] = operands;
        let effect = effect || exponent.effect;
        let call = format!("faber_pow({}, {})", base.text, exponent.text);
        Ok(Operand::new(wrap(&prelude, &call), Value::Exact).with_effect(effect))
    }
}
