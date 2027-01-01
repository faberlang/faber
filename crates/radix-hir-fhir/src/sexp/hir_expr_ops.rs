use super::*;
use radix_hir::{HirBinOp, HirUnOp};

pub(super) fn encode_binary(op: HirBinOp) -> Sexp {
    Sexp::Symbol(
        match op {
            HirBinOp::Add => "add",
            HirBinOp::Sub => "sub",
            HirBinOp::Mul => "mul",
            HirBinOp::Div => "div",
            HirBinOp::TrueDiv => "true-div",
            HirBinOp::Mod => "mod",
            HirBinOp::Dot => "dot",
            HirBinOp::Cross => "cross",
            HirBinOp::TensorProduct => "tensor-product",
            HirBinOp::Hadamard => "hadamard",
            HirBinOp::HadamardDiv => "hadamard-div",
            HirBinOp::Eq => "eq",
            HirBinOp::NotEq => "not-eq",
            HirBinOp::ApproxEq => "approx-eq",
            HirBinOp::ApproxNotEq => "approx-not-eq",
            HirBinOp::FuzzyEq => "fuzzy-eq",
            HirBinOp::FuzzyNotEq => "fuzzy-not-eq",
            HirBinOp::StrictEq => "strict-eq",
            HirBinOp::StrictNotEq => "strict-not-eq",
            HirBinOp::Lt => "lt",
            HirBinOp::Gt => "gt",
            HirBinOp::LtEq => "lt-eq",
            HirBinOp::GtEq => "gt-eq",
            HirBinOp::And => "and",
            HirBinOp::Or => "or",
            HirBinOp::Coalesce => "coalesce",
            HirBinOp::BitAnd => "bit-and",
            HirBinOp::BitOr => "bit-or",
            HirBinOp::BitXor => "bit-xor",
            HirBinOp::Shl => "shl",
            HirBinOp::Shr => "shr",
            HirBinOp::Is => "is",
            HirBinOp::IsNot => "is-not",
            HirBinOp::InRange => "in-range",
            HirBinOp::Between => "between",
            HirBinOp::NotInRange => "not-in-range",
            HirBinOp::NotBetween => "not-between",
            HirBinOp::Contains => "contains",
            HirBinOp::NotContains => "not-contains",
        }
        .into(),
    )
}
pub(super) fn decode_binary(v: &Sexp) -> Result<HirBinOp, HirArtifactError> {
    match v {
        Sexp::Symbol(s) if s == "add" => Ok(HirBinOp::Add),
        Sexp::Symbol(s) if s == "sub" => Ok(HirBinOp::Sub),
        Sexp::Symbol(s) if s == "mul" => Ok(HirBinOp::Mul),
        Sexp::Symbol(s) if s == "div" => Ok(HirBinOp::Div),
        Sexp::Symbol(s) if s == "true-div" => Ok(HirBinOp::TrueDiv),
        Sexp::Symbol(s) if s == "mod" => Ok(HirBinOp::Mod),
        Sexp::Symbol(s) if s == "dot" => Ok(HirBinOp::Dot),
        Sexp::Symbol(s) if s == "cross" => Ok(HirBinOp::Cross),
        Sexp::Symbol(s) if s == "tensor-product" => Ok(HirBinOp::TensorProduct),
        Sexp::Symbol(s) if s == "hadamard" => Ok(HirBinOp::Hadamard),
        Sexp::Symbol(s) if s == "hadamard-div" => Ok(HirBinOp::HadamardDiv),
        Sexp::Symbol(s) if s == "eq" => Ok(HirBinOp::Eq),
        Sexp::Symbol(s) if s == "not-eq" => Ok(HirBinOp::NotEq),
        Sexp::Symbol(s) if s == "approx-eq" => Ok(HirBinOp::ApproxEq),
        Sexp::Symbol(s) if s == "approx-not-eq" => Ok(HirBinOp::ApproxNotEq),
        Sexp::Symbol(s) if s == "fuzzy-eq" => Ok(HirBinOp::FuzzyEq),
        Sexp::Symbol(s) if s == "fuzzy-not-eq" => Ok(HirBinOp::FuzzyNotEq),
        Sexp::Symbol(s) if s == "strict-eq" => Ok(HirBinOp::StrictEq),
        Sexp::Symbol(s) if s == "strict-not-eq" => Ok(HirBinOp::StrictNotEq),
        Sexp::Symbol(s) if s == "lt" => Ok(HirBinOp::Lt),
        Sexp::Symbol(s) if s == "gt" => Ok(HirBinOp::Gt),
        Sexp::Symbol(s) if s == "lt-eq" => Ok(HirBinOp::LtEq),
        Sexp::Symbol(s) if s == "gt-eq" => Ok(HirBinOp::GtEq),
        Sexp::Symbol(s) if s == "and" => Ok(HirBinOp::And),
        Sexp::Symbol(s) if s == "or" => Ok(HirBinOp::Or),
        Sexp::Symbol(s) if s == "coalesce" => Ok(HirBinOp::Coalesce),
        Sexp::Symbol(s) if s == "bit-and" => Ok(HirBinOp::BitAnd),
        Sexp::Symbol(s) if s == "bit-or" => Ok(HirBinOp::BitOr),
        Sexp::Symbol(s) if s == "bit-xor" => Ok(HirBinOp::BitXor),
        Sexp::Symbol(s) if s == "shl" => Ok(HirBinOp::Shl),
        Sexp::Symbol(s) if s == "shr" => Ok(HirBinOp::Shr),
        Sexp::Symbol(s) if s == "is" => Ok(HirBinOp::Is),
        Sexp::Symbol(s) if s == "is-not" => Ok(HirBinOp::IsNot),
        Sexp::Symbol(s) if s == "in-range" => Ok(HirBinOp::InRange),
        Sexp::Symbol(s) if s == "between" => Ok(HirBinOp::Between),
        Sexp::Symbol(s) if s == "not-in-range" => Ok(HirBinOp::NotInRange),
        Sexp::Symbol(s) if s == "not-between" => Ok(HirBinOp::NotBetween),
        Sexp::Symbol(s) if s == "contains" => Ok(HirBinOp::Contains),
        Sexp::Symbol(s) if s == "not-contains" => Ok(HirBinOp::NotContains),
        _ => Err(invalid("unknown binary operator")),
    }
}
pub(super) fn encode_unary(op: HirUnOp) -> Sexp {
    Sexp::Symbol(
        match op {
            HirUnOp::Neg => "neg",
            HirUnOp::Not => "not",
            HirUnOp::BitNot => "bit-not",
        }
        .into(),
    )
}
pub(super) fn decode_unary(v: &Sexp) -> Result<HirUnOp, HirArtifactError> {
    match v {
        Sexp::Symbol(s) if s == "neg" => Ok(HirUnOp::Neg),
        Sexp::Symbol(s) if s == "not" => Ok(HirUnOp::Not),
        Sexp::Symbol(s) if s == "bit-not" => Ok(HirUnOp::BitNot),
        _ => Err(invalid("unknown unary operator")),
    }
}
