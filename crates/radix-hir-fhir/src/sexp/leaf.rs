use super::*;

// Closed, locale-independent semantic identities. The match is deliberately exhaustive:
// adding a semantic variant must also define its wire spelling.
macro_rules! leaf_codec {
    ($encode:ident, $decode:ident, $ty:ty, { $($variant:ident => $text:literal),+ $(,)? }) => {
        #[doc = "Encode a semantic identity as a canonical symbol atom."]
        pub fn $encode(value: $ty) -> Sexp {
            Sexp::Symbol(match value { $(<$ty>::$variant => $text),+ }.to_owned())
        }

        #[doc = "Decode a canonical symbol atom."]
        ///
        /// # Errors
        /// Rejects unknown spellings and non-symbol atoms.
        pub fn $decode(value: &Sexp) -> Result<$ty, HirArtifactError> {
            match value {
                $(Sexp::Symbol(text) if text == $text => Ok(<$ty>::$variant),)+
                _ => Err(invalid("unknown semantic identity")),
            }
        }
    };
}

leaf_codec!(encode_primitive, decode_primitive, radix_types::Primitive, {
    Ascii => "ascii", String => "string", Int => "int", Float => "float",
    Bool => "bool", None => "none", Void => "void", Never => "never",
    Unknown => "unknown", Bytes => "bytes", Regex => "regex", Match => "match",
    Json => "json", Value => "value", Instant => "instant",
    Signed => "signed", Unsigned => "unsigned", Decimal => "decimal"
});
leaf_codec!(encode_int_policy, decode_int_policy, radix_types::IntPolicy, {
    Trapping => "trapping", Wrapping => "wrapping", Saturating => "saturating"
});
leaf_codec!(encode_float_policy, decode_float_policy, radix_types::FloatPolicy, {
    Trapping => "trapping", Saturating => "saturating"
});
leaf_codec!(encode_instans_precision, decode_instans_precision, radix_types::InstansPrecision, {
    Millis => "millis", Micros => "micros", Nanos => "nanos"
});
leaf_codec!(encode_semantic_mutability, decode_semantic_mutability, radix_types::SemanticMutability, {
    Immutable => "immutable", Mutable => "mutable", Own => "own", Copy => "copy"
});
leaf_codec!(encode_marker_family, decode_marker_family, radix_types::MarkerFamily, {
    Wrapping => "wrapping", Saturating => "saturating", Instant => "instant"
});
leaf_codec!(encode_builtin_tensor_edge_policy, decode_builtin_tensor_edge_policy, radix_types::BuiltinTensorEdgePolicy, {
    Clamp => "clamp", Reflect => "reflect", Wrap => "wrap"
});
leaf_codec!(encode_generic_param_sort, decode_generic_param_sort, radix_types::GenericParamSort, {
    Type => "type", Size => "size", Policy => "policy"
});
leaf_codec!(encode_semantic_param_mode, decode_semantic_param_mode, radix_types::SemanticParamMode, {
    Owned => "owned", Ref => "ref", MutRef => "mut-ref", Move => "move"
});
leaf_codec!(encode_space_bin_op, decode_space_bin_op, radix_syntax::SpaceBinOp, {
    Product => "product", Intersection => "intersection", Union => "union", Difference => "difference"
});
leaf_codec!(
    encode_space_constraint_polarity,
    decode_space_constraint_polarity,
    radix_syntax::SpaceConstraintPolarity,
    {
        With => "with", Without => "without"
    }
);

/// Encode a type inference variable as an unsigned offset atom.
pub fn encode_infer_var(value: radix_types::InferVar) -> Sexp {
    encode_u64(u64::from(value.0))
}

/// Decode a type inference variable offset.
///
/// # Errors
/// Rejects non-unsigned atoms and offsets outside u32.
pub fn decode_infer_var(value: &Sexp) -> Result<radix_types::InferVar, HirArtifactError> {
    Ok(radix_types::InferVar(index_number(value)?))
}

/// Encode an index inference variable as an unsigned offset atom.
pub fn encode_index_var(value: radix_types::IndexVar) -> Sexp {
    encode_u64(u64::from(value.0))
}

/// Decode an index inference variable offset.
///
/// # Errors
/// Rejects non-unsigned atoms and offsets outside u32.
pub fn decode_index_var(value: &Sexp) -> Result<radix_types::IndexVar, HirArtifactError> {
    Ok(radix_types::IndexVar(index_number(value)?))
}
