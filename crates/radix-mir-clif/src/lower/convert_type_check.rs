//! Runtime membership test emission.

use super::*;
use radix_mir_core::MirTypeCheckOp;

impl FunctionLower<'_, '_> {
    /// Emit a positive or negated runtime type test using `op.ty` in the input type table.
    ///
    /// Optional/union handles are tested by null, payload tag, or carried struct name; direct
    /// nominal records use their name and variant posture, while anonymous records use their
    /// empty structural name so a nominal struct payload never satisfies the record test.
    /// Other scalar reps use their statically known member tests, as can occur after
    /// monomorphization. The result is an `i8` boolean.
    /// Definition display names must be supplied in `StructMeta::names` when needed.
    ///
    /// # Errors
    ///
    /// Unsupported targets, unknown source categories, empty dynamic test sets, missing definition
    /// names, and runtime import/result failures decline. This is erased membership testing, not
    /// a check of widths, generic arguments, or every element in a collection.
    pub(in crate::lower) fn type_check(
        &mut self,
        op: &MirTypeCheckOp,
        operand: &MirOperand,
    ) -> Lowered<Value> {
        let (handle, rep) = self.scalar(operand)?;
        let is_value = rep == Rep::Opt
            && self.operand_type(operand).ok().is_some_and(|ty| {
                matches!(
                    resolve(self.state.input.types, ty.semantic_id()),
                    Type::Primitive(Primitive::Value | Primitive::Json)
                )
            });
        let (tests, dynamic_int, dynamic_inf) = if is_value {
            value_member_tests(self.state.input.types, op.ty.semantic_id())
                .ok_or_else(|| Decline::new("type check target"))?
        } else {
            (
                member_tests(self.state.input.types, op.ty.semantic_id())
                    .ok_or_else(|| Decline::new("type check target"))?,
                false,
                false,
            )
        };
        if !matches!(rep, Rep::Opt | Rep::Record) {
            // A monomorphized generic can leave a plain scalar operand: its
            // one type is known, so the test is decided here.
            let own = member_tests(
                self.state.input.types,
                self.operand_type(operand)?.semantic_id(),
            )
            .ok_or_else(|| Decline::new("type check of a non-union"))?;
            let holds = own.iter().all(|test| tests.contains(test)) == op.positive;
            return Ok(self.builder.ins().iconst(types::I8, i64::from(holds)));
        }
        let mut found: Option<Value> = None;
        for test in tests {
            let hit = match test {
                // A genus or interface value is never none; a direct record carries no
                // payload tag, so every tag test is statically false for it.
                MemberTest::Nil | MemberTest::Tag(_) if rep == Rep::Record => {
                    Some(self.builder.ins().iconst(types::I8, 0))
                }
                MemberTest::Struct(def) if rep == Rep::Record => {
                    let name = self
                        .state
                        .input
                        .structs
                        .names
                        .get(&def)
                        .ok_or_else(|| Decline::new("type check of an unnamed definition"))?
                        .clone();
                    let name = self.text_literal(name.as_bytes())?;
                    let is_variant = self
                        .state
                        .input
                        .structs
                        .enum_variants
                        .values()
                        .any(|variants| variants.contains(&def));
                    let variant = self.builder.ins().iconst(types::I32, i64::from(is_variant));
                    self.call_runtime(&abi::RECORD_IS_NAMED, &[handle, name, variant])?
                }
                // A family member carries one of its registered variant keys: a direct
                // record is tested as a named variant, a boxed payload as that variant.
                MemberTest::Enum(def) => {
                    let names = self.enum_variant_names(def)?;
                    let mut family: Option<Value> = None;
                    for name in names {
                        let name = self.text_literal(name.as_bytes())?;
                        let hit = if rep == Rep::Record {
                            let variant = self.builder.ins().iconst(types::I32, 1);
                            self.call_runtime(&abi::RECORD_IS_NAMED, &[handle, name, variant])?
                        } else {
                            self.call_runtime(&abi::UNION_IS_VARIANT, &[handle, name])?
                        }
                        .ok_or_else(|| Decline::new("type check result"))?;
                        family = Some(match family {
                            Some(seen) => self.builder.ins().bor(seen, hit),
                            None => hit,
                        });
                    }
                    family
                }
                // An anonymous record is the empty-named non-variant record; a nominal genus
                // shares the structural tag, so the empty name is what separates them.
                MemberTest::Record if rep == Rep::Record => {
                    let name = self.text_literal(b"")?;
                    let variant = self.builder.ins().iconst(types::I32, 0);
                    self.call_runtime(&abi::RECORD_IS_NAMED, &[handle, name, variant])?
                }
                MemberTest::Record => {
                    let name = self.text_literal(b"")?;
                    self.call_runtime(&abi::UNION_IS_STRUCT, &[handle, name])?
                }
                MemberTest::Nil => {
                    let zero = self.builder.ins().iconst(types::I64, 0);
                    Some(self.builder.ins().icmp(IntCC::Equal, handle, zero))
                }
                MemberTest::Tag(tag) => {
                    let tag = self.builder.ins().iconst(types::I32, tag);
                    self.call_runtime(&abi::UNION_HAS_TAG, &[handle, tag])?
                }
                MemberTest::Struct(def) => {
                    let name = self
                        .state
                        .input
                        .structs
                        .names
                        .get(&def)
                        .ok_or_else(|| Decline::new("type check of an unnamed definition"))?
                        .clone();
                    let name = self.text_literal(name.as_bytes())?;
                    let is_variant = self
                        .state
                        .input
                        .structs
                        .enum_variants
                        .values()
                        .any(|variants| variants.contains(&def));
                    let symbol = if is_variant {
                        &abi::UNION_IS_VARIANT
                    } else {
                        &abi::UNION_IS_STRUCT
                    };
                    self.call_runtime(symbol, &[handle, name])?
                }
            }
            .ok_or_else(|| Decline::new("type check result"))?;
            found = Some(match found {
                Some(seen) => self.builder.ins().bor(seen, hit),
                None => hit,
            });
        }
        let mut found = found.ok_or_else(|| Decline::new("type check target"))?;
        if dynamic_int || dynamic_inf {
            let tag = self.builder.ins().iconst(types::I32, abi::TAG_U64);
            let is_unsigned = self
                .call_runtime(&abi::UNION_HAS_TAG, &[handle, tag])?
                .ok_or_else(|| Decline::new("tag test result"))?;
            let hit = if dynamic_inf {
                is_unsigned
            } else {
                let zero = self.builder.ins().iconst(types::I64, 0);
                let bits = self
                    .call_runtime(&abi::OPT_BITS_OR, &[handle, zero])?
                    .ok_or_else(|| Decline::new("payload result"))?;
                let fits = self
                    .builder
                    .ins()
                    .icmp_imm_s(IntCC::SignedGreaterThanOrEqual, bits, 0);
                self.builder.ins().band(is_unsigned, fits)
            };
            found = self.builder.ins().bor(found, hit);
        }
        if op.positive {
            Ok(found)
        } else {
            let one = self.builder.ins().iconst(types::I8, 1);
            Ok(self.builder.ins().bxor(found, one))
        }
    }
}

impl FunctionLower<'_, '_> {
    /// Display names of the variant keys registered for `family`, in registration order.
    /// The names are the keys construction stamps on the value, so a member test compares
    /// the carried key against them rather than the family's own name.
    pub(super) fn enum_variant_names(&mut self, family: radix_hir::DefId) -> Lowered<Vec<String>> {
        let variants = self
            .state
            .input
            .structs
            .enum_variants
            .get(&family)
            .ok_or_else(|| Decline::new("type check of an unregistered enum family"))?;
        let mut names = Vec::with_capacity(variants.len());
        for variant in variants {
            let name = self
                .state
                .input
                .structs
                .names
                .get(variant)
                .ok_or_else(|| Decline::new("type check of an unnamed enum variant"))?
                .clone();
            names.push(name);
        }
        Ok(names)
    }
}

/// Apply valor's erased integer-width law without changing typed-union predicates.
pub(super) fn value_member_tests(
    table: &TypeTable,
    target: TypeId,
) -> Option<(Vec<MemberTest>, bool, bool)> {
    if let Type::Union(members) = resolve(table, target) {
        let mut tests = Vec::new();
        let (mut integer, mut inf) = (false, false);
        for member in members {
            let (part, has_int, has_inf) = value_member_tests(table, *member)?;
            tests.extend(part);
            integer |= has_int;
            inf |= has_inf;
        }
        return Some((tests, integer, inf));
    }
    let ty = resolve(table, target);
    let inf = matches!(ty, Type::SizedNumeric(Primitive::Int, NumericWidth::Inf));
    let integer = matches!(
        ty,
        Type::Primitive(Primitive::Int | Primitive::Signed) | Type::SizedNumeric(Primitive::Int, _)
    );
    let mut tests = member_tests(table, target)?;
    if matches!(ty, Type::SizedNumeric(Primitive::Int, NumericWidth::U64)) {
        tests = vec![MemberTest::Tag(abi::TAG_INT)];
    }
    Some((tests, integer, inf))
}

/// One erased runtime membership predicate, used singly or as an alternative in a union test.
///
/// These are not full semantic type comparisons: widths, collection element types, and generic
/// arguments are not recovered from runtime payload tags.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum MemberTest {
    /// Compare the payload tag alone, erasing semantic widths and collection element types.
    Tag(i64),
    /// A record definition from the matching program metadata, tested using its display name.
    /// Direct and boxed record tests distinguish variant records from nominal structs.
    Struct(radix_hir::DefId),
    /// A declared enum family from the matching program metadata: a value is a member when it
    /// carries any of the family's registered variant keys, boxed or as a direct record.
    Enum(radix_hir::DefId),
    /// An anonymous (structural) record. Nominal structs box with the same `TAG_STRUCT` tag,
    /// so the test reads the record's empty display name and non-variant posture instead:
    /// the payload is a record only when no nominal name is carried.
    Record,
    /// The absence of a value, represented by a null optional/open-data handle, not a payload tag.
    Nil,
}

/// Build alternative runtime predicates for a semantic target type from `table`.
///
/// `Some(tests)` means any predicate may establish membership; nested unions concatenate their
/// members' predicates without deduplication. An empty union produces an empty vector, which the
/// dynamic test emitter refuses rather than inventing a matching payload.
/// `None` means a target/member has no implemented tag/definition test, and makes a containing
/// union untestable too. Integer/float widths, instant precisions and collection element types are
/// deliberately erased. Anonymous records test their empty structural name, which keeps them
/// distinct from nominal structs sharing the `TAG_STRUCT` payload tag; tensor payloads use their
/// aggregate-cell tag. Unbounded integers accept both ordinary integer and unbounded-integer
/// tags; decimals have no supported boxed-membership test. This constructs data only, with no CLIF
/// or runtime effects.
pub(crate) fn member_tests(table: &TypeTable, target: TypeId) -> Option<Vec<MemberTest>> {
    Some(vec![match resolve(table, target) {
        Type::Union(members) => {
            let mut tests = Vec::new();
            for member in members {
                tests.extend(member_tests(table, *member)?);
            }
            return Some(tests);
        }
        // An unbounded integer is an integer inside `i64` (the plain tag) or
        // one beyond it (the inf tag): `est inf` holds for every integer.
        Type::SizedNumeric(Primitive::Int, NumericWidth::Inf) => {
            return Some(vec![
                MemberTest::Tag(abi::TAG_INT),
                MemberTest::Tag(abi::TAG_INF),
            ]);
        }
        // A decimal has its own payload and no open-data box.
        Type::Primitive(Primitive::Decimal) => return None,
        Type::SizedNumeric(Primitive::Int, width) if width.is_decimal() => return None,
        ty if super::super::is_trapping_u64(ty) => MemberTest::Tag(abi::TAG_U64),
        ty if super::super::trapping_int_width(ty).is_some() => MemberTest::Tag(abi::TAG_INT),
        Type::Primitive(Primitive::Float) | Type::SizedNumeric(Primitive::Float, _) => {
            MemberTest::Tag(abi::TAG_FLOAT)
        }
        Type::Primitive(Primitive::Bool) => MemberTest::Tag(abi::TAG_BOOL),
        // An instant boxes with `TAG_INS` whatever its precision, matching the interpreter's
        // membership test, which accepts any instant value for either target spelling.
        Type::Primitive(Primitive::Instant) | Type::SizedInstant(_) => {
            MemberTest::Tag(abi::TAG_INS)
        }
        Type::Primitive(Primitive::String | Primitive::Ascii)
        | Type::BoundedString { .. }
        | Type::BoundedAscii { .. } => MemberTest::Tag(abi::TAG_TEXT),
        Type::Primitive(Primitive::Bytes) | Type::BoundedBytes { .. } => {
            MemberTest::Tag(abi::TAG_PACKED_BYTES)
        }
        Type::Array(element) | Type::BoundedArray { element, .. }
            if matches!(resolve(table, *element), Type::Bits(BitsWidth::B8)) =>
        {
            MemberTest::Tag(abi::TAG_PACKED_BYTES)
        }
        Type::Array(_) | Type::BoundedArray { .. } => MemberTest::Tag(abi::TAG_LIST),
        Type::Map(..) => MemberTest::Tag(abi::TAG_MAP),
        Type::Struct(def) => MemberTest::Struct(*def),
        Type::Enum(def) => MemberTest::Enum(*def),
        Type::Record(_) => MemberTest::Record,
        Type::Tensor(..) => MemberTest::Tag(abi::TAG_TENSOR),
        Type::Primitive(Primitive::None) => MemberTest::Nil,
        _ => return None,
    }])
}
