use super::*;

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum DecodedTaggedKey {
    Num(i64),
    Txt(String),
}

#[derive(Default)]
struct TaggedKeyHost {
    desc_words: Vec<Vec<u32>>,
    desc_len: usize,
    desc_at_map_put: usize,
    set_add_count: usize,
    set_contains_results: Vec<bool>,
    set_delete_results: Vec<bool>,
    map: BTreeMap<(i32, DecodedTaggedKey), i64>,
    set: Vec<(i32, DecodedTaggedKey)>,
    next_id: u64,
}

impl TaggedKeyHost {
    fn read_key(mem: &OracleMemory, key_i64: i64) -> (i32, DecodedTaggedKey) {
        let a = key_i64 as u64;
        let tag = i32::from_le_bytes(mem.read(a, 4).unwrap().try_into().unwrap());
        let w = u64::from_le_bytes(mem.read(a + 8, 8).unwrap().try_into().unwrap());
        if tag == 0 {
            (tag, DecodedTaggedKey::Num(w as i64))
        } else {
            (
                tag,
                DecodedTaggedKey::Txt(Wave10CHost::read_rt_text(mem, w)),
            )
        }
    }
}

impl RuntimeHost for TaggedKeyHost {
    fn call_import(
        &mut self,
        imp: &Import,
        args: &[Scalar],
        mem: &mut OracleMemory,
    ) -> Result<Option<Scalar>, TrapKind> {
        match imp.name.as_str() {
            radix_abi::SYMBOL_ARENA_ALLOC => Ok(Some(Scalar::Ptr(
                mem.alloc_bytes(s_i64(args[1]) as usize, s_i64(args[2]) as usize),
            ))),
            radix_abi::SYMBOL_MAP_NEW | radix_abi::SYMBOL_SET_NEW => {
                self.next_id += 1;
                let p = mem.alloc_bytes(8, 8);
                mem.write(p, &self.next_id.to_le_bytes()).unwrap();
                Ok(Some(Scalar::Ptr(p)))
            }
            radix_abi::SYMBOL_MAP_SET_KEY_DESC => {
                let words = Wave11DHost::read_desc_words(mem, s_ptr(args[2]), self.desc_len);
                self.desc_words.push(words);
                Ok(Some(Scalar::Ptr(s_ptr(args[1]))))
            }
            radix_abi::SYMBOL_MAP_PUT => {
                self.desc_at_map_put = self.desc_words.len();
                let k = Self::read_key(mem, s_i64(args[2]));
                self.map.insert(k, s_i64(args[3]));
                Ok(Some(Scalar::Ptr(s_ptr(args[1]))))
            }
            radix_abi::SYMBOL_MAP_GET => {
                let k = Self::read_key(mem, s_i64(args[2]));
                Ok(Some(Scalar::I64(*self.map.get(&k).unwrap_or(&0))))
            }
            radix_abi::SYMBOL_SET_ADD => {
                self.set_add_count += 1;
                let k = Self::read_key(mem, s_i64(args[2]));
                if !self.set.contains(&k) {
                    self.set.push(k);
                }
                Ok(Some(Scalar::Ptr(s_ptr(args[1]))))
            }
            radix_abi::SYMBOL_SET_CONTAINS => {
                let k = Self::read_key(mem, s_i64(args[2]));
                let found = self.set.contains(&k);
                self.set_contains_results.push(found);
                Ok(Some(Scalar::I8(i8::from(found))))
            }
            radix_abi::SYMBOL_SET_DELETE => {
                let k = Self::read_key(mem, s_i64(args[2]));
                let before = self.set.len();
                self.set.retain(|x| x != &k);
                let removed = self.set.len() < before;
                self.set_delete_results.push(removed);
                Ok(Some(Scalar::I8(i8::from(removed))))
            }
            _ => panic!("unexpected TaggedKeyHost import: {}", imp.name),
        }
    }
}

#[test]
fn enum_key_and_union_key_emit_tagged_desc_and_run_container_ops() {
    let mut types = TypeTable::new();
    let mut interner = Interner::new();
    let v_sym = interner.intern("v");
    let s_sym = interner.intern("s");
    let hi_sym = interner.intern("hi");
    let other_sym = interner.intern("other");
    let i64_id = types.primitive(Primitive::Int);
    let str_id = types.primitive(Primitive::String);
    let bool_id = types.primitive(Primitive::Bool);
    let none_id = types.primitive(Primitive::None);
    let void_id = types.primitive(Primitive::Void);
    let i64_t = MirType::semantic(i64_id);
    let str_t = MirType::semantic(str_id);
    let bool_t = MirType::semantic(bool_id);
    let void_t = MirType::semantic(void_id);
    let (enum_def, va, vb) = (DefId(9501), DefId(9502), DefId(9503));
    let enum_id = types.intern(Type::Enum(enum_def));
    let enum_t = MirType::semantic(enum_id);
    let set_t = MirType::semantic(types.intern(Type::Set(enum_id)));
    let map_t = MirType::semantic(types.intern(Type::Map(enum_id, i64_id)));
    let union_id = types.intern(Type::Union(vec![i64_id, str_id, none_id]));
    let union_set_t = MirType::semantic(types.intern(Type::Set(union_id)));
    let want_enum = vec![6u32, 0, 2, 0, 1, 8, 1, 4, 1, 1, 8, 1, 14];
    // `Type::Union` canonicalizes member order on interning (`text`, `i64`, `none`).
    let want_union = vec![6u32, 0, 3, 0, 1, 8, 1, 14, 1, 1, 8, 1, 4, 2, 0];

    let make_ctx = || {
        let mut ctx = MirValidationContext::new(&types);
        ctx.interner = MirInterner::Borrowed(&interner);
        ctx.enum_variants.insert(enum_def, vec![va, vb]);
        ctx.variant_parents.insert(va, enum_def);
        ctx.variant_parents.insert(vb, enum_def);
        ctx.variant_field_order.insert(va, vec![v_sym]);
        ctx.variant_field_order.insert(vb, vec![s_sym]);
        ctx.variant_fields
            .insert(va, [(v_sym, i64_t)].into_iter().collect());
        ctx.variant_fields
            .insert(vb, [(s_sym, str_t)].into_iter().collect());
        ctx
    };
    let mk_var = |dst: u32, vdef: DefId, val: MirConstant| MirStatement {
        kind: MirStatementKind::Construct {
            destination: MirPlace::local(MirLocalId(dst)),
            aggregate: MirAggregate {
                kind: MirAggregateKind::EnumVariant(vdef),
                ty: enum_t,
                fields: MirAggregateFields::Ordered(vec![radix_mir::MirAggregateItem::Operand(
                    MirOperand::Constant(val),
                )]),
            },
        },
        span: span(),
    };
    let call_op =
        |dst: Option<u32>, op: MirCollectionOp, args: Vec<u32>, rty: MirType| MirStatement {
            kind: MirStatementKind::RuntimeCall {
                destination: dst.map(|d| MirPlace::local(MirLocalId(d))),
                call: MirRuntimeCall {
                    intrinsic: MirIntrinsic::Collection(op),
                    args: args
                        .into_iter()
                        .map(|a| MirOperand::Place(MirPlace::local(MirLocalId(a))))
                        .collect(),
                    return_ty: rty,
                },
            },
            span: span(),
        };

    // 1. set<enum>: add(A(7)), add(A(7)) dedup, add(B("hi")), contains(A(7)) == true,
    //    contains(B("other")) == false, delete(A(7)) == true, contains(A(7)) == false.
    let set_prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![],
            vec![
                local(0, set_t),
                local(1, enum_t),
                local(2, enum_t),
                local(3, enum_t),
                local(4, bool_t),
                local(5, bool_t),
                local(6, bool_t),
                local(7, bool_t),
            ],
            bool_t,
            vec![blk(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Set,
                                ty: set_t,
                                fields: MirAggregateFields::Ordered(vec![]),
                            },
                        },
                        span: span(),
                    },
                    mk_var(1, va, MirConstant::Int(7)),
                    mk_var(2, vb, MirConstant::String(hi_sym)),
                    mk_var(3, vb, MirConstant::String(other_sym)),
                    call_op(None, MirCollectionOp::Append, vec![0, 1], void_t),
                    call_op(None, MirCollectionOp::Append, vec![0, 1], void_t),
                    call_op(None, MirCollectionOp::Append, vec![0, 2], void_t),
                    call_op(Some(4), MirCollectionOp::Contains, vec![0, 1], bool_t),
                    call_op(Some(5), MirCollectionOp::Contains, vec![0, 3], bool_t),
                    call_op(Some(6), MirCollectionOp::Delete, vec![0, 1], bool_t),
                    call_op(Some(7), MirCollectionOp::Contains, vec![0, 1], bool_t),
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(4)))),
            )],
        )],
        ..MirProgram::default()
    };
    let lir = lower_program(&ValidatedMir::new(set_prog, make_ctx()).expect("valid set MIR"))
        .expect("lower enum set");
    let dec = sexp::decode(&sexp::encode(&lir).to_string_pretty()).expect("decode set LIR");
    let mut host = TaggedKeyHost {
        desc_len: want_enum.len(),
        ..Default::default()
    };
    let out = run(
        &validate(&dec).unwrap(),
        FuncId(0),
        &[Scalar::Ptr(0)],
        &mut host,
    )
    .unwrap();
    assert_eq!(out, Outcome::Returned(vec![Scalar::I8(1)]));
    assert_eq!(host.set_add_count, 3);
    assert_eq!(host.set_contains_results, vec![true, false, false]);
    assert_eq!(host.set_delete_results, vec![true]);
    assert_eq!(host.set, vec![(1, DecodedTaggedKey::Txt("hi".to_owned()))]);
    assert!(
        !host.desc_words.is_empty() && host.desc_words.iter().all(|w| w == &want_enum),
        "expected enum KEY_DESC_TAGGED words {want_enum:?}, got {:?}",
        host.desc_words
    );

    // 2. map<enum, i64>: put(A(7), 99) via collection op and index hit.
    let map_prog = MirProgram {
        functions: vec![simple_fn(
            0,
            vec![],
            vec![local(0, map_t), local(1, enum_t), local(2, i64_t)],
            i64_t,
            vec![blk(
                0,
                vec![
                    MirStatement {
                        kind: MirStatementKind::Construct {
                            destination: MirPlace::local(MirLocalId(0)),
                            aggregate: MirAggregate {
                                kind: MirAggregateKind::Map,
                                ty: map_t,
                                fields: MirAggregateFields::Keyed(vec![]),
                            },
                        },
                        span: span(),
                    },
                    mk_var(1, va, MirConstant::Int(7)),
                    MirStatement {
                        kind: MirStatementKind::RuntimeCall {
                            destination: None,
                            call: MirRuntimeCall {
                                intrinsic: MirIntrinsic::Collection(MirCollectionOp::Put),
                                args: vec![
                                    MirOperand::Place(MirPlace::local(MirLocalId(0))),
                                    MirOperand::Place(MirPlace::local(MirLocalId(1))),
                                    MirOperand::Constant(MirConstant::Int(99)),
                                ],
                                return_ty: void_t,
                            },
                        },
                        span: span(),
                    },
                    assign(
                        MirPlace::local(MirLocalId(2)),
                        1,
                        MirValueKind::Operand(MirOperand::Place(MirPlace {
                            base: radix_mir::MirPlaceBase::Local(MirLocalId(0)),
                            projections: vec![radix_mir::MirProjection::Index(MirOperand::Place(
                                MirPlace::local(MirLocalId(1)),
                            ))],
                        })),
                        i64_t,
                    ),
                ],
                ret(MirOperand::Place(MirPlace::local(MirLocalId(2)))),
            )],
        )],
        ..MirProgram::default()
    };
    let mlir = lower_program(&ValidatedMir::new(map_prog, make_ctx()).expect("valid map MIR"))
        .expect("lower enum map");
    let mdec = sexp::decode(&sexp::encode(&mlir).to_string_pretty()).expect("decode map LIR");
    let mut mhost = TaggedKeyHost {
        desc_len: want_enum.len(),
        ..Default::default()
    };
    let mout = run(
        &validate(&mdec).unwrap(),
        FuncId(0),
        &[Scalar::Ptr(0)],
        &mut mhost,
    )
    .unwrap();
    assert_eq!(mout, Outcome::Returned(vec![Scalar::I64(99)]));
    assert!(mhost.desc_at_map_put > 0 && mhost.desc_words.iter().all(|w| w == &want_enum));

    // 3. set<union<i64, text, none>>: exact KEY_DESC_TAGGED words including Nil member.
    let uprog = MirProgram {
        functions: vec![empty_container_fn(0, union_set_t, MirAggregateKind::Set)],
        ..MirProgram::default()
    };
    let ulir = lower_program(&ValidatedMir::new(uprog, make_ctx()).expect("valid union MIR"))
        .expect("lower union set");
    let udec = sexp::decode(&sexp::encode(&ulir).to_string_pretty()).expect("decode union LIR");
    let mut uhost = TaggedKeyHost {
        desc_len: want_union.len(),
        ..Default::default()
    };
    run(
        &validate(&udec).unwrap(),
        FuncId(0),
        &[Scalar::Ptr(0)],
        &mut uhost,
    )
    .unwrap();
    assert_eq!(uhost.desc_words, vec![want_union]);
}
