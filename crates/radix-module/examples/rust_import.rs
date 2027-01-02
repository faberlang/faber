// Local, trusted, compact Faber AST import for migration experiments.
use radix_lexer::{Interner, Span};
use radix_module::{
    Output,
    codegen::Target,
    driver::{Config, Session, analyze_imported_ast, compile_analyzed},
    locale::{LocalePack, workspace_locale_pack_path},
};
use radix_services::ast_json;
use radix_syntax::*;
use serde_json::{Value as V, json};
use std::{env, fs};
fn list(v: &V) -> &[V] {
    v.as_array().expect("node list")
}
fn str0(v: &V) -> &str {
    v.as_str().expect("text")
}
struct Reader(Interner, u32);
impl Reader {
    fn span(&mut self) -> Span {
        self.1 += 1;
        Span { start: self.1 - 1, end: self.1 }
    }
    fn finish(&self, span: Span) -> Span {
        Span { start: span.start, end: self.1 }
    }
    fn id(&mut self, v: &V) -> Ident {
        Ident { name: self.0.intern(str0(v)), span: self.span() }
    }
    fn ty(&mut self, v: &V) -> TypeExpr {
        let span = self.span();
        let (head, args) = if let Some(h) = v.as_str() {
            (h, &[][..])
        } else {
            (str0(&v[0]), &list(v)[1..])
        };
        let (head, mode, args) = match head {
            "ref" | "mut" | "copy" => {
                let inner = &args[0];
                let m = match head {
                    "ref" => TypeMode::Ref,
                    "copy" => TypeMode::Copy,
                    _ => TypeMode::Mut,
                };
                if let Some(s) = inner.as_str() {
                    (s, Some(m), &[][..])
                } else {
                    (str0(&inner[0]), Some(m), &list(inner)[1..])
                }
            }
            _ => (head, None, args),
        };
        let kind = match head {
            "_" => TypeExprKind::Infer,
            "callback" => TypeExprKind::Func(FuncTypeExpr {
                params: list(&args[0]).iter().map(|t| self.ty(t)).collect(),
                is_capturing: true,
                is_pure: false,
                is_readonly: false,
                is_static: false,
                ret: Box::new(self.ty(&args[1])),
                err: Some(Box::new(self.ty(&args[2]))),
            }),
            "union" => TypeExprKind::Union(args.iter().map(|a| self.ty(a)).collect()),
            _ => TypeExprKind::Named(
                self.id(&json!(head)),
                args.iter()
                    .map(|a| GenericArgExpr::Type(self.ty(a)))
                    .collect(),
            ),
        };
        let builtin_head = match head {
            "saturating" => Some(SyntaxBuiltinTypeHead::Saturating),
            "void" => Some(SyntaxBuiltinTypeHead::Void),
            "list" => Some(SyntaxBuiltinTypeHead::List),
            "map" => Some(SyntaxBuiltinTypeHead::Map),
            "tuple" => Some(SyntaxBuiltinTypeHead::Tuple),
            "int" => Some(SyntaxBuiltinTypeHead::Integer),
            "none" => Some(SyntaxBuiltinTypeHead::Null),
            "string" => Some(SyntaxBuiltinTypeHead::Text),
            "bool" => Some(SyntaxBuiltinTypeHead::Boolean),
            _ => None,
        };
        let form = TypeFormLevel(u8::from(
            head.starts_with(['i', 'u', 'b', 'f']) && head.as_bytes().get(1).is_some_and(u8::is_ascii_digit),
        ));
        TypeExpr { mode, kind, builtin_head, nullable: false, span: self.finish(span), form, iuncta_label: None }
    }
    fn expr(&mut self, v: &V) -> Box<Expr> {
        let span = self.span();
        let k = if v.is_string() {
            ExprKind::Ident(self.id(v))
        } else if let Some(n) = v.as_u64() {
            ExprKind::Literal(Literal::Int(n))
        } else if let Some(value) = v.as_bool() {
            ExprKind::KeywordLiteral(KeywordLiteralExpr {
                literal: Literal::Bool(value),
                ident: self.id(&json!(value.to_string())),
            })
        } else if v.is_null() {
            ExprKind::KeywordLiteral(KeywordLiteralExpr { literal: Literal::Nil, ident: self.id(&json!("null")) })
        } else {
            match str0(&v[0]) {
                "fallback" => {
                    ExprKind::CallDefault(CallDefaultExpr { call: self.expr(&v[1]), default: self.expr(&v[2]) })
                }
                "range" => ExprKind::Range(RangeExpr {
                    start: self.expr(&v[1]),
                    end: self.expr(&v[2]),
                    implied_start: false,
                    descending: false,
                    step: None,
                    kind: RangeKind::Exclusive,
                }),
                "paren" => ExprKind::Paren(self.expr(&v[1])),
                "lit" => ExprKind::Literal(Literal::String(self.0.intern(str0(&v[1])))),
                "empty" => ExprKind::Empty(self.id(&json!("empty"))),
                "bin" => ExprKind::Binary(BinaryExpr {
                    op: match str0(&v[1]) {
                        "Add" => BinOp::Add,
                        "Sub" => BinOp::Sub,
                        "Mul" => BinOp::Mul,
                        "Div" => BinOp::Div,
                        "Mod" => BinOp::Mod,
                        "Eq" => BinOp::Eq,
                        "NotEq" => BinOp::NotEq,
                        "Lt" => BinOp::Lt,
                        "LtEq" => BinOp::LtEq,
                        "Gt" => BinOp::Gt,
                        "GtEq" => BinOp::GtEq,
                        "Maximum" => BinOp::Maximum,
                        "Minimum" => BinOp::Minimum,
                        "And" => BinOp::And,
                        "Or" => BinOp::Or,
                        "Coalesce" => BinOp::Coalesce,
                        "Member" => BinOp::Member,
                        "NotMember" => BinOp::NotMember,
                        _ => panic!("unknown operator"),
                    },
                    lhs: self.expr(&v[2]),
                    rhs: self.expr(&v[3]),
                }),
                "not" => ExprKind::Unary(UnaryExpr { op: UnOp::NotGlyph, operand: self.expr(&v[1]) }),
                "neg" => ExprKind::Unary(UnaryExpr { op: UnOp::Neg, operand: self.expr(&v[1]) }),
                "cond" => ExprKind::Ternary(TernaryExpr {
                    cond: self.expr(&v[1]),
                    then: self.expr(&v[2]),
                    else_: self.expr(&v[3]),
                }),
                "member" => ExprKind::Member(MemberExpr {
                    object: self.expr(&v[1]),
                    member: self.id(&v[2]),
                    size_projection: None,
                }),
                "at" => ExprKind::Index(IndexExpr { object: self.expr(&v[1]), index: self.expr(&v[2]) }),
                "set" => ExprKind::Assign(AssignExpr {
                    op: AssignOp::Assign,
                    target: self.expr(&v[1]),
                    value: self.expr(&v[2]),
                    value_marker: None,
                    recovery: None,
                    via: None,
                }),
                "call" => ExprKind::Call(CallExpr {
                    callee: self.expr(&v[1]),
                    type_args: vec![],
                    args: list(&v[2])
                        .iter()
                        .map(|a| {
                            let (value, marker) = if a.is_array() && a[0] == "mutarg" {
                                (self.expr(&a[1]), Some(TypeMode::Mut))
                            } else {
                                (self.expr(a), None)
                            };
                            Argument { span: value.span, value, marker, label: None, axis: false, is_spread: false }
                        })
                        .collect(),
                }),
                "array" => ExprKind::Array(ArrayExpr {
                    elements: list(&v[1])
                        .iter()
                        .map(|x| ArrayElement::Expr { expr: self.expr(x), marker: None })
                        .collect(),
                }),
                "tuple" => ExprKind::Tuple(TupleExpr {
                    type_args: list(&v[1]).iter().map(|x| self.ty(x)).collect(),
                    elements: list(&v[2]).iter().map(|x| *self.expr(x)).collect(),
                }),
                "sort" => ExprKind::Sort(Box::new(SortExpr {
                    direction: SortOrder::Word(SortDirection::Ascending),
                    source_mode: if v[2].is_null() {
                        SortSourceMode::Keys
                    } else {
                        SortSourceMode::Values
                    },
                    source: self.expr(&v[1]),
                    mutability: AstMutability::Immutable,
                    binding: v[2].as_str().map(|_| self.id(&v[2])),
                    body: if v[3].is_null() {
                        None
                    } else {
                        Some(self.block(&json!([["return", v[3]]])))
                    },
                })),
                "object" => ExprKind::Object(ObjectExpr {
                    fields: list(&v[1])
                        .iter()
                        .map(|p| {
                            let span = self.span();
                            let key = ObjectKey::Ident(self.id(&p[0]));
                            let value = Some(self.expr(&p[1]));
                            ObjectField {
                                key,
                                value,
                                span: self.finish(span),
                                op: Some(FieldInitOp::Assign),
                                via: None,
                                recovery: None,
                            }
                        })
                        .collect(),
                }),
                "as" => ExprKind::Ascribe(AscribeExpr { ty: self.ty(&v[1]), expr: self.expr(&v[2]) }),
                _ => panic!("unknown expression {v}"),
            }
        };
        Box::new(Expr { id: span.start, span: self.finish(span), kind: k })
    }
    fn block(&mut self, v: &V) -> BlockStmt {
        let span = self.span();
        let statements = list(v).iter().map(|s| self.stmt(s)).collect();
        BlockStmt { statements, span: self.finish(span), opener_comment: None, end_trivia: vec![] }
    }
    fn stmt(&mut self, v: &V) -> Stmt {
        let span = self.span();
        let kind = match str0(&v[0]) {
            "throw" => StmtKind::Throw(ThrowStmt { value: self.expr(&v[1]) }),
            "union" => StmtKind::Union(UnionDecl {
                name: self.id(&v[1]),
                type_params: vec![],
                shared_fields: vec![],
                variants: list(&v[2])
                    .iter()
                    .map(|case| {
                        let span = self.span();
                        let name = self.id(&case[0]);
                        let fields = list(&case[1])
                            .iter()
                            .map(|f| {
                                let span = self.span();
                                let ty = self.ty(&f[1]);
                                let name = self.id(&f[0]);
                                VariantField { ty, name, span: self.finish(span) }
                            })
                            .collect();
                        Variant { leading_trivia: vec![], annotations: vec![], name, fields, span: self.finish(span) }
                    })
                    .collect(),
            }),
            "match" => StmtKind::Match(MatchStmt {
                exhaustive: v[3].is_null(),
                subjects: vec![*self.expr(&v[1])],
                arms: list(&v[2])
                    .iter()
                    .map(|arm| {
                        let span = self.span();
                        let name = self.id(&arm[0]);
                        let bindings = list(&arm[1])
                            .iter()
                            .map(|id| ExtractField { name: self.id(id), alias: None })
                            .collect::<Vec<_>>();
                        let pat = Pattern::Ident(
                            name,
                            if bindings.is_empty() {
                                None
                            } else {
                                Some(PatternBind::Bindings { mutability: AstMutability::Immutable, bindings })
                            },
                        );
                        let body = IfBody::Block(self.block(&arm[2]));
                        MatchArm { patterns: vec![pat], body, span: self.finish(span) }
                    })
                    .collect(),
                default: if v[3].is_null() {
                    None
                } else {
                    let span = self.span();
                    let body = IfBody::Block(self.block(&v[3]));
                    Some(DefaultCase { body, span: self.finish(span) })
                },
            }),
            "type" => StmtKind::TypeAlias(TypeAliasDecl {
                name: self.id(&v[1]),
                type_params: vec![],
                ty: self.ty(&v[2]),
                annotations: vec![],
            }),
            "class" => StmtKind::Class(ClassDecl {
                name: self.id(&v[1]),
                type_params: vec![],
                implements: vec![],
                opener_comment: None,
                end_trivia: vec![],
                members: list(&v[2])
                    .iter()
                    .map(|f| {
                        let span = self.span();
                        let field = FieldDecl {
                            modifier: Some(if f[2] == "mut" {
                                FieldModifier::Mut
                            } else {
                                FieldModifier::Let
                            }),
                            sponte: false,
                            ty: self.ty(&f[1]),
                            name: self.id(&f[0]),
                            init: None,
                        };
                        ClassMember {
                            kind: ClassMemberKind::Field(field),
                            span: self.finish(span),
                            annotations: vec![],
                            leading_trivia: vec![],
                            trailing_comment: None,
                        }
                    })
                    .collect(),
            }),
            "fn" => StmtKind::Func(FuncDecl {
                name: self.id(&v[1]),
                type_params: vec![],
                params: list(&v[2])
                    .iter()
                    .map(|p| {
                        let start = self.span();
                        let ty = self.ty(&p[1]);
                        let name = self.id(&p[0]);
                        Param {
                            ty,
                            name,
                            sponte: false,
                            mode: AstParamMode::Owned,
                            is_rest: false,
                            alias: None,
                            default: None,
                            span: self.finish(start),
                        }
                    })
                    .collect(),
                ret: if v[3].is_null() { None } else { Some(self.ty(&v[3])) },
                modifiers: vec![],
                posture: CallablePosture::SyncFinite,
                err: if v[5].is_null() { None } else { Some(self.ty(&v[5])) },
                body: Some(self.block(&v[4])),
                annotations: vec![],
                leading_trivia: vec![],
                kernel_head: false,
                is_arena: false,
            }),
            "var" => StmtKind::Var(VarDecl {
                mutability: if v[1] == "mut" {
                    AstMutability::Mutable
                } else {
                    AstMutability::Immutable
                },
                ty: Some(self.ty(&v[3])),
                binding: BindingPattern::Ident(self.id(&v[2])),
                init: Some(self.expr(&v[4])),
                await_form: None,
                compile_time: v[1] == "const",
            }),
            "return" => StmtKind::Return(ReturnStmt {
                value: if list(v).len() == 1 {
                    None
                } else {
                    Some(self.expr(&v[1]))
                },
            }),
            "if" => StmtKind::If(IfStmt {
                cond: self.expr(&v[1]),
                then: IfBody::Block(self.block(&v[2])),
                catch: None,
                else_: if v[3].is_null() {
                    None
                } else {
                    Some(ElseClause::Block { body: self.block(&v[3]), catch: None, leading_trivia: vec![] })
                },
            }),
            "for" => StmtKind::For(ForStmt {
                clauses: vec![ForClause { mode: ForMode::From, sources: vec![*self.expr(&v[2])] }],
                bindings: vec![vec![BindingPattern::Ident(self.id(&v[1]))]],
                conversions: vec![vec![None]],
                apud: vec![
                    v[3].as_str()
                        .map(|_| CoordinateBinding { label: None, binding: self.id(&v[3]) })
                        .into_iter()
                        .collect(),
                ],
                filum: None,
                mutability: AstMutability::Immutable,
                guard: None,
                filter: None,
                body: IfBody::Block(self.block(&v[4])),
                catch: None,
            }),
            _ => StmtKind::Expr(ExprStmt { expr: self.expr(v) }),
        };
        Stmt {
            id: span.start,
            span: self.finish(span),
            kind,
            annotations: vec![],
            leading_trivia: vec![],
            trailing_comment: None,
        }
    }
    fn program(&mut self, v: &V) -> Program {
        let statements = list(v).iter().map(|s| self.stmt(s)).collect();
        Program {
            statements,
            span: Span { start: 0, end: self.1 },
            shaped_operator_spans: vec![],
            end_trivia: vec![],
            region: None,
        }
    }
}
fn main() -> Result<(), String> {
    let args: Vec<_> = env::args().collect();
    if args.len() < 3 {
        return Err("usage: rust_import analyze|emit|reparse INPUT [AST_OUTPUT]".into());
    }
    let bytes = fs::read(&args[2]).map_err(|e| e.to_string())?;
    let pack = LocalePack::from_toml_path(workspace_locale_pack_path("en")).map_err(|e| format!("{e:?}"))?;
    let session = Session::new(
        Config::default()
            .with_target(Target::HirFaber)
            .with_locale_pack(pack),
    );
    match args[1].as_str() {
        "analyze" => {
            let tree: V = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
            let mut reader = Reader(Interner::new(), 0);
            let program = reader.program(&tree);
            if let Some(out) = args.get(3) {
                let syntax = ast_json::render(&program, &reader.0).map_err(|e| e.to_string())?;
                fs::write(out, syntax).map_err(|e| e.to_string())?;
            }
            let unit = analyze_imported_ast(&session, program, reader.0)
                .map_err(|d| format!("Faber analysis failed: {d:?}"))?;
            for d in &unit.diagnostics {
                eprintln!("{}: {}", d.code.as_deref().unwrap_or("diagnostic"), d.message)
            }
            let artifact =
                radix_module::hir::serialize::from_analyzed(&unit, &handroll::sha256_hex(&bytes), "imported.ast.json");
            let data = radix_hir_fhir::encode_sexp(&artifact).map_err(|e| format!("{e:?}"))?;
            print!("{data}");
        }
        "emit" => {
            let text = std::str::from_utf8(&bytes).map_err(|e| e.to_string())?;
            let unit = radix_module::hir::artifact::load_hir_sexp(text).map_err(|e| format!("{e:?}"))?;
            let result = compile_analyzed(&session, "imported.hir", "", unit);
            if !result.success() {
                return Err(format!("{:?}", result.diagnostics));
            }
            let Some(Output::Faber(out)) = result.output else {
                return Err("expected Faber".into());
            };
            print!("{}", out.code);
        }
        "reparse" => {
            let source = std::str::from_utf8(&bytes).map_err(|e| e.to_string())?;
            let parsed =
                radix_services::full_parse_inspection_for_source_with_config("output.fab", source, &session.config);
            if !parsed.success {
                return Err(format!("{} {:?}", parsed.text, parsed.errors));
            }
            let unit = radix_module::driver::analyze_source(&session, "output.fab", source, Default::default())
                .map_err(|d| format!("source analysis failed: {d:?}"))?;
            let result = compile_analyzed(&session, "output.fab", source, unit);
            let Some(Output::Faber(out)) = result.output else {
                return Err(format!("{:?}", result.diagnostics));
            };
            if out.code != source {
                return Err(format!("re-emission drift: {:?}", out.code));
            }
            print!("{}", parsed.text);
        }
        _ => return Err("expected analyze, emit or reparse".into()),
    }
    Ok(())
}
