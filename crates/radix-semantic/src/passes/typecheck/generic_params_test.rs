//! DEFER-059 ratchet: generic params stay rigid in bodies; call sites instantiate.

fn compile(source: &str) -> crate::test_support::AnalyzedFixture {
    crate::test_support::analyze_source_la(source)
}

fn accepts(source: &str) {
    let result = compile(source);
    assert!(result.is_ok(), "diagnostics: {:?}", result.diagnostics);
}

fn rejects_with_issue(source: &str, issue: &str) {
    let result = compile(source);
    assert!(
        !result.is_ok(),
        "expected failure, got: {:?}",
        result.diagnostics
    );
    assert!(
        result.diagnostics.iter().any(|diag| diag
            .args
            .iter()
            .any(|arg| arg.name == "issue" && arg.value == issue)),
        "expected diagnostic issue {issue:?}, got: {:?}",
        result.diagnostics
    );
}

#[test]
fn generic_union_pattern_binds_applied_witness() {
    // U-D1 pattern twin: a `casu` arm over an applied generic union binds
    // each payload field to the declared field type with the application's
    // witnesses in place of the params — never the raw `Type::Param` (the
    // builtin `trapped<R, T>` variants ride the same rail).
    accepts(
        r"discretio Cista<T> {
    Plena { T res }
}

functio legere(Cista<numerus> c) → numerus {
    discerne c {
        casu Plena sit res {
            redde res + 1
        }
    }
}",
    );
    // The witness is real: a text-only member access inside the arm is a
    // typed error, not an open hole that defers to MIR validation.
    rejects_with_issue(
        r"discretio Cista<T> {
    Plena { T res }
}

functio legere(Cista<numerus> c) → vacuum {
    discerne c {
        casu Plena sit res {
            nota res.longitudo()
        }
    }
}",
        "unknown_method",
    );
}

// ── shape generics (Phase 1A): implicit magnitudo binding ─────────────────

#[test]
fn shape_param_binds_rank_agnostic_across_concrete_ranks() {
    // D1: the bare `Figura` shape param is rank-agnostic — one generic
    // signature covers `[2, 2]`, `[4]`, and `[]` witnesses.
    accepts(
        r"functio sgd_step<magnitudo Figura>(tensor<f32, Figura> param, tensor<f32, Figura> grad, f32 lr) → tensor<f32, Figura> {
    sit tensor<f32, Figura> lr_fill ← param.reple(lr)
    sit tensor<f32, Figura> scaled ← grad ⊙ lr_fill
    redde param - scaled
}

incipit {
    sit tensor<f32, [2, 2]> p2 ← vacua
    sit tensor<f32, [2, 2]> g2 ← vacua
    sit tensor<f32, [2, 2]> r2 ← sgd_step(p2, g2, 0.1)
    sit tensor<f32, [4]> p1 ← vacua
    sit tensor<f32, [4]> g1 ← vacua
    sit tensor<f32, [4]> r1 ← sgd_step(p1, g1, 0.1)
    sit tensor<f32, []> p0 ← vacua
    sit tensor<f32, []> g0 ← vacua
    sit tensor<f32, []> r0 ← sgd_step(p0, g0, 0.1)
    nota r0.longitudo()
}",
    );
}

// ── shape-changing contracts (Phase 2A): symbolic methods in generic bodies ─

// ── method-level type params on generic classes ───────────

#[test]
fn generic_method_type_param_shadows_class_param_name() {
    // Method param A reuses the class param name and wins in the method
    // signature. Box<number> would reject "x" for the class witness, so
    // set<text>("x") accepting proves the method's A bound the call.
    accepts(
        r#"genus Box<A> {
    varia A hidden
    functio set<A>(A x) → A { redde x }
}

functio make() → Box<numerus> {
    redde Box { hidden = 1 }
}

incipit {
    sit Box<numerus> s ← make()
    sit textus t ← s.set<textus>("x")
    sit numerus n ← s.set<numerus>(5)
    nota t
    nota n
}"#,
    );
}

// --- S0-G8: rigid shape params on intrinsic-method calls ---

#[test]
fn whole_shape_generic_accepts_a_callers_own_size_params() {
    // K14a: `size Shape` is a root hole and must bind from the argument.
    // K14b: the argument's `[M, N]` names the caller's own rigid size
    // parameters, which must survive the call boundary so the caller's
    // `[M, N]` return annotation still matches.
    accepts(
        r"functio keep<magnitudo Shape>(tensor<f32, Shape> value) → tensor<f32, Shape> {
    redde value
}

functio caller<magnitudo M, magnitudo N>(tensor<f32, [M, N]> value) → tensor<f32, [M, N]> {
    redde keep(value)
}

incipit {
    sit tensor<f32, [2, 3]> value ← vacua
    nota caller(value).longitudo()
}",
    );
}

// --- A ranged list keeps its range while the element parameter is bound ---

// --- Size parameters of a generic class instantiate at the receiver ---

#[test]
fn applied_class_method_parameter_type_instantiates_size_param() {
    accepts(
        r"genus Capsa<magnitudo N> {
    varia vector<f32, magnitudo N> minima

    functio muta(vector<f32, magnitudo N> offset) → vector<f32, magnitudo N> {
        redde offset
    }
}

functio a(Capsa<3> b, vector<f32, magnitudo 3> o) → vector<f32, magnitudo 3> {
    redde b.muta(o)
}",
    );
}

// --- Type parameters of a generic class instantiate at the receiver ---

#[test]
fn applied_nested_generic_class_method_instantiates() {
    accepts(
        r"genus Cista<T> {
    varia T res

    functio accipe() → T {
        redde ego.res
    }
}

functio a(Cista<Cista<numerus>> b) → Cista<numerus> {
    redde b.accipe()
}",
    );
    rejects_with_issue(
        r"genus Cista<T> {
    varia T res

    functio accipe() → T {
        redde ego.res
    }
}

functio a(Cista<Cista<numerus>> b) → numerus {
    redde b.accipe()
}",
        "return_type_mismatch",
    );
}

#[test]
fn applied_two_parameter_class_method_instantiates_each() {
    accepts(
        r"genus Par<K, V> {
    varia K clavis
    varia V valor

    functio accipeValor() → V {
        redde ego.valor
    }
}

functio a(Par<textus, numerus> p) → numerus {
    redde p.accipeValor()
}",
    );
    rejects_with_issue(
        r"genus Par<K, V> {
    varia K clavis
    varia V valor

    functio accipeValor() → V {
        redde ego.valor
    }
}

functio a(Par<textus, numerus> p) → textus {
    redde p.accipeValor()
}",
        "return_type_mismatch",
    );
}
