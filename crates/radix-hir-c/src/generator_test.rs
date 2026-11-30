use crate::test_support::{program, rejected_construct, run_c};

fn frame_typedef<'a>(code: &'a str, frame: &str) -> &'a str {
    let closing = format!("}} {frame};");
    let end = code
        .find(&closing)
        .unwrap_or_else(|| panic!("missing {closing:?} in generated code:\n{code}"));
    let start = code[..end]
        .rfind("typedef struct {")
        .unwrap_or_else(|| panic!("missing typedef for {frame} in generated code:\n{code}"));
    &code[start..end + closing.len()]
}

fn function_definition<'a>(code: &'a str, name: &str) -> &'a str {
    let marker = format!("{name}(");
    let signature = code
        .lines()
        .find(|line| line.contains(&marker) && line.trim_end().ends_with('{'))
        .unwrap_or_else(|| panic!("missing definition of {name} in generated code:\n{code}"));
    let start = code
        .find(signature)
        .unwrap_or_else(|| panic!("missing signature {signature:?} in generated code:\n{code}"));
    let open = start
        + signature.find('{').unwrap_or_else(|| {
            panic!("missing opening brace in definition {signature:?}:\n{code}")
        });
    let mut depth = 0;
    for (offset, ch) in code[open..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return &code[start..open + offset + 1];
                }
            }
            _ => {}
        }
    }
    panic!("unterminated definition of {name} in generated code:\n{code}");
}

fn frame_fields(typedef: &str) -> Vec<&str> {
    typedef
        .lines()
        .filter_map(|line| {
            let declaration = line.trim();
            if declaration.starts_with('}') {
                return None;
            }
            declaration
                .strip_suffix(';')
                .and_then(|field| field.split_whitespace().last())
        })
        .collect()
}

fn declares_local(body: &str, name: &str) -> bool {
    body.lines().any(|line| {
        let declaration = line.split('=').next().unwrap_or(line).trim();
        let final_token = declaration
            .strip_suffix(';')
            .unwrap_or(declaration)
            .split_whitespace()
            .last()
            .unwrap_or_default();
        final_token.trim_start_matches('*') == name
    })
}

#[test]
fn async_generator_method_has_a_named_refusal() {
    let construct = rejected_construct(
        "async-generator-method.fab",
        "class Source { fn values() async generator → int { yield 1 } }\nmain async {}",
    );
    assert_eq!(construct, "generator method");
}

#[test]
fn failable_async_generator_has_a_named_refusal() {
    let construct = rejected_construct(
        "failable-async-generator.fab",
        "fn values() async generator → int ⇥ string { yield 1 }\nmain async { for from values() let value {} }",
    );
    assert_eq!(construct, "failable generator");
}

#[test]
fn generator_method_has_a_named_refusal() {
    let construct = rejected_construct(
        "generator-method.fab",
        "class Source { fn values() generator → int { yield 1 } }\nmain {}",
    );
    assert_eq!(construct, "generator method");
}

#[test]
fn failable_generator_has_a_named_refusal() {
    let construct = rejected_construct(
        "failable-generator.fab",
        "fn values() generator → int ⇥ string { yield 1 }\nmain { values() }",
    );
    assert_eq!(construct, "failable generator");
}

#[test]
fn reference_parameter_generator_has_a_named_refusal() {
    let construct = rejected_construct(
        "reference-generator.fab",
        "fn values(ref int n) generator → int { yield n }\nmain {\n    let int n ← 0\n    values(n)\n}",
    );
    assert_eq!(construct, "generator with a reference parameter");
}

#[test]
fn mutable_reference_parameter_generator_has_a_named_refusal() {
    let construct = rejected_construct(
        "mutable-reference-generator.fab",
        "fn values(mut int n) generator → int { yield n }\nmain {\n    mut int n ← 0\n    values(mut n)\n}",
    );
    assert_eq!(construct, "generator with a reference parameter");
}

#[test]
fn ordinary_mutable_reference_parameter_remains_supported() {
    let code = program(
        "ordinary-reference.fab",
        "fn increment(mut int n) → int {\n    n ← n + 1\n    return n\n}\nmain {\n    mut int n ← 0\n    print increment(mut n)\n}",
    );
    assert!(code.contains("f_increment"));
}

#[test]
fn yield_inside_match_has_a_named_refusal() {
    let construct = rejected_construct(
        "yield-in-match.fab",
        "fn values() generator → int {\n    let int n ← 1\n    match n {\n        case _ { yield n }\n    }\n}\nmain { for from values() let value {} }",
    );
    assert_eq!(construct, "yield inside match");
}

#[test]
fn yield_in_from_loop_inside_if_then_has_a_named_refusal() {
    let construct = rejected_construct(
        "yield-in-from-loop-inside-if-then.fab",
        "fn values() generator → int {\n    let list<int> xs ← [1, 2]\n    if true {\n        for from xs let n { yield n }\n    }\n}\nmain { for from values() let value {} }",
    );
    assert_eq!(construct, "yield inside iteration loop");
}

#[test]
fn yield_in_from_loop_inside_if_else_has_a_named_refusal() {
    let construct = rejected_construct(
        "yield-in-from-loop-inside-if-else.fab",
        "fn values() generator → int {\n    let list<int> xs ← [1, 2]\n    if false {} else {\n        for from xs let n { yield n }\n    }\n}\nmain { for from values() let value {} }",
    );
    assert_eq!(construct, "yield inside iteration loop");
}

#[test]
fn closure_in_generator_body_has_a_named_refusal() {
    let construct = rejected_construct(
        "closure-in-generator.fab",
        "fn values() generator → int {\n    let () → void noop ← () → void ∴ do {}\n    yield 1\n}\nmain { for from values() let value {} }",
    );
    assert_eq!(construct, "closure in a generator body");
}

#[test]
fn generator_consuming_a_generator_stays_lazy() {
    assert_eq!(
        run_c(
            "fn naturals() generator → int {\n    mut int i ← 0\n    while true {\n        yield i\n        i ← i + 1\n    }\n}\nfn evens() generator → int {\n    for from naturals() let n {\n        if n % 2 ≡ 0 { yield n }\n    }\n}\nmain {\n    for from evens() let n {\n        print n\n        if n ≥ 4 { break }\n    }\n}"
        ),
        "0\n2\n4\n",
    );
}

#[test]
fn generator_consumed_with_arguments_interleaves() {
    assert_eq!(
        run_c(
            "fn scaled(int base) generator → int {\n    mut int i ← 0\n    while i ≺ 2 {\n        yield base + i\n        i ← i + 1\n    }\n}\nfn doubled() generator → int {\n    for from scaled(10) let n { yield n * 2 }\n}\nmain { for from doubled() let n { print n } }"
        ),
        "20\n22\n",
    );
}

#[test]
fn generator_consuming_a_generator_through_two_levels_stays_lazy() {
    assert_eq!(
        run_c(
            "fn naturals() generator → int {\n    mut int i ← 0\n    while true {\n        yield i\n        i ← i + 1\n    }\n}\nfn evens() generator → int {\n    for from naturals() let n {\n        if n % 2 ≡ 0 { yield n }\n    }\n}\nfn every_fourth() generator → int {\n    for from evens() let n {\n        if n % 4 ≡ 0 { yield n }\n    }\n}\nmain {\n    for from every_fourth() let n {\n        print n\n        if n ≥ 8 { break }\n    }\n}"
        ),
        "0\n4\n8\n",
    );
}

#[test]
fn generator_consuming_a_generator_twice_interleaves() {
    assert_eq!(
        run_c(
            "fn pair() generator → int {\n    yield 1\n    yield 2\n}\nfn twice() generator → int {\n    for from pair() let n { yield n }\n    for from pair() let n { yield n + 10 }\n}\nmain { for from twice() let n { print n } }"
        ),
        "1\n2\n11\n12\n",
    );
}

#[test]
fn generator_consuming_a_generator_declared_later_orders_frames() {
    let code = program(
        "generator-consuming-later.fab",
        "fn evens() generator → int {\n    for from naturals() let n {\n        if n % 2 ≡ 0 { yield n }\n    }\n}\nfn naturals() generator → int {\n    mut int i ← 0\n    while true {\n        yield i\n        i ← i + 1\n    }\n}\nmain { for from evens() let n { print n } }",
    );
    let naturals = code
        .find("} f_naturals_frame;")
        .unwrap_or_else(|| panic!("missing inner frame typedef:\n{code}"));
    let evens = code
        .find("} f_evens_frame;")
        .unwrap_or_else(|| panic!("missing outer frame typedef:\n{code}"));
    assert!(
        naturals < evens,
        "inner frame declared later in source does not precede its holder:\n{code}"
    );
}

#[test]
fn generator_consuming_a_generator_embeds_the_inner_frame() {
    let code = program(
        "generator-consuming-generator.fab",
        "fn naturals() generator → int {\n    mut int i ← 0\n    while true {\n        yield i\n        i ← i + 1\n    }\n}\nfn evens() generator → int {\n    for from naturals() let n {\n        if n % 2 ≡ 0 { yield n }\n    }\n}\nmain { for from evens() let n { print n } }",
    );
    let outer = frame_typedef(&code, "f_evens_frame");
    let inner_field = outer
        .lines()
        .filter(|line| line.trim().starts_with("f_naturals_frame "))
        .filter_map(|line| line.trim().strip_suffix(';'))
        .filter_map(|field| field.split_whitespace().last())
        .next()
        .unwrap_or_else(|| panic!("outer frame embeds no inner frame:\n{outer}"));
    let fields = frame_fields(outer);
    assert!(
        fields.iter().any(|field| field.starts_with("faber_o")),
        "missing inner output cell from outer frame:\n{outer}"
    );
    assert!(
        fields.contains(&"l_n"),
        "missing loop binder field from outer frame:\n{outer}"
    );
    let naturals = code
        .find("} f_naturals_frame;")
        .unwrap_or_else(|| panic!("missing inner frame typedef:\n{code}"));
    let evens = code
        .find("} f_evens_frame;")
        .unwrap_or_else(|| panic!("missing outer frame typedef:\n{code}"));
    assert!(
        naturals < evens,
        "inner frame typedef does not precede the frame that embeds it:\n{code}"
    );
    let resume = function_definition(&code, "f_evens_resume");
    assert!(
        resume.contains(&format!("naturals_resume(&faber_g->{inner_field}")),
        "resume does not address the embedded frame through faber_g:\n{resume}"
    );
    assert!(
        !declares_local(resume, &inner_field),
        "resume declares the embedded frame as a C local:\n{resume}"
    );
    let resume_body = resume.split_once('{').map_or(resume, |(_, body)| body);
    assert!(
        !resume_body.lines().any(|line| line.contains("_frame *")),
        "resume declares a frame pointer local:\n{resume}"
    );
}

#[test]
fn generator_consuming_itself_has_a_named_refusal() {
    let construct = rejected_construct(
        "recursive-generator.fab",
        "fn values() generator → int {\n    for from values() let n { yield n }\n}\nmain { for from values() let value {} }",
    );
    assert_eq!(construct, "recursive generator");
}

#[test]
fn generator_cycle_through_three_generators_has_a_named_refusal() {
    let construct = rejected_construct(
        "three-generator-cycle.fab",
        "fn odds() generator → int {\n    for from evens() let n { yield n }\n}\nfn evens() generator → int {\n    for from halves() let n { yield n }\n}\nfn halves() generator → int {\n    for from odds() let n { yield n }\n}\nmain { for from odds() let value {} }",
    );
    assert_eq!(construct, "recursive generator");
}

#[test]
fn mutually_recursive_generators_have_a_named_refusal() {
    let construct = rejected_construct(
        "mutually-recursive-generator.fab",
        "fn odds() generator → int {\n    for from evens() let n { yield n }\n}\nfn evens() generator → int {\n    for from odds() let n { yield n }\n}\nmain { for from odds() let value {} }",
    );
    assert_eq!(construct, "recursive generator");
}

#[test]
fn direct_generator_call_outside_for_from_has_a_named_refusal() {
    let construct = rejected_construct(
        "generator-call-outside-for-from.fab",
        "fn values() generator → int { yield 1 }\nmain { values() }",
    );
    assert_eq!(construct, "generator call outside for from");
}

#[test]
fn ordinary_cursor_value_binding_stays_refused() {
    let construct = rejected_construct(
        "cursor-value.fab",
        "fn values() generator → int { yield 1 }\nmain { let iterator<int> x ← values() }",
    );
    assert_eq!(construct, "async or generator type");
}

#[test]
fn cursor_argument_to_a_call_stays_refused() {
    let construct = rejected_construct(
        "cursor-argument.fab",
        "fn consume(iterator<int> values) → int { return 0 }\nfn values() generator → int { yield 1 }\nmain { consume(values()) }",
    );
    assert_eq!(construct, "async or generator type");
}

#[test]
fn direct_generator_call_prints_its_yields_as_a_list() {
    assert_eq!(
        run_c("fn pair() generator → int {\n    yield 1\n    yield 2\n}\nmain { print pair() }"),
        "[1, 2]\n",
    );
}

#[test]
fn direct_generator_call_with_arguments_prints_its_yields_as_a_list() {
    assert_eq!(
        run_c(
            "fn scaled(int base) generator → int {\n    yield base\n    yield base + 1\n}\nmain { print scaled(10) }"
        ),
        "[10, 11]\n",
    );
}

#[test]
fn direct_generator_call_converts_to_a_list() {
    assert_eq!(
        run_c(
            "fn pair() generator → int {\n    yield 1\n    yield 2\n}\nmain {\n    let list<int> all ← pair() ↦ list<int>\n    print all.length()\n}"
        ),
        "2\n",
    );
}

#[test]
fn materialized_cursor_still_collects_every_yield_on_c() {
    assert_eq!(
        run_c(
            "fn pair() generator → int {\n    yield 1\n    yield 2\n}\nmain {\n    print pair()\n    let list<int> all ← pair() ↦ list<int>\n    print all.length()\n    mut int total ← 0\n    for from pair() let n {\n        total ← total + n\n    }\n    print total\n}"
        ),
        "[1, 2]\n2\n3\n",
    );
}

#[test]
fn generator_emits_persistent_frame_fields_and_resume_switch() {
    let code = program(
        "generator-frame.fab",
        "fn values(int start) generator → int {\n    mut int n ← start\n    for range 0 ‥ 2 let i { yield n + i }\n}\nmain { for from values(4) let n { print n } }",
    );
    let typedef = frame_typedef(&code, "f_values_frame");
    assert!(
        typedef.starts_with("typedef struct {\n    int32_t state;"),
        "frame state is not the first field:\n{typedef}"
    );
    let fields = frame_fields(typedef);
    for field in ["p_start", "l_n", "l_i"] {
        assert!(
            fields.contains(&field),
            "missing {field} declaration from frame typedef:\n{typedef}"
        );
    }
    for prefix in ["faber_a", "faber_e", "faber_r"] {
        assert!(
            fields.iter().any(|field| {
                field.strip_prefix(prefix).is_some_and(|suffix| {
                    !suffix.is_empty() && suffix.bytes().all(|b| b.is_ascii_digit())
                })
            }),
            "missing numbered {prefix} field from frame typedef:\n{typedef}"
        );
    }

    let init = function_definition(&code, "f_values_init");
    assert!(
        init.contains("faber_g->p_start ="),
        "initializer does not store p_start in the frame:\n{init}"
    );
    let resume = function_definition(&code, "f_values_resume");
    assert!(resume.contains("switch (faber_g->state)"), "{resume}");
    for field in fields {
        assert!(
            resume.contains(&format!("faber_g->{field}")),
            "resume does not access frame field {field} through faber_g:\n{resume}"
        );
        assert!(
            !declares_local(resume, field),
            "resume redeclares frame field {field} as a local:\n{resume}"
        );
    }
}

#[test]
fn generator_local_inside_while_is_a_frame_field() {
    let code = program(
        "generator-while-local.fab",
        "fn values() generator → int {\n    while true {\n        let int nested ← 7\n        yield nested\n    }\n}\nmain { for from values() let n { print n } }",
    );
    let typedef = frame_typedef(&code, "f_values_frame");
    assert!(
        frame_fields(typedef).contains(&"l_nested"),
        "local declared inside a while body is missing from the frame:\n{typedef}"
    );
}

#[test]
fn generator_prototypes_carry_one_semicolon_each() {
    let code = program(
        "generator-prototype.fab",
        "fn values() generator → int { yield 1 }\nmain { for from values() let n { print n } }",
    );
    let init = code
        .lines()
        .find(|line| line.contains("f_values_init(") && line.ends_with(';'));
    let resume = code
        .lines()
        .find(|line| line.contains("f_values_resume(") && line.ends_with(';'));
    assert!(
        init.is_some() && resume.is_some(),
        "missing prototype lines:\n{code}"
    );
    for line in [init.unwrap(), resume.unwrap()] {
        assert!(!line.contains(";;"), "doubled semicolon in {line}");
    }
    // The `for (;;)` resume loop is the only legitimate doubled semicolon.
    let doubled = code
        .lines()
        .filter(|line| line.contains(";;") && !line.contains("for (;;)"))
        .collect::<Vec<_>>();
    assert!(
        doubled.is_empty(),
        "doubled semicolons outside the resume loop:\n{}",
        doubled.join("\n")
    );
}

#[test]
fn infinite_async_generator_terminates_after_consumer_break() {
    assert_eq!(
        run_c(
            "fn naturals() async generator → int {\n    mut int i ← 0\n    while true {\n        print \"produce §\"(i)\n        yield i\n        i ← i + 1\n    }\n}\nmain async {\n    for from naturals() let n {\n        print \"consume §\"(n)\n        if n ≥ 1 { break }\n    }\n    print \"done\"\n}"
        ),
        "produce 0\nconsume 0\nproduce 1\nconsume 1\ndone\n",
    );
}

#[test]
fn async_generator_awaits_a_local_finite_async_call_between_yields() {
    assert_eq!(
        run_c(
            "fn value() async → int {\n    return 7\n}\nfn values() async generator → int {\n    yield 1\n    let int awaited ↢ value()\n    yield awaited\n}\nmain async {\n    for from values() let n { print n }\n}"
        ),
        "1\n7\n",
    );
}

#[test]
fn sync_generator_interleaves_with_consumer() {
    assert_eq!(
        run_c(
            "fn three() generator → int {\n    for range 0 ‥ 3 let i {\n        print \"produce §\"(i)\n        yield i\n    }\n}\nmain { for from three() let n { print \"consume §\"(n) } }"
        ),
        "produce 0\nconsume 0\nproduce 1\nconsume 1\nproduce 2\nconsume 2\n",
    );
}

#[test]
fn infinite_sync_generator_terminates_after_consumer_break() {
    assert_eq!(
        run_c(
            "fn naturals() generator → int {\n    mut int i ← 0\n    while true {\n        print \"produce §\"(i)\n        yield i\n        i ← i + 1\n    }\n}\nmain {\n    for from naturals() let n {\n        print \"consume §\"(n)\n        if n ≥ 1 { break }\n    }\n    print \"done\"\n}"
        ),
        "produce 0\nconsume 0\nproduce 1\nconsume 1\ndone\n",
    );
}

#[test]
fn generator_parameter_and_yield_nested_in_range_and_while_resume() {
    assert_eq!(
        run_c(
            "fn values(int base) generator → int {\n    mut int row ← 0\n    while row ≺ 2 {\n        for range 0 ‥ 2 let column { yield base + row * 10 + column }\n        row ← row + 1\n    }\n}\nmain { for from values(3) let n { print n } }"
        ),
        "3\n4\n13\n14\n",
    );
}

#[test]
fn lazy_cursor_corpus_cases_pass_on_c() {
    let cases = [
        (
            "generator-consuming-an-infinite-generator-stays-lazy",
            include_str!(
                "../../../corpus/behavior/lazy-cursor/generator-consuming-an-infinite-generator-stays-lazy/main.fab"
            ),
        ),
        (
            "infinite-async-cursor-with-early-break-terminates",
            include_str!(
                "../../../corpus/behavior/lazy-cursor/infinite-async-cursor-with-early-break-terminates/main.fab"
            ),
        ),
        (
            "infinite-sync-cursor-with-early-break-terminates",
            include_str!(
                "../../../corpus/behavior/lazy-cursor/infinite-sync-cursor-with-early-break-terminates/main.fab"
            ),
        ),
        (
            "materialized-cursor-still-collects-every-yield",
            include_str!(
                "../../../corpus/behavior/lazy-cursor/materialized-cursor-still-collects-every-yield/main.fab"
            ),
        ),
        (
            "sync-cursor-step-interleaves-producer-and-consumer",
            include_str!(
                "../../../corpus/behavior/lazy-cursor/sync-cursor-step-interleaves-producer-and-consumer/main.fab"
            ),
        ),
    ];
    for (name, corpus) in cases {
        let (_, source_and_oracle) = corpus
            .split_once("+++ faber\n")
            .unwrap_or_else(|| panic!("{name} has no Faber source section"));
        let (source, expected) = source_and_oracle
            .split_once("\n+++ text stdout\n")
            .unwrap_or_else(|| panic!("{name} has no stdout oracle"));
        assert_eq!(run_c(source), expected, "{name}");
    }
}

#[test]
fn async_cursor_corpus_case_passes_on_c() {
    let corpus = include_str!(
        "../../../corpus/behavior/cursor-stream/async-cursor-itera-materializes-yields-in-order/main.fab"
    );
    let (_, source_and_oracle) = corpus
        .split_once("+++ faber\n")
        .expect("missing Faber source section");
    let (source, expected) = source_and_oracle
        .split_once("\n+++ text stdout\n")
        .expect("missing stdout oracle");
    assert_eq!(run_c(source), expected);
}

#[test]
fn async_generator_consuming_an_async_generator_interleaves() {
    assert_eq!(
        run_c(
            "fn naturals() async generator → int {\n    mut int i ← 0\n    while true {\n        print \"produce §\"(i)\n        yield i\n        i ← i + 1\n    }\n}\nfn evens() async generator → int {\n    for from naturals() let n {\n        if n % 2 ≡ 0 { yield n }\n    }\n}\nmain async {\n    for from evens() let n {\n        print \"consume §\"(n)\n        if n ≥ 4 { break }\n    }\n}"
        ),
        "produce 0\nconsume 0\nproduce 1\nproduce 2\nconsume 2\nproduce 3\nproduce 4\nconsume 4\n",
    );
}

#[test]
fn direct_text_generator_call_prints_and_converts_quoted_elements() {
    assert_eq!(
        run_c(
            "fn words() generator → string {\n    yield \"alpha\"\n    yield \"beta\"\n}\nmain {\n    print words()\n    let list<string> all ← words() ↦ list<string>\n    print all\n}"
        ),
        "[\"alpha\", \"beta\"]\n[\"alpha\", \"beta\"]\n",
    );
}

#[test]
fn direct_empty_generator_call_prints_an_empty_list() {
    assert_eq!(
        run_c("fn none() generator → int {}\nmain { print none() }"),
        "[]\n",
    );
}
