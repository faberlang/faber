//! `main` cut before its oracle prints, for the single-module lowering
//! harness, which has no Norma import resolver: a console sink is a method
//! call on the Norma provider, which the product's driver lowers before the
//! module, and MIR lowering refuses it in a module lowered alone.

/// The `+++ faber` body of `case`, its `norma:console` import gone and `main`
/// cut at its first console print: a block whose body only prints goes with
/// its prints, and every block left open there, `main` included, is closed.
/// The kernels and the tensors `main` hands them are untouched.
pub fn body(case: &str) -> String {
    let body = case
        .split_once("+++ faber\n")
        .expect("a `+++ faber` section")
        .1
        .split("\n+++ ")
        .next()
        .unwrap()
        .replace("import from \"norma:console\"\n\n", "")
        .replace("importa ex \"norma:console\"\n\n", "");
    let mut lines: Vec<&str> = body.lines().take_while(|line| !prints(line)).collect();
    while lines
        .last()
        .is_some_and(|line| line.trim_end().ends_with('{') || line.trim().is_empty())
    {
        lines.pop();
    }
    let open: isize = lines
        .iter()
        .filter(|line| !line.trim_start().starts_with('#'))
        .map(|line| line.matches('{').count() as isize - line.matches('}').count() as isize)
        .sum();
    let mut source = lines.join("\n");
    source.push('\n');
    for _ in 0..open.max(1) {
        source.push_str("}\n");
    }
    source
}

/// Whether `line` is a console print, not a comment naming one.
fn prints(line: &str) -> bool {
    !line.trim_start().starts_with('#') && line.contains("console.out ⇇ ")
}
