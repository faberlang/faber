//! Runner proof for the sort expression `ordinata via ascendens|descendens
//! ex|de <source> [fixum p { redde key }]`: always a new
//! list, stable in both directions, keys or values by the source word.

use super::*;
use crate::codegen::Target;
use crate::driver::{Config, Session};
use crate::mir::run_source;

fn run_lines(source: &str) -> Vec<String> {
    let mut host = BufferHost::default();
    let session = Session::new(
        Config::default()
            .with_target(Target::HirTypeScript)
            .with_latin_locale(),
    );
    if let Err(error) = run_source(&session, "test.fab", source, &mut host) {
        panic!("sort expression fixture should run: {error:?}");
    }
    host.stdout_lines
}

const PERSONAE: &str = r"
genus Persona {
    varia textus nomen
    varia numerus aetas
}

functio nomina(lista<Persona> ps) → lista<textus> {
    redde ps.mappata(Persona p ∴ p.nomen)
}
";

#[test]
fn sort_expression_body_key_is_stable_in_both_directions() {
    let lines = run_lines(&format!(
        "{PERSONAE}
incipit {{
    sit lista<Persona> ps ← [Persona {{ nomen = \"l\", aetas = 30 }}, Persona {{ nomen = \"m\", aetas = 30 }}, Persona {{ nomen = \"a\", aetas = 25 }}, Persona {{ nomen = \"c\", aetas = 25 }}]
    nota nomina(ordinata via ascendens ex ps sit p {{ redde p.aetas }})
    nota nomina(ordinata via descendens ex ps sit p {{ redde p.aetas }})
    sit lista<numerus> e ← []
    nota ordinata via ascendens ex e
}}
"
    ));
    assert_eq!(lines, vec![r#"["a", "c", "l", "m"]"#, r#"["l", "m", "a", "c"]"#, "[]"]);
}

