use std::io::Cursor;

use crate::Valor;
use crate::frame::{
    sermo_open, sermo_set_opener, try_sermo_materialize_lista, try_sermo_materialize_octeti,
    try_sermo_materialize_textus, try_sermo_materialize_valor,
};
use crate::in_process::run_reader;

fn open(route: &str, opener: Valor) -> crate::Sermo {
    let mut sermo = sermo_open(route);
    sermo_set_opener(&mut sermo, opener);
    sermo
}

#[test]
fn captures_args_stdin_stdout_stderr_and_exit_code() {
    let args = vec!["emit".to_owned(), "-".to_owned()];
    let mut cursor = Cursor::new(b"hello\nworld".to_vec());
    let out = run_reader(&args, &mut cursor, || {
        crate::trap::exit_on_trap();
        let mut s = open("processus:argumenta", Valor::Nihil);
        let argv: Vec<String> = try_sermo_materialize_lista(&mut s).expect("argv");
        assert_eq!(argv, vec!["emit".to_owned(), "-".to_owned()]);

        let mut s = open("consolum:desinit", Valor::Nihil);
        assert_eq!(
            try_sermo_materialize_valor(&mut s).expect("desinit before"),
            Valor::Bivalens(false)
        );

        let mut s = open("consolum:lege", Valor::Nihil);
        assert_eq!(try_sermo_materialize_textus(&mut s).expect("lege"), "hello");

        let mut s = open("consolum:hauri", Valor::Numerus(64));
        assert_eq!(
            try_sermo_materialize_octeti(&mut s).expect("hauri"),
            b"world".to_vec()
        );

        let mut s = open("consolum:desinit", Valor::Nihil);
        assert_eq!(
            try_sermo_materialize_valor(&mut s).expect("desinit after"),
            Valor::Bivalens(true)
        );

        let mut s = open("consolum:dic", Valor::Textus("out-text".to_owned()));
        let _ = try_sermo_materialize_valor(&mut s).expect("dic");

        let mut s = open("consolum:funde", Valor::Octeti(b"!".to_vec()));
        let _ = try_sermo_materialize_valor(&mut s).expect("funde");

        let mut s = open("consolum:mone", Valor::Textus("err-text".to_owned()));
        let _ = try_sermo_materialize_valor(&mut s).expect("mone");

        let mut s = open("processus:exi", Valor::Numerus(2));
        let _ = try_sermo_materialize_valor(&mut s);
        unreachable!("exit must unwind");
    });

    assert_eq!(out.status, 2);
    assert_eq!(out.stdout, b"out-text!");
    assert_eq!(out.stderr, b"err-text");
}
