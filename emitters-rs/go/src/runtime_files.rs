//! Embedded Go runtime shipped with the emitter.
pub static FILES: &[(&str, &str)] = &[
    ("dec.go", include_str!("../runtime/dec.go")),
    ("exact.go", include_str!("../runtime/exact.go")),
    ("format.go", include_str!("../runtime/format.go")),
    ("frame.go", include_str!("../runtime/frame.go")),
    ("go.mod", include_str!("../runtime/go.mod")),
    ("inf.go", include_str!("../runtime/inf.go")),
    ("instans.go", include_str!("../runtime/instans.go")),
    ("intervallum.go", include_str!("../runtime/intervallum.go")),
    ("kernel.go", include_str!("../runtime/kernel.go")),
    ("leaf.go", include_str!("../runtime/leaf.go")),
    ("leaf_clock.go", include_str!("../runtime/leaf_clock.go")),
    (
        "leaf_entropy.go",
        include_str!("../runtime/leaf_entropy.go"),
    ),
    ("leaf_exit.go", include_str!("../runtime/leaf_exit.go")),
    ("leaf_fs.go", include_str!("../runtime/leaf_fs.go")),
    (
        "leaf_fs_path.go",
        include_str!("../runtime/leaf_fs_path.go"),
    ),
    (
        "leaf_http_client.go",
        include_str!("../runtime/leaf_http_client.go"),
    ),
    (
        "leaf_http_server.go",
        include_str!("../runtime/leaf_http_server.go"),
    ),
    (
        "leaf_http_shared.go",
        include_str!("../runtime/leaf_http_shared.go"),
    ),
    (
        "leaf_machine.go",
        include_str!("../runtime/leaf_machine.go"),
    ),
    (
        "leaf_machine_darwin.go",
        include_str!("../runtime/leaf_machine_darwin.go"),
    ),
    (
        "leaf_machine_linux.go",
        include_str!("../runtime/leaf_machine_linux.go"),
    ),
    (
        "leaf_machine_other.go",
        include_str!("../runtime/leaf_machine_other.go"),
    ),
    (
        "leaf_process.go",
        include_str!("../runtime/leaf_process.go"),
    ),
    (
        "leaf_process_group_other.go",
        include_str!("../runtime/leaf_process_group_other.go"),
    ),
    (
        "leaf_process_group_unix.go",
        include_str!("../runtime/leaf_process_group_unix.go"),
    ),
    ("leaf_stdio.go", include_str!("../runtime/leaf_stdio.go")),
    (
        "leaf_stdio_tty_darwin.go",
        include_str!("../runtime/leaf_stdio_tty_darwin.go"),
    ),
    (
        "leaf_stdio_tty_linux.go",
        include_str!("../runtime/leaf_stdio_tty_linux.go"),
    ),
    (
        "leaf_stdio_write.go",
        include_str!("../runtime/leaf_stdio_write.go"),
    ),
    ("leaf_tcp.go", include_str!("../runtime/leaf_tcp.go")),
    (
        "leaf_websocket.go",
        include_str!("../runtime/leaf_websocket.go"),
    ),
    ("matrix.go", include_str!("../runtime/matrix.go")),
    ("order.go", include_str!("../runtime/order.go")),
    ("regex.go", include_str!("../runtime/regex.go")),
    ("rt.go", include_str!("../runtime/rt.go")),
    ("sermo.go", include_str!("../runtime/sermo.go")),
    ("sermo_read.go", include_str!("../runtime/sermo_read.go")),
    ("sparsa.go", include_str!("../runtime/sparsa.go")),
    ("stdin.go", include_str!("../runtime/stdin.go")),
    ("tensor.go", include_str!("../runtime/tensor.go")),
    (
        "tensor_neural.go",
        include_str!("../runtime/tensor_neural.go"),
    ),
    ("text.go", include_str!("../runtime/text.go")),
    (
        "textcase_table.go",
        include_str!("../runtime/textcase_table.go"),
    ),
    ("trap.go", include_str!("../runtime/trap.go")),
    ("tuple.go", include_str!("../runtime/tuple.go")),
    ("valor.go", include_str!("../runtime/valor.go")),
    ("vector.go", include_str!("../runtime/vector.go")),
];
