use super::*;

pub(super) fn cli_type(v: &CliTypeWire) -> Sexp {
    let tag = match v {
        CliTypeWire::Textus => "text",
        CliTypeWire::Numerus => "int",
        CliTypeWire::Fractus => "float",
        CliTypeWire::Bivalens => "bool",
        CliTypeWire::Octeti => "bytes",
        CliTypeWire::Ignotum => "unknown",
        CliTypeWire::ListaTextus => "text-list",
        CliTypeWire::ListaNumerus => "int-list",
    };
    Sexp::Symbol(tag.into())
}

pub(super) fn read_cli_type(v: &Sexp) -> Result<CliTypeWire, HirArtifactError> {
    let Sexp::Symbol(tag) = v else {
        return Err(invalid("expected CLI type"));
    };
    Ok(match tag.as_str() {
        "text" => CliTypeWire::Textus,
        "int" => CliTypeWire::Numerus,
        "float" => CliTypeWire::Fractus,
        "bool" => CliTypeWire::Bivalens,
        "bytes" => CliTypeWire::Octeti,
        "unknown" => CliTypeWire::Ignotum,
        "text-list" => CliTypeWire::ListaTextus,
        "int-list" => CliTypeWire::ListaNumerus,
        _ => return Err(invalid("unknown CLI type")),
    })
}

pub(super) fn cli_default(v: &CliDefaultWire) -> Sexp {
    match v {
        CliDefaultWire::Text(s) => node("text", [text(s)]),
        CliDefaultWire::Integer(n) => node("int", [encode_i128(i128::from(*n))]),
        CliDefaultWire::Float(f) => node("float", [encode_f64(*f)]),
        CliDefaultWire::Bool(b) => node("bool", [bool_atom(*b)]),
        CliDefaultWire::Nil => node("nil", []),
        CliDefaultWire::Expr(s) => node("expr", [text(s)]),
    }
}

pub(super) fn read_cli_default(v: &Sexp) -> Result<CliDefaultWire, HirArtifactError> {
    let (tag, rest) = index_tag(v)?;
    let expected = match tag {
        "text" | "int" | "float" | "bool" | "expr" => 1,
        "nil" => 0,
        _ => return Err(invalid("unknown node variant")),
    };
    if rest.len() != expected {
        return Err(invalid("node arity mismatch"));
    }
    Ok(match tag {
        "text" => CliDefaultWire::Text(read_text(&rest[0])?),
        "int" => CliDefaultWire::Integer(read_i64(&rest[0])?),
        "float" => CliDefaultWire::Float(decode_f64(&rest[0])?),
        "bool" => CliDefaultWire::Bool(read_bool(&rest[0])?),
        "nil" => CliDefaultWire::Nil,
        "expr" => CliDefaultWire::Expr(read_text(&rest[0])?),
        _ => return Err(invalid("unknown CLI default")),
    })
}

pub(super) fn cli_option(v: &CliOptionWire, interner: &Interner) -> Sexp {
    node(
        "option",
        [
            text(&v.binding),
            encode_symbol(v.binding_symbol, interner),
            cli_type(&v.ty),
            optional_text(&v.short),
            optional_text(&v.long),
            optional_text(&v.description),
            bool_atom(v.global),
            v.default.as_ref().map_or(Sexp::Nil, cli_default),
            bool_atom(v.is_flag),
        ],
    )
}

pub(super) fn read_cli_option(
    v: &Sexp,
    interner: &mut Interner,
) -> Result<CliOptionWire, HirArtifactError> {
    let args = children(v, "option", 9)?;
    Ok(CliOptionWire {
        binding: read_text(&args[0])?,
        binding_symbol: decode_symbol(&args[1], interner)?,
        ty: read_cli_type(&args[2])?,
        short: read_optional_text(&args[3])?,
        long: read_optional_text(&args[4])?,
        description: read_optional_text(&args[5])?,
        global: read_bool(&args[6])?,
        default: if matches!(&args[7], Sexp::Nil) {
            None
        } else {
            Some(read_cli_default(&args[7])?)
        },
        is_flag: read_bool(&args[8])?,
    })
}

pub(super) fn cli_operand(v: &CliOperandWire, interner: &Interner) -> Sexp {
    node(
        "operand",
        [
            text(&v.binding),
            encode_symbol(v.binding_symbol, interner),
            cli_type(&v.ty),
            bool_atom(v.is_rest),
            optional_text(&v.description),
            bool_atom(v.global),
            v.default.as_ref().map_or(Sexp::Nil, cli_default),
        ],
    )
}

pub(super) fn read_cli_operand(
    v: &Sexp,
    interner: &mut Interner,
) -> Result<CliOperandWire, HirArtifactError> {
    let args = children(v, "operand", 7)?;
    Ok(CliOperandWire {
        binding: read_text(&args[0])?,
        binding_symbol: decode_symbol(&args[1], interner)?,
        ty: read_cli_type(&args[2])?,
        is_rest: read_bool(&args[3])?,
        description: read_optional_text(&args[4])?,
        global: read_bool(&args[5])?,
        default: if matches!(&args[6], Sexp::Nil) {
            None
        } else {
            Some(read_cli_default(&args[6])?)
        },
    })
}

pub(super) fn cli_command(v: &CliCommandWire, interner: &Interner) -> Sexp {
    node(
        "command",
        [
            node("path", v.path.iter().map(|s| text(s))),
            v.module_path.as_ref().map_or(Sexp::Nil, |path| {
                node("module-path", path.iter().map(|s| text(s)))
            }),
            text(&v.function),
            encode_symbol(v.function_symbol, interner),
            optional_text(&v.args_binding),
            node("aliases", v.aliases.iter().map(|s| text(s))),
            optional_text(&v.description),
            node(
                "options",
                v.options.iter().map(|option| cli_option(option, interner)),
            ),
            node(
                "operands",
                v.operands
                    .iter()
                    .map(|operand| cli_operand(operand, interner)),
            ),
        ],
    )
}

pub(super) fn read_cli_command(
    v: &Sexp,
    interner: &mut Interner,
) -> Result<CliCommandWire, HirArtifactError> {
    let args = children(v, "command", 9)?;
    let (path_tag, segments) = index_tag(&args[0])?;
    if path_tag != "path" {
        return Err(invalid("expected path node"));
    }
    let path = segments.iter().map(read_text).collect::<Result<_, _>>()?;
    let module_path = if matches!(&args[1], Sexp::Nil) {
        None
    } else {
        let (tag, segments) = index_tag(&args[1])?;
        if tag != "module-path" {
            return Err(invalid("expected module-path node"));
        }
        Some(segments.iter().map(read_text).collect::<Result<_, _>>()?)
    };
    let (aliases_tag, aliases) = index_tag(&args[5])?;
    if aliases_tag != "aliases" {
        return Err(invalid("expected aliases node"));
    }
    let aliases = aliases.iter().map(read_text).collect::<Result<_, _>>()?;
    let (options_tag, options) = index_tag(&args[7])?;
    if options_tag != "options" {
        return Err(invalid("expected options node"));
    }
    let options = options
        .iter()
        .map(|option| read_cli_option(option, interner))
        .collect::<Result<_, _>>()?;
    let (operands_tag, operands) = index_tag(&args[8])?;
    if operands_tag != "operands" {
        return Err(invalid("expected operands node"));
    }
    let operands = operands
        .iter()
        .map(|operand| read_cli_operand(operand, interner))
        .collect::<Result<_, _>>()?;
    Ok(CliCommandWire {
        path,
        module_path,
        function: read_text(&args[2])?,
        function_symbol: decode_symbol(&args[3], interner)?,
        args_binding: read_optional_text(&args[4])?,
        aliases,
        description: read_optional_text(&args[6])?,
        options,
        operands,
    })
}

pub(in crate::sexp) fn cli_program(v: &CliProgramWire, interner: &Interner) -> Sexp {
    let mode = match &v.mode {
        CliModeWire::NotCli => Sexp::Symbol("not-cli".into()),
        CliModeWire::SingleCommand => Sexp::Symbol("single-command".into()),
        CliModeWire::Subcommand => Sexp::Symbol("subcommand".into()),
    };
    let exit = v.exit.as_ref().map_or(Sexp::Nil, |exit| match exit {
        CliExitWire::Fixed(n) => node("fixed", [encode_i128(i128::from(*n))]),
        CliExitWire::Binding(name) => node("binding", [text(name)]),
        CliExitWire::Field { object, field } => node("field", [text(object), text(field)]),
        CliExitWire::Unsupported => node("unsupported", []),
    });
    node(
        "cli",
        [
            text(&v.name),
            text(&v.entry_args),
            mode,
            optional_text(&v.version),
            optional_text(&v.description),
            node(
                "options",
                v.global_options
                    .iter()
                    .map(|option| cli_option(option, interner)),
            ),
            node(
                "operands",
                v.global_operands
                    .iter()
                    .map(|operand| cli_operand(operand, interner)),
            ),
            node(
                "options",
                v.options.iter().map(|option| cli_option(option, interner)),
            ),
            node(
                "operands",
                v.operands
                    .iter()
                    .map(|operand| cli_operand(operand, interner)),
            ),
            node(
                "commands",
                v.commands
                    .iter()
                    .map(|command| cli_command(command, interner)),
            ),
            exit,
        ],
    )
}

/// Read one `(options ...)` section of the CLI surface.
pub(super) fn read_cli_options(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<Vec<CliOptionWire>, HirArtifactError> {
    let (tag, rest) = index_tag(value)?;
    if tag != "options" {
        return Err(invalid("expected options node"));
    }
    rest.iter()
        .map(|option| read_cli_option(option, interner))
        .collect()
}

/// Read one `(operands ...)` section of the CLI surface.
pub(super) fn read_cli_operands(
    value: &Sexp,
    interner: &mut Interner,
) -> Result<Vec<CliOperandWire>, HirArtifactError> {
    let (tag, rest) = index_tag(value)?;
    if tag != "operands" {
        return Err(invalid("expected operands node"));
    }
    rest.iter()
        .map(|operand| read_cli_operand(operand, interner))
        .collect()
}

pub(in crate::sexp) fn read_cli_program(
    v: &Sexp,
    interner: &mut Interner,
) -> Result<CliProgramWire, HirArtifactError> {
    let args = children(v, "cli", 11)?;
    let mode = if matches!(args[2], Sexp::Symbol(_)) {
        let Sexp::Symbol(tag) = &args[2] else {
            return Err(invalid("expected CLI mode"));
        };
        match tag.as_str() {
            "not-cli" => CliModeWire::NotCli,
            "single-command" => CliModeWire::SingleCommand,
            "subcommand" => CliModeWire::Subcommand,
            _ => return Err(invalid("unknown CLI mode")),
        }
    } else {
        return Err(invalid("expected CLI mode"));
    };
    let (commands_tag, commands) = index_tag(&args[9])?;
    if commands_tag != "commands" {
        return Err(invalid("expected commands node"));
    }
    let commands = commands
        .iter()
        .map(|command| read_cli_command(command, interner))
        .collect::<Result<_, _>>()?;
    let exit = if matches!(&args[10], Sexp::Nil) {
        None
    } else {
        let (tag, rest) = index_tag(&args[10])?;
        let expected = match tag {
            "fixed" | "binding" => 1,
            "field" => 2,
            "unsupported" => 0,
            _ => return Err(invalid("unknown node variant")),
        };
        if rest.len() != expected {
            return Err(invalid("node arity mismatch"));
        }
        Some(match tag {
            "fixed" => CliExitWire::Fixed(read_i64(&rest[0])?),
            "binding" => CliExitWire::Binding(read_text(&rest[0])?),
            "field" => CliExitWire::Field {
                object: read_text(&rest[0])?,
                field: read_text(&rest[1])?,
            },
            "unsupported" => CliExitWire::Unsupported,
            _ => return Err(invalid("unknown CLI exit")),
        })
    };
    Ok(CliProgramWire {
        name: read_text(&args[0])?,
        entry_args: read_text(&args[1])?,
        mode,
        version: read_optional_text(&args[3])?,
        description: read_optional_text(&args[4])?,
        global_options: read_cli_options(&args[5], interner)?,
        global_operands: read_cli_operands(&args[6], interner)?,
        options: read_cli_options(&args[7], interner)?,
        operands: read_cli_operands(&args[8], interner)?,
        commands,
        exit,
    })
}

// ---------------------------------------------------------------------------
// Kernel requirements and eligibility
// ---------------------------------------------------------------------------
