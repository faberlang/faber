//! C-owned CLI support emission.
//!
//! Emits a hand-written argv parser, help text, and process exit for the
//! `@ cli` surface selected by [`generate_cli_support`]: the single-command
//! slice plus the static half of subcommand mode (per-command parsers, root
//! plus per-command help, and the dispatcher). The observable contract mirrors
//! the Rust backend (`crates/radix-hir-rust/src/cli.rs`): parse errors print
//! `error: <message>` to stderr and exit 2, `--help`/`-h` print help to stdout
//! and exit 0, `--version` prints the declared version and exits 0, and `--`
//! ends option parsing.
//!
//! The argument records are the emitter's own C structs (`faber_cli_args*`),
//! not the analyzed records the C subset refuses: field classes come from the
//! CLI value vocabulary mapped onto classified C storage, and the seeded entry
//! binding reads the parser's struct. Beyond the slice the builder fails
//! closed with a stable `issue` slug.

use radix_codegen_shared::cli_ir::{
    CliCommand, CliDefault, CliExit, CliMode, CliOption, CliProgram, CliType,
};
use radix_diagnostics::DiagnosticArg;
use radix_hir::DefId;

use crate::ty::{Elem, Ty};

const ISSUE_OPERAND_TYPE: &str = "c_cli_operand_type_unsupported";
const ISSUE_OPERAND_DEFAULT: &str = "c_cli_operand_default_unsupported";
const ISSUE_EXIT: &str = "c_cli_exit_unsupported";
const ISSUE_MOUNTED: &str = "c_cli_mounted_command_unsupported";

/// A valid CLI surface this emitter has not implemented yet.
fn not_yet(issue: &'static str) -> crate::CodegenError {
    crate::CodegenError::not_yet(
        format!("C CLI surface is not supported yet: {issue}"),
        vec![DiagnosticArg::new("issue", issue)],
    )
}

/// One record field: its parsed surface facts and its classified C storage.
#[derive(Debug, Clone)]
pub(crate) struct CliField {
    /// Field identifier in the generated struct: the sanitized source spelling.
    pub c_name: String,
    pub class: Ty,
    /// The source binding spelling, for parser matching and help wording.
    pub binding: String,
    pub ty: CliType,
    pub flag: bool,
    pub default: Option<CliDefault>,
    pub short: Option<String>,
    pub long: Option<String>,
    pub operand: bool,
    pub rest: bool,
}

/// Whether `default` is an expression-valued default (beyond the slice).
fn is_expr_default(default: Option<&CliDefault>) -> bool {
    matches!(default, Some(CliDefault::Expr(_)))
}

impl CliField {
    /// The struct fields sort by this key, so the declaration and the
    /// compound-literal construction agree on order.
    fn sort_key(&self) -> String {
        self.c_name.clone()
    }

    fn help_label(&self) -> String {
        if self.operand {
            return self.binding.clone();
        }
        let mut names: Vec<String> = Vec::new();
        if let Some(short) = &self.short {
            names.push(format!("-{short}"));
        }
        if let Some(long) = &self.long {
            names.push(format!("--{long}"));
        }
        let mut label = names.join(", ");
        if !self.flag {
            label.push(' ');
            label.push_str(cli_value_name(&self.ty));
        }
        label
    }

    /// The classified C storage one CLI value lands in.
    fn class(self_ty: &CliType) -> Result<Ty, crate::CodegenError> {
        Ok(match self_ty {
            CliType::Text => Ty::Text,
            CliType::Int => Ty::Int,
            CliType::Float => Ty::Float,
            CliType::Bool => Ty::Bool,
            CliType::TextList => Ty::List(Elem::Text),
            CliType::IntList => Ty::List(Elem::Int),
            CliType::Bytes | CliType::Unknown => {
                return Err(not_yet(ISSUE_OPERAND_TYPE));
            }
        })
    }

    /// The C storage spelling of the field's carrier in generated text.
    fn storage_type(&self) -> String {
        match self.class {
            Ty::Text => "faber_text".to_owned(),
            Ty::Int => "int64_t".to_owned(),
            Ty::Float => "double".to_owned(),
            Ty::Bool => "bool".to_owned(),
            Ty::List(elem) => format!("faber_list_{} *", elem_suffix(elem)),
            _ => "void *".to_owned(),
        }
    }

    /// The C literal a field's storage initializes or defaults to.
    fn initial_value(&self) -> String {
        if let Some(default) = &self.default {
            return default_text(default, self.class);
        }
        if self.flag {
            return "false".to_owned();
        }
        match self.class {
            Ty::Text => "faber_text_make(faber_a, \"\", 0, 0)".to_owned(),
            Ty::Int => "0".to_owned(),
            Ty::Float => "0.0".to_owned(),
            Ty::Bool => "false".to_owned(),
            Ty::List(elem) => format!("faber_list_{}_new(faber_a, 4)", elem_suffix(elem)),
            _ => "0".to_owned(),
        }
    }

    fn error_suffix(&self) -> String {
        format!(
            "' for {} '{}'",
            if self.operand { "operand" } else { "option" },
            self.binding
        )
    }

    /// The parse expression turning one raw C string into the field's value.
    fn parse_expression(&self, raw: &str) -> String {
        match self.ty {
            CliType::Int | CliType::IntList => {
                format!("faber_cli_integer({raw}, \"{}\")", self.error_suffix())
            }
            CliType::Float => format!("faber_cli_float({raw}, \"{}\")", self.error_suffix()),
            CliType::Bool => format!("faber_cli_boolean({raw})"),
            _ => format!("faber_cli_text(faber_a, {raw})"),
        }
    }
}

/// The `<…>` value name help prints for a value-taking option.
fn cli_value_name(ty: &CliType) -> &'static str {
    match ty {
        CliType::Int | CliType::IntList => "<NUMERUS>",
        CliType::Float => "<FRACTUS>",
        CliType::Bool => "<BIVALENS>",
        CliType::Text | CliType::TextList => "<TEXTUS>",
        CliType::Bytes | CliType::Unknown => "<OCTETI>",
    }
}

/// One record surface: the entry (index 0) or a command's argument record.
#[derive(Debug, Clone)]
pub(crate) struct CliSurfacePlan {
    pub index: usize,
    /// The generated C struct tag.
    pub record: String,
    /// Global-then-local options followed by global-then-local operands, in
    /// record order; the struct itself declares fields sorted by name.
    pub fields: Vec<CliField>,
}

impl CliSurfacePlan {
    /// The struct declaration for this surface's fields, sorted by name. An
    /// empty record keeps one placeholder byte: an empty struct is a GNU
    /// extension the build refuses.
    fn struct_text(&self) -> String {
        let mut sorted = self.fields.clone();
        sorted.sort_by_key(CliField::sort_key);
        let mut out = String::from("typedef struct {\n");
        if sorted.is_empty() {
            out.push_str("    char faber_record_empty;\n");
        }
        for field in &sorted {
            let spelling = field.storage_type();
            let space = if spelling.ends_with('*') { "" } else { " " };
            out.push_str(&format!("    {spelling}{space}{};\n", field.c_name));
        }
        out.push_str(&format!("}} {};\n\n", self.record));
        out
    }
}

/// A subcommand: its argv words, aliases, the implementing definition, and its
/// record surface when the command binds arguments.
#[derive(Debug, Clone)]
pub(crate) struct CliCommandPlan {
    pub def_id: DefId,
    pub path: Vec<String>,
    pub aliases: Vec<String>,
    pub index: usize,
    /// The command's record surface when the command binds arguments.
    pub surface: Option<CliSurfacePlan>,
}

/// The analyzed CLI program reduced to what the C emitter generates from.
#[derive(Debug, Clone)]
pub struct CliPlan {
    pub(crate) name: String,
    pub(crate) version: Option<String>,
    pub(crate) description: Option<String>,
    pub(crate) subcommand: bool,
    pub(crate) entry: CliSurfacePlan,
    pub(crate) commands: Vec<CliCommandPlan>,
}

impl CliPlan {
    /// The `@ cli`-declared global options: the dispatcher scans them and
    /// every command parser accepts them.
    fn global_options(&self) -> Vec<&CliField> {
        self.entry
            .fields
            .iter()
            .filter(|field| !field.operand && self.is_global(field))
            .collect()
    }

    /// Whether `field` is a global option: declared at the root and carried by
    /// some command surface (the descriptor's `ubique` posture).
    fn is_global(&self, field: &CliField) -> bool {
        self.commands.iter().any(|command| {
            command.surface.as_ref().is_some_and(|surface| {
                surface
                    .fields
                    .iter()
                    .any(|other| other.binding == field.binding && !other.operand)
            })
        })
    }

    /// Whether any surface parses a value of `wanted`.
    fn any_value_field_of(&self, wanted: impl Fn(CliType) -> bool) -> bool {
        let mut surfaces = vec![&self.entry];
        for command in &self.commands {
            if let Some(surface) = &command.surface {
                surfaces.push(surface);
            }
        }
        surfaces.iter().any(|surface| {
            surface
                .fields
                .iter()
                .any(|field| !field.flag && wanted(field.ty.clone()))
        })
    }
}

/// Fold one analyzed field set into plan fields, rejecting surfaces beyond the
/// slice before any text is generated.
fn plan_field(
    binding: &str,
    ty: CliType,
    flag: bool,
    default: Option<&CliDefault>,
    (short, long): (Option<&String>, Option<&String>),
    operand: bool,
    rest: bool,
) -> Result<CliField, crate::CodegenError> {
    if is_expr_default(default) {
        return Err(not_yet(ISSUE_OPERAND_DEFAULT));
    }
    // A rest operand captures a list whatever its element tag spells; a
    // `lista` tag is already a list (the MIR lowering's rule).
    let class = match (&ty, rest) {
        (CliType::Text, true) => Ty::List(Elem::Text),
        (CliType::Int, true) => Ty::List(Elem::Int),
        (CliType::Bool, true) => Ty::List(Elem::Bool),
        (CliType::Float, true) => Ty::List(Elem::Float),
        (ty, _) => CliField::class(ty)?,
    };
    Ok(CliField {
        c_name: sanitize_field_name(binding),
        class,
        binding: binding.to_owned(),
        ty,
        flag,
        default: default.cloned(),
        short: short.cloned(),
        long: long.cloned(),
        operand,
        rest,
    })
}

/// Build the C plan from the neutral CLI IR. `command_def` resolves a
/// command's implementing definition, or `None` when the module lacks it (the
/// emitter then fails loudly rather than emitting a dangling call).
pub fn build_cli_plan(
    program: &CliProgram,
    command_def: &dyn Fn(&CliCommand) -> Option<DefId>,
) -> Result<CliPlan, crate::CodegenError> {
    let surface_fields = |options: &[&CliOption],
                          operands: &[&radix_codegen_shared::cli_ir::CliOperand]|
     -> Result<Vec<CliField>, crate::CodegenError> {
        let mut fields = Vec::new();
        for option in options {
            fields.push(plan_field(
                &option.binding,
                option.ty.clone(),
                option.flag,
                option.default.as_ref(),
                (option.short.as_ref(), option.long.as_ref()),
                false,
                false,
            )?);
        }
        for operand in operands {
            fields.push(plan_field(
                &operand.binding,
                operand.ty.clone(),
                false,
                operand.default.as_ref(),
                (None, None),
                true,
                operand.rest,
            )?);
        }
        Ok(fields)
    };
    let mut options: Vec<&CliOption> = program.global_options.iter().collect();
    options.extend(program.options.iter());
    let mut operands: Vec<&radix_codegen_shared::cli_ir::CliOperand> =
        program.global_operands.iter().collect();
    operands.extend(program.operands.iter());
    let entry_fields = surface_fields(&options, &operands)?;
    let mut commands = Vec::with_capacity(program.commands.len());
    for (index, command) in program.commands.iter().enumerate() {
        if command.module_path.is_some() {
            return Err(not_yet(ISSUE_MOUNTED));
        }
        let mut command_options: Vec<&CliOption> = program.global_options.iter().collect();
        command_options.extend(command.options.iter());
        let mut command_operands: Vec<&radix_codegen_shared::cli_ir::CliOperand> =
            program.global_operands.iter().collect();
        command_operands.extend(command.operands.iter());
        // Only a command with an `argumenta` binding carries a record surface;
        // dispatch-only commands are called bare.
        let fields = surface_fields(&command_options, &command_operands)?;
        let surface = command.args_binding.is_some().then_some(CliSurfacePlan {
            index: index + 1,
            record: format!("faber_cli_args_{}", index + 1),
            fields,
        });
        commands.push(CliCommandPlan {
            def_id: command_def(command).ok_or_else(|| not_yet(ISSUE_MOUNTED))?,
            path: command.path.clone(),
            aliases: command.aliases.clone(),
            index: index + 1,
            surface,
        });
    }
    match program.exit {
        None | Some(CliExit::Fixed(_) | CliExit::Binding(_) | CliExit::Field { .. }) => {}
        Some(CliExit::Unsupported) => return Err(not_yet(ISSUE_EXIT)),
    }
    Ok(CliPlan {
        name: program.name.clone(),
        version: program.version.clone(),
        description: program.description.clone(),
        subcommand: program.mode == CliMode::Subcommand,
        entry: CliSurfacePlan {
            index: 0,
            record: "faber_cli_args".to_owned(),
            fields: entry_fields,
        },
        commands,
    })
}

/// Fold a source binding spelling to a C identifier: characters outside
/// `[A-Za-z0-9_]` become `_`, and a leading digit gains a letter prefix.
fn sanitize_field_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out
        .chars()
        .next()
        .is_some_and(|first| first.is_ascii_digit())
    {
        out.insert(0, 'f');
    }
    out
}

/// The list-family suffix of a CLI element carrier, matching the runtime's
/// `faber_list_<suffix>_*` spellings.
fn elem_suffix(elem: Elem) -> &'static str {
    match elem {
        Elem::Int => "i64",
        Elem::Text => "text",
        Elem::Bool => "bool",
        Elem::Float => "f64",
        Elem::Float32 => "f32",
        Elem::Decimal => "d64",
        _ => "i64",
    }
}

/// C string literal quoting for decoded source text.
fn c_string(text: &str) -> String {
    let mut out = String::with_capacity(text.len() + 2);
    out.push('"');
    for ch in text.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out.push('"');
    out
}

/// Rust-side `{:<24}` label padding so help wording matches the Rust backend.
fn padded_label(label: &str, description: Option<&str>) -> String {
    let width = label.chars().count();
    let padding = if width < 24 { 24 - width } else { 1 };
    format!(
        "  {label}{}{}",
        " ".repeat(padding),
        description.unwrap_or_default()
    )
}

/// The struct typedefs for every record surface, in surface order.
pub(crate) fn cli_structs(plan: &CliPlan) -> String {
    let mut out = plan.entry.struct_text();
    for command in &plan.commands {
        if let Some(surface) = &command.surface {
            out.push_str(&surface.struct_text());
        }
    }
    out
}

/// The shared helpers: the three-part error printer and the parse helpers the
/// program reaches.
fn cli_helpers(plan: &CliPlan) -> String {
    let mut out = String::new();
    out.push_str(
        "__attribute__((noreturn)) static void faber_cli_error(const char *first, const char *second, const char *third) {\n    \
         fprintf(stderr, \"error: %s%s%s\\n\", first, second, third);\n    exit(2);\n}\n\n",
    );
    if plan.any_value_field_of(|ty| matches!(ty, CliType::Int | CliType::IntList)) {
        out.push_str(
            "__attribute__((unused)) static int64_t faber_cli_integer(const char *raw, const char *suffix) {\n    \
             const char *at = raw;\n    \
             if (*at == '+' || *at == '-') at++;\n    \
             if (*at == '\\0') faber_cli_error(\"invalid signatus value '\", raw, suffix);\n    \
             for (; *at; at++) {\n        \
             if (*at < '0' || *at > '9') faber_cli_error(\"invalid signatus value '\", raw, suffix);\n    \
             }\n    \
             return (int64_t)(strtoll(raw, NULL, 10));\n}\n\n",
        );
    }
    if plan.any_value_field_of(|ty| ty == CliType::Float) {
        out.push_str(
            "__attribute__((unused)) static double faber_cli_float(const char *raw, const char *suffix) {\n    \
             const char *at = raw;\n    \
             if (*at == '+' || *at == '-') at++;\n    \
             if (*at == '\\0') faber_cli_error(\"invalid fractus value '\", raw, suffix);\n    \
             for (; *at; at++) {\n        \
             if ((*at < '0' || *at > '9') && *at != '.' && *at != 'e' && *at != 'E' && *at != '+' && *at != '-') {\n            \
             faber_cli_error(\"invalid fractus value '\", raw, suffix);\n        \
             }\n    \
             }\n    \
             return strtod(raw, NULL);\n}\n\n",
        );
    }
    if plan.any_value_field_of(|ty| ty == CliType::Bool) {
        out.push_str(
            "__attribute__((unused)) static bool faber_cli_boolean(const char *raw) {\n    \
             if (strcmp(raw, \"true\") == 0) return true;\n    \
             if (strcmp(raw, \"false\") == 0) return false;\n    \
             faber_cli_error(\"invalid boolean value '\", raw, \"'\");\n    \
             return false;\n}\n\n",
        );
    }
    if plan.version.is_some() {
        out.push_str(&format!(
            "__attribute__((unused)) static void faber_cli_version(void) {{\n    printf(\"%s\\n\", {});\n}}\n\n",
            c_string(plan.version.as_deref().unwrap_or_default())
        ));
    }
    out
}

/// One help function (`faber_cli_help`, or `faber_cli_help_<n>` for a command).
/// Mirrors the Rust backend's wording: usage, description, options, operands,
/// and the builtin footer, with `--version` only at the root.
fn emit_help(
    plan: &CliPlan,
    name: &str,
    usage: &str,
    fields: &[CliField],
    root: bool,
    out: &mut String,
) {
    let options: Vec<&CliField> = fields.iter().filter(|field| !field.operand).collect();
    let operands: Vec<&CliField> = fields.iter().filter(|field| field.operand).collect();
    let mut suffix = String::new();
    if !options.is_empty() {
        suffix.push_str(" [OPTIONS]");
    }
    for operand in &operands {
        if operand.rest {
            suffix.push_str(&format!(" [{}...]", operand.binding));
        } else if operand.default.is_some() {
            suffix.push_str(&format!(" [{}]", operand.binding));
        } else {
            suffix.push_str(&format!(" <{}>", operand.binding));
        }
    }
    out.push_str(&format!(
        "__attribute__((unused)) static void {name}(void) {{\n"
    ));
    out.push_str(&format!(
        "    printf(\"%s\\n\", {});\n",
        c_string(&format!("Usage: {usage}{suffix}"))
    ));
    if root && let Some(description) = &plan.description {
        out.push_str("    printf(\"%s\\n\", \"\");\n");
        out.push_str(&format!(
            "    printf(\"%s\\n\", {});\n",
            c_string(description)
        ));
    }
    if !options.is_empty() {
        out.push_str("    printf(\"%s\\n\", \"\");\n");
        out.push_str("    printf(\"%s\\n\", \"Options:\");\n");
        for option in &options {
            out.push_str(&format!(
                "    printf(\"%s\\n\", {});\n",
                c_string(&padded_label(&option.help_label(), None))
            ));
        }
    }
    if !operands.is_empty() {
        out.push_str("    printf(\"%s\\n\", \"\");\n");
        out.push_str("    printf(\"%s\\n\", \"Operands:\");\n");
        for operand in &operands {
            let mut label = operand.binding.clone();
            if operand.rest {
                label.push_str("...");
            }
            out.push_str(&format!(
                "    printf(\"%s\\n\", {});\n",
                c_string(&padded_label(&label, None))
            ));
        }
    }
    out.push_str("    printf(\"%s\\n\", \"\");\n");
    out.push_str("    printf(\"%s\\n\", \"  -h, --help              Print help\");\n");
    if root && plan.version.is_some() {
        out.push_str("    printf(\"%s\\n\", \"      --version           Print version\");\n");
    }
    out.push_str("}\n\n");
}

/// The record constructor initializer list: field storages in the struct's
/// declaration (sorted) order.
fn record_initializer(surface: &CliSurfacePlan) -> String {
    let mut sorted = surface.fields.clone();
    sorted.sort_by_key(CliField::sort_key);
    if sorted.is_empty() {
        // The placeholder byte the empty record declares.
        return "0".to_owned();
    }
    sorted
        .iter()
        .map(|field| format!("__cli_{}", field.c_name))
        .collect::<Vec<_>>()
        .join(", ")
}

/// One surface's argv parser: an option scan over the words, then operand
/// assignment, then the record. A command parser reads the words after the
/// command route, with the `@ cli` global options seeded as parameters.
fn emit_parser(plan: &CliPlan, surface: &CliSurfacePlan, command: bool, out: &mut String) {
    let index = surface.index;
    let options: Vec<&CliField> = surface
        .fields
        .iter()
        .filter(|field| !field.operand)
        .collect();
    let operands: Vec<&CliField> = surface
        .fields
        .iter()
        .filter(|field| field.operand)
        .collect();
    let mut signature = format!(
        "__attribute__((unused)) static {} faber_cli_parse_{index}(faber_arena *faber_a",
        surface.record
    );
    if command {
        signature.push_str(", const char **input, int64_t input_len");
    } else {
        signature.push_str(", int argc, char **argv");
    }
    for option in &options {
        if command && plan.is_global(option) {
            signature.push_str(&format!(
                ", {} __cli_{}_in",
                option.storage_type(),
                option.c_name
            ));
        }
    }
    signature.push(')');
    out.push_str(&signature);
    out.push_str(" {\n");
    // Option storage: globals arrive as parameters (declared on `@ cli`,
    // seeded by the dispatcher); command-local options start at their default.
    for option in &options {
        if command && plan.is_global(option) {
            out.push_str(&format!(
                "    {} __cli_{} = __cli_{}_in;\n",
                option.storage_type(),
                option.c_name,
                option.c_name
            ));
        } else {
            out.push_str(&format!(
                "    {} __cli_{} = {};\n",
                option.storage_type(),
                option.c_name,
                option.initial_value()
            ));
        }
    }
    // Operand storage.
    for operand in &operands {
        out.push_str(&format!(
            "    {} __cli_{} = {};\n",
            operand.storage_type(),
            operand.c_name,
            operand.initial_value()
        ));
    }
    if command {
        out.push_str(
            "    const char **faber_rest = input;\n    int64_t faber_rest_len = input_len;\n",
        );
    } else {
        out.push_str(
            "    char **faber_rest = argv + 1;\n    int64_t faber_rest_len = (int64_t)argc - 1;\n",
        );
    }
    out.push_str(
        "    const char **faber_pos = (const char **)faber_alloc(faber_a, sizeof(char *) * (size_t)(faber_rest_len > 0 ? faber_rest_len : 1));\n    \
         int64_t faber_pos_len = 0;\n",
    );
    // The scan loop.
    out.push_str("    for (int64_t faber_i = 0; faber_i < faber_rest_len; faber_i++) {\n");
    out.push_str("        const char *arg = faber_rest[faber_i];\n");
    out.push_str(
        "        if (strcmp(arg, \"--\") == 0) {\n            \
         for (int64_t faber_r = faber_i + 1; faber_r < faber_rest_len; faber_r++) faber_pos[faber_pos_len++] = faber_rest[faber_r];\n            \
         faber_i = faber_rest_len;\n            \
         break;\n        }\n",
    );
    let help_name = if command {
        format!("faber_cli_help_{index}")
    } else {
        "faber_cli_help".to_owned()
    };
    out.push_str(&format!(
        "        if (strcmp(arg, \"--help\") == 0 || strcmp(arg, \"-h\") == 0) {{ {help_name}(); exit(0); }}\n"
    ));
    if !command && plan.version.is_some() {
        out.push_str(
            "        if (strcmp(arg, \"--version\") == 0) { faber_cli_version(); exit(0); }\n",
        );
    }
    if !options.is_empty() {
        emit_option_scan("--", &options, out);
        emit_option_scan("-", &options, out);
    }
    out.push_str("        faber_pos[faber_pos_len++] = arg;\n");
    out.push_str("    }\n");
    // Operand assignment: required operands refuse a missing word; a defaulted
    // operand keeps its default; a rest operand swallows the remainder.
    out.push_str("    int64_t faber_at = 0;\n");
    for operand in &operands {
        let name = &operand.c_name;
        if operand.rest {
            // A rest capture walks the remainder into its list carrier; a
            // text list copies words as text, every other element parses.
            match operand.class {
                Ty::List(Elem::Text) => {
                    out.push_str(&format!(
                        "    for (; faber_at < faber_pos_len; faber_at++) faber_list_text_push(faber_a, __cli_{name}, faber_cli_text(faber_a, faber_pos[faber_at]));\n"
                    ));
                }
                Ty::List(elem) => {
                    let suffix = elem_suffix(elem);
                    out.push_str(&format!(
                        "    for (; faber_at < faber_pos_len; faber_at++) faber_list_{suffix}_push(faber_a, __cli_{name}, faber_cli_integer(faber_pos[faber_at], \"{}\"));\n",
                        operand.error_suffix()
                    ));
                }
                _ => {}
            }
            continue;
        }
        out.push_str(&format!(
            "    if (faber_at < faber_pos_len) {{ __cli_{name} = {}; }} else ",
            operand.parse_expression("faber_pos[faber_at++]")
        ));
        if let Some(default) = &operand.default {
            out.push_str(&format!(
                "{{ __cli_{name} = {}; }}\n",
                default_text(default, operand.class)
            ));
        } else {
            out.push_str(&format!(
                "{{ faber_cli_error(\"missing operand '\", \"{}\", \"'\"); }}\n",
                operand.binding
            ));
        }
    }
    if !operands.last().is_some_and(|operand| operand.rest) {
        out.push_str(
            "    if (faber_at < faber_pos_len) faber_cli_error(\"unexpected operand '\", faber_pos[faber_at], \"'\");\n",
        );
    }
    out.push_str(&format!(
        "    return ({record}){{{init}}};\n}}\n\n",
        record = surface.record,
        init = record_initializer(surface)
    ));
}

/// The C literal of a default value; the carrier matches the field's class.
fn default_text(default: &CliDefault, class: Ty) -> String {
    match default {
        CliDefault::Text(value) => format!("faber_cli_text(faber_a, {})", c_string(value)),
        CliDefault::Integer(value) => format!("INT64_C({value})"),
        CliDefault::Float(value) => format!("{value}"),
        CliDefault::Bool(value) => {
            if *value {
                "true".to_owned()
            } else {
                "false".to_owned()
            }
        }
        CliDefault::Nil | CliDefault::Expr(_) => match class {
            Ty::Text => "faber_text_make(faber_a, \"\", 0, 0)".to_owned(),
            Ty::List(elem) => format!("faber_list_{}_new(faber_a, 0)", elem_suffix(elem)),
            Ty::Bool => "false".to_owned(),
            Ty::Float => "0.0".to_owned(),
            _ => "0".to_owned(),
        },
    }
}

/// One option-matching branch (`--` long or `-` short) of the scan: split an
/// inline `=value`, match the fields with a matching option word, parse, and
/// store. An unmatched word refuses as an unknown option.
fn emit_option_scan(prefix: &str, options: &[&CliField], out: &mut String) {
    let prefix_test = if prefix == "--" {
        "strncmp(arg, \"--\", 2) == 0"
    } else {
        "(arg[0] == '-' && arg[1] != '\\0' && strncmp(arg, \"--\", 2) != 0)"
    };
    out.push_str(&format!("        if ({prefix_test}) {{\n"));
    out.push_str("            const char *faber_eq = strchr(arg, '=');\n");
    out.push_str(
        "            size_t faber_name_len = faber_eq ? (size_t)(faber_eq - arg) : strlen(arg);\n",
    );
    for option in options {
        // The `--` branch matches long spellings; the `-` branch matches
        // short ones, so an option carrying both never matches itself twice.
        let expected = if prefix == "--" {
            option.long.as_deref()
        } else {
            option.short.as_deref()
        };
        let Some(expected) = expected else {
            continue;
        };
        let word = format!("{prefix}{expected}");
        if option.flag {
            out.push_str(&format!(
                "            if (faber_name_len == {} && strncmp(arg, {}, {}) == 0) {{\n                \
                 __cli_{} = true;\n                \
                 continue;\n            }}\n",
                word.len(),
                c_string(&word),
                word.len(),
                option.c_name
            ));
            continue;
        }
        out.push_str(&format!(
            "            if (faber_name_len == {} && strncmp(arg, {}, {}) == 0) {{\n                \
             const char *faber_raw;\n                \
             if (faber_eq) {{ faber_raw = faber_eq + 1; }}\n                \
             else if (faber_i + 1 < faber_rest_len) {{ faber_raw = faber_rest[++faber_i]; }}\n                \
             else {{ faber_cli_error(\"missing value for \", arg, \"\"); }}\n                \
             __cli_{} = {};\n                \
             continue;\n            }}\n",
            word.len(),
            c_string(&word),
            word.len(),
            option.c_name,
            option.parse_expression("faber_raw"),
        ));
    }
    out.push_str("            faber_cli_error(\"unknown option '\", arg, \"'\");\n        }\n");
}

/// The whole C CLI support: helpers, help functions, per-surface parsers, and
/// the subcommand dispatcher when one applies. Definitions only — the caller
/// places prototypes beside them. `command_symbol` renders a command
/// definition's claimed C symbol and whether its direct target expects
/// `faber_arena *faber_a`.
pub(crate) fn generate_cli_support(
    plan: &CliPlan,
    command_symbol: &dyn Fn(DefId) -> Option<(String, bool)>,
) -> Result<String, crate::CodegenError> {
    let mut out = String::new();
    // The text constructor every parser shares.
    out.push_str(
        "__attribute__((unused)) static faber_text faber_cli_text(faber_arena *faber_a, const char *raw) {\n    \
         return faber_text_copy(faber_a, raw, strlen(raw));\n}\n\n",
    );
    out.push_str(&cli_helpers(plan));
    emit_help(
        plan,
        "faber_cli_help",
        &plan.name,
        &plan.entry.fields,
        true,
        &mut out,
    );
    emit_parser(plan, &plan.entry, false, &mut out);
    for command in &plan.commands {
        let usage = format!("{} {}", plan.name, command.path.join(" "));
        let fields = command
            .surface
            .as_ref()
            .map(|surface| surface.fields.as_slice())
            .unwrap_or(&[]);
        emit_help(
            plan,
            &format!("faber_cli_help_{}", command.index),
            &usage,
            fields,
            false,
            &mut out,
        );
        if let Some(surface) = &command.surface {
            emit_parser(plan, surface, true, &mut out);
        }
    }
    if plan.subcommand {
        out.push_str(&emit_dispatcher(plan, command_symbol)?);
    }
    Ok(out)
}

/// The prototypes of every generated CLI function, in definition order.
pub(crate) fn cli_prototypes(plan: &CliPlan) -> String {
    let mut out = String::new();
    out.push_str("__attribute__((unused)) static faber_text faber_cli_text(faber_arena *faber_a, const char *raw);\n");
    out.push_str(
        "__attribute__((noreturn)) static void faber_cli_error(const char *first, const char *second, const char *third);\n",
    );
    if plan.any_value_field_of(|ty| matches!(ty, CliType::Int | CliType::IntList)) {
        out.push_str(
            "__attribute__((unused)) static int64_t faber_cli_integer(const char *raw, const char *suffix);\n",
        );
    }
    if plan.any_value_field_of(|ty| ty == CliType::Float) {
        out.push_str("__attribute__((unused)) static double faber_cli_float(const char *raw, const char *suffix);\n");
    }
    if plan.any_value_field_of(|ty| ty == CliType::Bool) {
        out.push_str("__attribute__((unused)) static bool faber_cli_boolean(const char *raw);\n");
    }
    if plan.version.is_some() {
        out.push_str("__attribute__((unused)) static void faber_cli_version(void);\n");
    }
    out.push_str("__attribute__((unused)) static void faber_cli_help(void);\n");
    out.push_str(&format!(
        "static {} faber_cli_parse_0(faber_arena *faber_a, int argc, char **argv);\n",
        plan.entry.record
    ));
    for command in &plan.commands {
        out.push_str(&format!(
            "__attribute__((unused)) static void faber_cli_help_{}(void);\n",
            command.index
        ));
        if let Some(surface) = &command.surface {
            let mut signature = format!(
                "__attribute__((unused)) static {} faber_cli_parse_{}(faber_arena *faber_a, const char **input, int64_t input_len",
                surface.record, command.index
            );
            for option in &surface.fields {
                if !option.operand && plan.is_global(option) {
                    signature.push_str(&format!(
                        ", {} __cli_{}_in",
                        option.storage_type(),
                        option.c_name
                    ));
                }
            }
            signature.push_str(");\n");
            out.push_str(&signature);
        }
    }
    if plan.subcommand {
        out.push_str(
            "__attribute__((unused)) static void faber_cli_dispatch(faber_arena *faber_a, int argc, char **argv);\n",
        );
    }
    out
}

/// The subcommand dispatcher: scan global options until the first command
/// word, then route the collected words to the longest matching path or alias,
/// parse that command's arguments, and call it. Ported from the Rust backend's
/// dispatcher: an absent command prints help and exits 2; an unknown command
/// prints `error: unknown command '<first>'` to stderr, then help, then exits
/// 2; a dispatched command ends the process with 0.
fn emit_dispatcher(
    plan: &CliPlan,
    command_symbol: &dyn Fn(DefId) -> Option<(String, bool)>,
) -> Result<String, crate::CodegenError> {
    // Longest paths win so nested commands are tested before their prefixes.
    let mut commands: Vec<&CliCommandPlan> = plan.commands.iter().collect();
    commands.sort_by_key(|command| std::cmp::Reverse(command.path.len()));
    let mut out = String::new();
    out.push_str("__attribute__((unused)) static void faber_cli_dispatch(faber_arena *faber_a, int argc, char **argv) {\n");
    for option in plan.global_options() {
        out.push_str(&format!(
            "    {} __cli_{} = {};\n",
            option.storage_type(),
            option.c_name,
            option.initial_value()
        ));
    }
    out.push_str(
        "    const char **faber_words = (const char **)faber_alloc(faber_a, sizeof(char *) * (size_t)(argc > 0 ? argc : 1));\n    \
         int64_t faber_words_len = 0;\n    \
         for (int faber_i = 1; faber_i < argc; faber_i++) {\n        \
         const char *arg = argv[faber_i];\n        \
         if (strcmp(arg, \"--help\") == 0 || strcmp(arg, \"-h\") == 0) { faber_cli_help(); exit(0); }\n",
    );
    if plan.version.is_some() {
        out.push_str(
            "        if (strcmp(arg, \"--version\") == 0) { faber_cli_version(); exit(0); }\n",
        );
    }
    let globals = plan.global_options();
    if !globals.is_empty() {
        emit_option_scan("--", &globals, &mut out);
        emit_option_scan("-", &globals, &mut out);
    } else {
        out.push_str(
            "        if (strncmp(arg, \"--\", 2) == 0 || (arg[0] == '-' && arg[1] != '\\0')) {\n            \
             faber_cli_error(\"unknown option '\", arg, \"'\");\n        }\n",
        );
    }
    out.push_str(
        "        faber_words[faber_words_len++] = arg;\n        \
         for (int faber_r = faber_i + 1; faber_r < argc; faber_r++) faber_words[faber_words_len++] = argv[faber_r];\n        \
         break;\n    }\n    \
         if (faber_words_len == 0) { faber_cli_help(); exit(2); }\n",
    );
    for command in &commands {
        let (symbol, takes_arena) =
            command_symbol(command.def_id).ok_or_else(|| not_yet(ISSUE_MOUNTED))?;
        let mut paths = vec![command.path.clone()];
        for alias in &command.aliases {
            paths.push(
                alias
                    .split('/')
                    .filter(|part| !part.is_empty())
                    .map(str::to_owned)
                    .collect(),
            );
        }
        for path in paths {
            let tests: Vec<String> = path
                .iter()
                .enumerate()
                .map(|(position, part)| {
                    format!(
                        "faber_words_len > {position} && strcmp(faber_words[{position}], {}) == 0",
                        c_string(part)
                    )
                })
                .collect();
            out.push_str(&format!("    if ({}) {{\n", tests.join(" && ")));
            if let Some(surface) = &command.surface {
                let mut call_arguments = format!(
                    "faber_words + {}, faber_words_len - {}",
                    path.len(),
                    path.len()
                );
                for option in &surface.fields {
                    if !option.operand && plan.is_global(option) {
                        call_arguments.push_str(&format!(", __cli_{}", option.c_name));
                    }
                }
                let call = if takes_arena {
                    format!("{symbol}(faber_a, faber_cli_args);")
                } else {
                    format!("{symbol}(faber_cli_args);")
                };
                out.push_str(&format!(
                    "        {} faber_cli_args = faber_cli_parse_{}(faber_a, {});\n        \
                     {call}\n        \
                     exit(0);\n",
                    surface.record, command.index, call_arguments
                ));
            } else {
                let call = if takes_arena {
                    format!("{symbol}(faber_a);")
                } else {
                    format!("{symbol}();")
                };
                out.push_str(&format!("        {call}\n        exit(0);\n"));
            }
            out.push_str("    }\n");
        }
    }
    out.push_str(
        "    fprintf(stderr, \"error: unknown command '%s'\\n\", faber_words[0]);\n    \
         faber_cli_help();\n    \
         exit(2);\n}\n\n",
    );
    Ok(out)
}
