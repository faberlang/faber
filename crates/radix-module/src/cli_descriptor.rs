//! Static CLI entry descriptor: the encoder for the versioned `FCLI` wire
//! format.
//
// Wire counts are u8/u16 by format contract; truncation is intentional and
// bounded by CLI schema validation before encode.
#![allow(clippy::cast_possible_truncation)]
//!
//! The compiler serializes the analyzed [`CliProgram`] facts into a
//! compact, deterministic, target-neutral byte string that the LLVM host
//! runtime parses argv against at process start. CLI metadata is generated
//! from the analyzed CLI model — never reparsed from source — and no CLI
//! logic is keyed by fixture path.
//!
//! Ownership is split by design: this crate owns only the encoder; the
//! Faber LLVM host runtime (its `cli` module) owns the decoder and is the
//! decode authority for this format. The wire format is pinned here by the
//! byte layout below and the golden byte fixtures in the companion tests,
//! so an encoder change that would break the host fails loudly.
//!
//! Byte format (v1):
//! ```text
//! magic            4 bytes  "FCLI"
//! version          1 byte   CLI_DESCRIPTOR_VERSION
//! mode             1 byte   0 = SingleCommand (also NotCli), 1 = Subcommand
//! has_version      1 byte
//! has_description  1 byte
//! name             str
//! [version]        str       if has_version
//! [description]    str       if has_description
//! exit_tag         1 byte   0 none, 1 fixed, 2 binding, 3 field, 4 unsupported
//!   [i64]                    fixed
//!   [str]                    binding
//!   [str, str]               field (object, member)
//! global_options   u16 count + option records
//! global_operands  u16 count + operand records
//! options          u16 count + option records
//! operands         u16 count + operand records
//! commands         u16 count + command records
//! ```
//!
//! `str` is a u16 little-endian length followed by UTF-8 bytes. Integer
//! payloads are i64 little-endian; floats are f64 little-endian.

use crate::cli::{CliCommand, CliDefault, CliExit, CliMode, CliOperand, CliOption, CliProgram, CliType};
#[cfg(feature = "mir-llvm")]
use radix_mir_llvm::{CliAdapterField, CliAdapterPlan, CliRecordFunction};

/// Current static CLI descriptor version.
///
/// Written into every descriptor header. Any layout change that the host
/// decoder cannot read must bump this so old bytes are refused by version,
/// not misparsed; the golden fixtures pin the current layout.
pub const CLI_DESCRIPTOR_VERSION: u8 = 1;

// Magic bytes opening every descriptor; the host refuses anything else.
const CLI_DESCRIPTOR_MAGIC: &[u8; 4] = b"FCLI";

/// CLI value type tags shared by the encoder and the host decoder.
///
/// One byte per option/operand type; the numeric values are part of the
/// wire contract and must not be renumbered.
pub mod tags {
    /// `textus` (UTF-8 text).
    pub const TEXTUS: u8 = 0;
    /// `numerus` (integer).
    pub const NUMERUS: u8 = 1;
    /// `fractus` (floating point).
    pub const FRACTUS: u8 = 2;
    /// `bivalens` (boolean).
    pub const BIVALENS: u8 = 3;
    /// `octeti` (byte string).
    pub const OCTETI: u8 = 4;
    /// `ignotum` (unknown/unit).
    pub const IGNOTUM: u8 = 5;
    /// `lista textus` (list of text).
    pub const LISTA_TEXTUS: u8 = 6;
    /// `lista numerus` (list of integers).
    pub const LISTA_NUMERUS: u8 = 7;
}

/// Default value payload tags.
///
/// One byte selecting the payload shape that follows; values are part of
/// the wire contract.
pub mod default_tags {
    /// Text default (`str` payload).
    pub const TEXT: u8 = 0;
    /// Integer default (`i64` payload).
    pub const INTEGER: u8 = 1;
    /// Float default (`f64` payload).
    pub const FLOAT: u8 = 2;
    /// Boolean default (one byte payload).
    pub const BOOL: u8 = 3;
    /// `nil` default (no payload).
    pub const NIL: u8 = 4;
    /// Default authored as an expression, carried verbatim as source text
    /// (`str` payload; the host does not evaluate it).
    pub const EXPR: u8 = 5;
}

/// Exit policy tags.
///
/// One byte selecting the process-exit policy shape; values are part of
/// the wire contract.
pub mod exit_tags {
    /// No exit policy declared.
    pub const NONE: u8 = 0;
    /// Fixed exit code (`i64` payload).
    pub const FIXED: u8 = 1;
    /// Exit code read from a binding (`str` payload).
    pub const BINDING: u8 = 2;
    /// Exit code read from an object field (two `str` payloads).
    pub const FIELD: u8 = 3;
    /// Exit policy exists but is unsupported on this target (no payload).
    pub const UNSUPPORTED: u8 = 4;
}

/// Serialize an analyzed [`CliProgram`] into the versioned static descriptor.
///
/// Deterministic: fixed field order and the layout above mean the same
/// program always encodes to the same bytes (pinned by the golden byte
/// fixtures). Counts and path/alias lengths are truncated to their wire
/// widths (u16/u8) by format contract — CLI analysis bounds them before
/// encode, and this encoder does not re-check.
#[must_use]
pub fn serialize_cli_descriptor(program: &CliProgram) -> Vec<u8> {
    let mut writer = DescrWriter::default();
    writer.bytes(CLI_DESCRIPTOR_MAGIC);
    writer.u8(CLI_DESCRIPTOR_VERSION);
    writer.u8(match program.mode {
        CliMode::SingleCommand | CliMode::NotCli => 0,
        CliMode::Subcommand => 1,
    });
    writer.u8(u8::from(program.version.is_some()));
    writer.u8(u8::from(program.description.is_some()));
    writer.string(&program.name);
    if let Some(version) = &program.version {
        writer.string(version);
    }
    if let Some(description) = &program.description {
        writer.string(description);
    }
    write_exit(&mut writer, program.exit.as_ref());
    write_options(&mut writer, &program.global_options);
    write_operands(&mut writer, &program.global_operands);
    write_options(&mut writer, &program.options);
    write_operands(&mut writer, &program.operands);
    let commands = program.commands.len();
    writer.u16(commands as u16);
    for command in &program.commands {
        write_command(&mut writer, command);
    }
    writer.finish()
}

// Field order below is the wire order documented in the module header;
// the host decoder reads exactly this sequence.
fn write_exit(writer: &mut DescrWriter, exit: Option<&CliExit>) {
    match exit {
        None => writer.u8(exit_tags::NONE),
        Some(CliExit::Fixed(code)) => {
            writer.u8(exit_tags::FIXED);
            writer.i64(*code);
        }
        Some(CliExit::Binding(binding)) => {
            writer.u8(exit_tags::BINDING);
            writer.string(binding);
        }
        Some(CliExit::Field { object, field }) => {
            writer.u8(exit_tags::FIELD);
            writer.string(object);
            writer.string(field);
        }
        Some(CliExit::Unsupported) => writer.u8(exit_tags::UNSUPPORTED),
    }
}

// Option record: type tag, flag byte, optional short/long/description,
// optional default, then the binding name (always present).
fn write_options(writer: &mut DescrWriter, options: &[CliOption]) {
    writer.u16(options.len() as u16);
    for option in options {
        writer.u8(cli_type_tag(&option.ty));
        writer.u8(u8::from(option.flag));
        writer.opt_string(option.short.as_ref());
        writer.opt_string(option.long.as_ref());
        writer.opt_string(option.description.as_ref());
        writer.opt_default(option.default.as_ref());
        writer.string(&option.binding);
    }
}

// Operand record: type tag, rest byte, optional description, optional
// default, then the binding name.
fn write_operands(writer: &mut DescrWriter, operands: &[CliOperand]) {
    writer.u16(operands.len() as u16);
    for operand in operands {
        writer.u8(cli_type_tag(&operand.ty));
        writer.u8(u8::from(operand.rest));
        writer.opt_string(operand.description.as_ref());
        writer.opt_default(operand.default.as_ref());
        writer.string(&operand.binding);
    }
}

// Command record: u8 path-segment count + segments, u8 alias count +
// aliases, optional description, function name, optional args binding,
// then the command's own options and operands.
fn write_command(writer: &mut DescrWriter, command: &CliCommand) {
    writer.u8(command.path.len() as u8);
    for segment in &command.path {
        writer.string(segment);
    }
    writer.u8(command.aliases.len() as u8);
    for alias in &command.aliases {
        writer.string(alias);
    }
    writer.opt_string(command.description.as_ref());
    writer.string(&command.function);
    writer.opt_string(command.args_binding.as_ref());
    write_options(writer, &command.options);
    write_operands(writer, &command.operands);
}

// One tag byte per CLI type; renumbering is a wire-format break.
fn cli_type_tag(ty: &CliType) -> u8 {
    match ty {
        CliType::Textus => tags::TEXTUS,
        CliType::Numerus => tags::NUMERUS,
        CliType::Fractus => tags::FRACTUS,
        CliType::Bivalens => tags::BIVALENS,
        CliType::Octeti => tags::OCTETI,
        CliType::Ignotum => tags::IGNOTUM,
        CliType::ListaTextus => tags::LISTA_TEXTUS,
        CliType::ListaNumerus => tags::LISTA_NUMERUS,
    }
}

/// Build the static CLI adapter plan for the LLVM emitter: the serialized
/// descriptor plus the per-function record surfaces (entry first, then
/// commands in descriptor order) the emitted adapter seeds from the runtime
/// typed value table.
///
/// The plan crosses into the `mir-llvm` leaf, which embeds the descriptor
/// bytes as a constant and generates the adapter that fills each record
/// from the runtime's parsed argv values. Only commands with an
/// `argumenta` binding carry a record surface; dispatch-only commands stay
/// out of the record plan.
#[cfg(feature = "mir-llvm")]
#[must_use]
pub fn build_cli_adapter_plan(program: &CliProgram) -> CliAdapterPlan {
    let mut record_functions = Vec::with_capacity(program.commands.len() + 1);
    // Entry record surface: global + root-local options then operands, in the
    // same order `incipit_args_type` builds the entry record type.
    record_functions.push(CliRecordFunction {
        function: None,
        fields: cli_record_fields(
            program.global_options.iter().chain(program.options.iter()),
            program
                .global_operands
                .iter()
                .chain(program.operands.iter()),
        ),
    });
    for command in &program.commands {
        // Only commands with an `argumenta` binding carry a record surface;
        // dispatch-only commands stay out of the record plan.
        if command.args_binding.is_some() {
            record_functions.push(CliRecordFunction {
                function: Some(command.function_symbol),
                fields: cli_record_fields(
                    program.global_options.iter().chain(command.options.iter()),
                    program
                        .global_operands
                        .iter()
                        .chain(command.operands.iter()),
                ),
            });
        }
    }
    CliAdapterPlan {
        descriptor: serialize_cli_descriptor(program),
        subcommand: program.mode == CliMode::Subcommand,
        commands: program
            .commands
            .iter()
            .map(|command| command.function_symbol)
            .collect(),
        record_functions,
    }
}

// Field order must match the record type CLI analysis builds: options
// before operands, global before local. `optional` marks an option carrier
// (no default and not a flag); `list` marks an array carrier (rest operand
// or a `lista` type).
#[cfg(feature = "mir-llvm")]
fn cli_record_fields<'a>(
    options: impl Iterator<Item = &'a CliOption> + 'a,
    operands: impl Iterator<Item = &'a CliOperand> + 'a,
) -> Vec<CliAdapterField> {
    let mut fields = Vec::new();
    for option in options {
        fields.push(CliAdapterField {
            name: option.binding_symbol,
            ty: cli_type_tag(&option.ty),
            optional: option.default.is_none() && !option.flag,
            list: false,
        });
    }
    for operand in operands {
        fields.push(CliAdapterField {
            name: operand.binding_symbol,
            ty: cli_type_tag(&operand.ty),
            optional: false,
            list: operand.rest || matches!(operand.ty, CliType::ListaTextus | CliType::ListaNumerus),
        });
    }
    fields
}

/// Byte-append encoder for the descriptor; every method writes exactly one
/// wire field, at the widths the module header documents.
#[derive(Default)]
struct DescrWriter {
    bytes: Vec<u8>,
}

impl DescrWriter {
    fn u8(&mut self, value: u8) {
        self.bytes.push(value);
    }

    fn bytes(&mut self, value: &[u8]) {
        self.bytes.extend_from_slice(value);
    }

    fn u16(&mut self, value: u16) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn i64(&mut self, value: i64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    fn f64(&mut self, value: f64) {
        self.bytes.extend_from_slice(&value.to_le_bytes());
    }

    // str = u16 little-endian byte length + UTF-8 bytes.
    fn string(&mut self, value: &str) {
        self.u16(value.len() as u16);
        self.bytes.extend_from_slice(value.as_bytes());
    }

    // Optional string = presence byte (0/1) then the string when present.
    fn opt_string(&mut self, value: Option<&String>) {
        match value {
            Some(value) => {
                self.u8(1);
                self.string(value);
            }
            None => self.u8(0),
        }
    }

    // Optional default = presence byte, payload tag, then the payload in
    // the tag's fixed width (see `default_tags`).
    fn opt_default(&mut self, value: Option<&CliDefault>) {
        match value {
            None => self.u8(0),
            Some(default) => {
                self.u8(1);
                match default {
                    CliDefault::Text(value) => {
                        self.u8(default_tags::TEXT);
                        self.string(value);
                    }
                    CliDefault::Integer(value) => {
                        self.u8(default_tags::INTEGER);
                        self.i64(*value);
                    }
                    CliDefault::Float(value) => {
                        self.u8(default_tags::FLOAT);
                        self.f64(*value);
                    }
                    CliDefault::Bool(value) => {
                        self.u8(default_tags::BOOL);
                        self.u8(u8::from(*value));
                    }
                    CliDefault::Nil => {
                        self.u8(default_tags::NIL);
                    }
                    CliDefault::Expr(value) => {
                        self.u8(default_tags::EXPR);
                        self.string(value);
                    }
                }
            }
        }
    }

    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

#[cfg(test)]
#[path = "cli_descriptor_test.rs"]
mod tests;
