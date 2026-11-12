//! Encode normalized CLI metadata as a versioned, target-neutral `FCLI` descriptor.
//!
//! The input is an admitted `CliProgram`, not syntax or HIR. The encoder owns byte
//! layout; the consuming host runtime owns argv parsing and decoding. With `mir-llvm`,
//! this file also builds ordered argument-record metadata for emitted adapter code.
//! Neither path performs semantic analysis, evaluates defaults, or parses argv.
//
// Narrow wire prefixes are part of the existing layout, not checked conversions.
// Callers must bound values before encoding; CLI extraction does not enforce these
// wire-size limits. Every record and string payload is still appended in full.
#![allow(clippy::cast_possible_truncation)]
//!
//! Output is an owned byte vector, with deterministic field order and no padding.
//! Input vectors retain their order; global and local surfaces remain separate in
//! the descriptor. Symbols, spans, module paths, and root argument-binding names
//! are not serialized. The optional LLVM plan separately retains binding/function
//! symbols, which must belong to the same interner as the MIR adapter's metadata.
//!
//! No diagnostics, files, processes, or input mutation occur here. There is no
//! fallible encoding result: strings and vector counts must fit their wire widths.
//! Oversized lengths narrow modulo the prefix width while their payloads remain
//! complete, so this API can produce an undecodable stream if callers omit bounds.
//! Encoder-side golden tests pin selected layouts, not decoder compatibility or
//! runtime behavior; parity with the host decoder is not verified by this encoder.
//! The driver owns admission and target emission; source-leaf conversion instead
//! lives in `crate::codegen::cli_ir`.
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
//! payloads are i64 little-endian; floats are f64 little-endian. Boolean values
//! and presence markers use one byte, `0` or `1`. Every string's UTF-8 byte length
//! and every u16 record count must be at most 65,535; path-segment and alias counts
//! must be at most 255. `None` writes a zero presence/tag byte; `Some("")` instead
//! writes presence followed by a zero-length string. Empty vectors write zero counts.

use crate::cli::{CliCommand, CliDefault, CliExit, CliMode, CliOperand, CliOption, CliProgram, CliType};
#[cfg(feature = "mir-llvm")]
use radix_mir_llvm::{CliAdapterField, CliAdapterPlan, CliRecordFunction};

/// Current static CLI descriptor version.
///
/// Written into every descriptor header. Any layout change that the host
/// decoder cannot read requires a coordinated version change. This encoder only
/// writes the version; checking or refusing it belongs to the decoder. Golden
/// fixtures pin the current header and selected record layouts.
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
    /// Byte-list CLI category (`lista<b8>`), retaining the historical `octeti` tag.
    pub const OCTETI: u8 = 4;
    /// `ignotum` CLI category; parsing support is the consumer's responsibility.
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
    /// Non-literal default captured as expression debug text (`str` payload).
    /// This is not portable source code; encoding it does not evaluate the default.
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
    /// An exit expression exists but extraction could not reduce it (no payload).
    /// This sentinel records extraction limits, not a target-availability decision.
    pub const UNSUPPORTED: u8 = 4;
}

/// Serialize an analyzed [`CliProgram`] into the versioned static descriptor.
///
/// Preserves vector order and writes the same bytes for the same input, including
/// floating-point payload bits. `NotCli` uses the same mode byte as `SingleCommand`;
/// the descriptor therefore cannot recover that distinction. Absent metadata and
/// explicit empty strings/default-nil values retain distinct encodings.
///
/// Callers must establish CLI admission and bound every string byte length and
/// record count to u16, and every command path/alias count to u8. This function
/// checks neither condition and returns no encoding error. Oversized prefixes wrap
/// while all payload bytes/records are appended, potentially corrupting the stream.
/// CLI extraction does not establish those size bounds. No interner is needed for
/// serialization because the wire stores spellings rather than symbol IDs.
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

/// Encode an absent exit separately from the explicit unreduced-expression sentinel.
/// Binding/field payloads are names, not resolved values or executable expressions.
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

/// Encode options in producer order: type, flag posture, optional spellings/help,
/// optional default, then binding. Global posture is carried by the containing list,
/// not a record bit; symbol identity and source span are deliberately not on the wire.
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

/// Encode ordered positional declarations: type, rest posture, optional help/default,
/// then binding. Do not reorder these records: the runtime consumes positional values
/// according to this sequence. Their spans and symbols are not serialized.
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

/// Encode a command's route/aliases before its dispatch name and local surface.
/// Paths and aliases use u8 counts, while their individual strings use u16 byte lengths.
/// A missing argument binding is a zero presence byte, not an empty record declaration;
/// module provenance and function symbols stay outside this portable descriptor.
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

/// Project CLI types onto stable wire tags, not semantic type-arena IDs.
/// Exhaustive matching requires new source variants to choose an encoding explicitly.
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
/// out of the record plan. The entry record is always present, even with no fields;
/// its `function: None` denotes the entry, not a missing analysis result. All commands
/// remain in the dispatch-symbol vector in descriptor order, including those omitted
/// from record initialization.
///
/// Function and binding symbols are copied without re-interning; they must match
/// the consuming MIR metadata's interner. Fields are global-then-local options,
/// followed by global-then-local operands, matching argument-record construction in
/// semantic lowering. This pure builder validates neither symbols nor field types
/// and inherits `serialize_cli_descriptor`'s admission and wire-size preconditions.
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

/// Match semantic argument-record field order rather than descriptor list order.
/// Options without defaults that are not flags use an optional carrier; their
/// `list` bit is always false here. Operands are never marked optional, and their
/// `list` bit is set for a rest capture or either explicitly listed CLI list type.
/// These are adapter conventions, not a fresh derivation from semantic field types.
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
/// wire field, at the widths the module header documents. It performs no bounds
/// checks or padding; callers must obey wire limits before appending payloads.
#[derive(Default)]
struct DescrWriter {
    /// Append-only wire bytes; finalization moves them without adding a trailer.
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

    /// Prefix UTF-8 bytes with a narrowed u16 byte count, not a character count.
    /// The full payload is appended even if the count overflows; callers must bound it.
    fn string(&mut self, value: &str) {
        self.u16(value.len() as u16);
        self.bytes.extend_from_slice(value.as_bytes());
    }

    /// Preserve absence versus an explicitly empty string using a presence byte.
    fn opt_string(&mut self, value: Option<&String>) {
        match value {
            Some(value) => {
                self.u8(1);
                self.string(value);
            }
            None => self.u8(0),
        }
    }

    /// Preserve no-default versus explicit nil with a presence byte before the tag.
    /// Expression defaults remain descriptive bytes, never executable host code.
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

    /// Transfer the completed buffer without validation or a trailing checksum.
    fn finish(self) -> Vec<u8> {
        self.bytes
    }
}

/// One option or operand in flight, before it becomes a plan field.
struct SexpFieldDraft<'a> {
    binding: radix_lexer::Symbol,
    spelling: String,
    ty: &'a CliType,
    kind: SexpFieldKind,
    default: Option<&'a CliDefault>,
    short: Option<&'a str>,
    long: Option<&'a str>,
    description: Option<&'a str>,
    global: bool,
}

#[derive(Clone, Copy)]
enum SexpFieldKind {
    Option { flag: bool },
    Operand { rest: bool },
}

/// Build the s-expression target's argv plan from an admitted CLI program.
///
/// The plan's binding and function symbols are copied without re-interning and
/// must belong to the same interner the MIR lowering runs through. Fields keep
/// the descriptor record order (global-then-local options, then operands), the
/// same order the lowered record construction lists. Surfaces beyond the
/// slice — `octeti`/`ignotum` values, expression-valued defaults, mounted
/// commands — refuse with the target's stable issue slugs.
///
/// # Errors
///
/// Returns an error when a field uses an unsupported type or expression-valued
/// default, or when the program contains a mounted command unsupported by the
/// s-expression CLI target.
#[cfg(feature = "mir-sexp")]
pub fn build_sexp_cli_plan(
    program: &CliProgram,
    interner: &radix_lexer::Interner,
) -> Result<radix_mir_sexp::SexpCliPlan, radix_mir_sexp::SexpCliPlanError> {
    use radix_mir_sexp::{SexpCliCommand, SexpCliDefault, SexpCliField, SexpCliSurface, SexpCliType};

    let spelling = |symbol: radix_lexer::Symbol| interner.resolve(symbol).to_owned();
    let plan_field = |draft: &SexpFieldDraft<'_>| -> Result<SexpCliField, radix_mir_sexp::SexpCliPlanError> {
        let ty = match draft.ty {
            CliType::Textus => SexpCliType::Textus,
            CliType::Numerus => SexpCliType::Numerus,
            CliType::Fractus => SexpCliType::Fractus,
            CliType::Bivalens => SexpCliType::Bivalens,
            CliType::ListaTextus => SexpCliType::ListaTextus,
            CliType::ListaNumerus => SexpCliType::ListaNumerus,
            CliType::Octeti | CliType::Ignotum => {
                return Err(radix_mir_sexp::SexpCliPlanError::unsupported_operand_type(&draft.spelling));
            }
        };
        let default = match draft.default {
            None | Some(CliDefault::Nil) => None,
            Some(CliDefault::Text(value)) => Some(SexpCliDefault::Text(value.clone())),
            Some(CliDefault::Integer(value)) => Some(SexpCliDefault::Integer(*value)),
            Some(CliDefault::Float(value)) => Some(SexpCliDefault::Float(*value)),
            Some(CliDefault::Bool(value)) => Some(SexpCliDefault::Bool(*value)),
            // A nil default stays absent: the seeded field reads the same zero
            // value the MIR record placeholder carries.
            Some(CliDefault::Expr(_)) => {
                return Err(radix_mir_sexp::SexpCliPlanError::unsupported_operand_default(&draft.spelling));
            }
        };
        let (flag, operand, rest) = match draft.kind {
            SexpFieldKind::Option { flag } => (flag, false, false),
            SexpFieldKind::Operand { rest } => (false, true, rest),
        };
        Ok(SexpCliField {
            binding: draft.binding,
            spelling: draft.spelling.clone(),
            ty,
            flag,
            global: draft.global,
            default,
            short: draft.short.map(str::to_owned),
            long: draft.long.map(str::to_owned),
            description: draft.description.map(str::to_owned),
            operand,
            rest,
        })
    };
    let option_field = |option: &CliOption| -> Result<SexpCliField, radix_mir_sexp::SexpCliPlanError> {
        plan_field(&SexpFieldDraft {
            binding: option.binding_symbol,
            spelling: spelling(option.binding_symbol),
            ty: &option.ty,
            kind: SexpFieldKind::Option { flag: option.flag },
            default: option.default.as_ref(),
            short: option.short.as_deref(),
            long: option.long.as_deref(),
            description: option.description.as_deref(),
            global: option.global,
        })
    };
    let operand_field = |operand: &CliOperand| -> Result<SexpCliField, radix_mir_sexp::SexpCliPlanError> {
        plan_field(&SexpFieldDraft {
            binding: operand.binding_symbol,
            spelling: spelling(operand.binding_symbol),
            ty: &operand.ty,
            kind: SexpFieldKind::Operand { rest: operand.rest },
            default: operand.default.as_ref(),
            short: None,
            long: None,
            description: operand.description.as_deref(),
            global: operand.global,
        })
    };
    let mut entry_fields = Vec::new();
    for option in program.global_options.iter().chain(program.options.iter()) {
        entry_fields.push(option_field(option)?);
    }
    for operand in program
        .global_operands
        .iter()
        .chain(program.operands.iter())
    {
        entry_fields.push(operand_field(operand)?);
    }
    let mut commands = Vec::with_capacity(program.commands.len());
    for (index, command) in program.commands.iter().enumerate() {
        if command.module_path.is_some() {
            return Err(radix_mir_sexp::SexpCliPlanError::unsupported_mounted_command(
                command.function.as_str(),
            ));
        }
        let surface = if command.args_binding.is_some() {
            let mut fields = Vec::new();
            for option in program.global_options.iter().chain(command.options.iter()) {
                fields.push(option_field(option)?);
            }
            for operand in program
                .global_operands
                .iter()
                .chain(command.operands.iter())
            {
                fields.push(operand_field(operand)?);
            }
            Some(fields)
        } else {
            None
        };
        commands.push(SexpCliCommand {
            function: command.function_symbol,
            path: command.path.clone(),
            aliases: command.aliases.clone(),
            index: index + 1,
            surface,
        });
    }
    Ok(radix_mir_sexp::SexpCliPlan {
        name: program.name.clone(),
        version: program.version.clone(),
        description: program.description.clone(),
        subcommand: program.mode == CliMode::Subcommand,
        entry: SexpCliSurface { index: 0, fields: entry_fields },
        commands,
    })
}

#[cfg(test)]
#[path = "cli_descriptor_test.rs"]
mod tests;
