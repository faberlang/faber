//! Stable lexer/parser diagnostic codes and direct English message/help rendering.
//!
//! A category selects a stable code; an `issue` fact can refine its English explanation without
//! assigning another code. Inputs are typed `LexErrorKind` or `ParseErrorKind` values and named
//! `DiagnosticArg` facts from the front end. Outputs are static code/default-help pairs or optional
//! owned text. This module neither tokenizes nor parses source and needs no source buffer,
//! interner, AST, HIR, or semantic side tables. It does not validate the producer's argument schema
//! or decide whether a construct is accepted.
//!
//! Code assignments are explicit and independent of enum order. The inventories below feed
//! [`crate::all_diagnostic_specs`] for locale-pack validation: adding a kind requires both an
//! inventory entry and a spec match arm. Exhaustive matches check dispatch coverage, but cannot
//! detect an omitted inventory entry. Existing code meanings must remain stable.
//! Direct rendering uses the first exact argument-name match, treats empty strings as present,
//! and interpolates values without escaping. Missing required facts or unsupported issues
//! generally yield `None`, not an error or diagnostic; documented generic fallbacks are local
//! to individual helpers. Message and help lookups are independent and do not merge spec help.
//! There are no deliberate panic paths, mutations of caller state, file accesses, process
//! launches, or diagnostic emissions; text-producing calls only construct strings in memory.
//!
//! `catalog` owns shared argument lookup/quoting, and `catalog_semantic` owns analysis mappings.
//! Localized templates and keyword bindings belong to reader packs and the `locale` renderer;
//! calling these English helpers does not select a pack. Diagnostic conversion in
//! `radix-module/src/diagnostics/convert.rs` attaches stable codes and typed phase kinds, while
//! the neighbouring `render.rs` owns terminal output. Neither automatically installs this
//! module's direct-rendered prose. In particular, a parser-carried typed lexer failure follows
//! the lexer conversion path rather than being reconstructed from a parser argument string.

use super::catalog::{DiagnosticSpec, arg_value, quote_arg};
use radix_diagnostics::DiagnosticArg;
use radix_lexer::{HOMOGLYPH_ISSUE, LexErrorKind};
use radix_parser::ParseErrorKind;

// SYNTAX KINDS

/// Lexer categories enumerated by `all_diagnostic_specs` for locale-pack validation.
///
/// Keep each `LexErrorKind` exactly once; order is catalog enumeration order, not code numbering
/// or the order in which lexing discovers failures. This slice is not an error-recovery policy.
/// Unlike `lex_spec`'s exhaustive match, the slice itself does not enforce completeness or
/// uniqueness; catalog stability tests in `radix-module/src/diagnostics/catalog_test.rs` record
/// the current assignments.
pub(crate) const LEX_ERROR_KINDS: &[LexErrorKind] = &[
    LexErrorKind::UnterminatedString,
    LexErrorKind::NumberInvalid,
    LexErrorKind::EscapeInvalid,
    LexErrorKind::CharacterUnexpected,
    LexErrorKind::CommentSyntaxInvalid,
    LexErrorKind::InlineComment,
];

/// Parser categories enumerated by `all_diagnostic_specs`, including the lexer bridge category.
///
/// Keep each `ParseErrorKind` exactly once so pack validation sees its spec. Including `LexError`
/// exposes `PARSE000`; it does not replace the typed lexer identity retained during conversion.
pub(crate) const PARSE_ERROR_KINDS: &[ParseErrorKind] = &[
    ParseErrorKind::LexError,
    ParseErrorKind::Expected,
    ParseErrorKind::Unexpected,
    ParseErrorKind::ModifierDuplicate,
    ParseErrorKind::AnnotationInvalid,
    ParseErrorKind::DeclarationInvalid,
    ParseErrorKind::ModifierInvalid,
    ParseErrorKind::ParameterInvalid,
    ParseErrorKind::TypeParameterInvalid,
    ParseErrorKind::ClassBodyAbsent,
    ParseErrorKind::ClassNameAbsent,
    ParseErrorKind::FunctionBodyAbsent,
    ParseErrorKind::FunctionNameAbsent,
    ParseErrorKind::CasuArmInvalid,
    ParseErrorKind::CasuValueInvalid,
    ParseErrorKind::PatternInvalid,
    ParseErrorKind::StatementInvalid,
    ParseErrorKind::BlockAbsent,
    ParseErrorKind::ThereforeWrongContext,
    ParseErrorKind::ErgoWrongContext,
    ParseErrorKind::ConditionAbsent,
    ParseErrorKind::AssignmentTargetInvalid,
    ParseErrorKind::CallArgumentInvalid,
    ParseErrorKind::ExpressionInvalid,
    ParseErrorKind::LiteralInvalid,
    ParseErrorKind::MemberAccessInvalid,
    ParseErrorKind::OperatorInvalid,
    ParseErrorKind::UnterminatedGroup,
    ParseErrorKind::TypeInvalid,
    ParseErrorKind::TypeAnnotationInvalid,
    ParseErrorKind::UnterminatedTypeParams,
    ParseErrorKind::ImportInvalid,
    ParseErrorKind::CommentPlacementInvalid,
];

// STABLE CODES

/// Look up the stable `LEX` code and generic English help for any lexer error category.
///
/// The returned [`DiagnosticSpec`] borrows static strings and requires no issue arguments or
/// source context. Every current lexer row supplies help. This lookup does not allocate,
/// construct a diagnostic, render a message, or invoke [`lex_message`].
///
/// Preserve existing assignments and gaps when extending the compact lexer range rather than
/// deriving numbers from enum order or reusing a retired code's meaning. Different `issue` values
/// within one category share this spec; the lookup does not inspect their arguments.
#[must_use]
pub fn lex_spec(kind: LexErrorKind) -> DiagnosticSpec {
    match kind {
        LexErrorKind::UnterminatedString => DiagnosticSpec {
            code: "LEX001",
            help: Some("close the string literal before the end of the line or file"),
        },
        LexErrorKind::NumberInvalid => DiagnosticSpec {
            code: "LEX002",
            help: Some("check numeric separators and base prefixes"),
        },
        LexErrorKind::EscapeInvalid => DiagnosticSpec {
            code: "LEX003",
            help: Some("use a supported escape sequence or escape the backslash"),
        },
        LexErrorKind::CharacterUnexpected => DiagnosticSpec {
            code: "LEX004",
            help: Some("remove the character or escape it if it should be literal"),
        },
        LexErrorKind::CommentSyntaxInvalid => DiagnosticSpec {
            code: "LEX006",
            help: Some("prefix comments with # instead of // or /* */"),
        },
        LexErrorKind::InlineComment => DiagnosticSpec {
            code: "LEX007",
            help: Some("put the # comment on its own line above the code it documents"),
        },
    }
}

/// Look up the stable `PARSE` code and optional generic English help for any parser category.
///
/// The returned [`DiagnosticSpec`] borrows static strings and does not allocate. `help: None`
/// means the row has no generic recommendation, not that the parser error is unrecognized.
/// Issue-aware text is available independently through [`parse_message`] and [`parse_help`];
/// neither is invoked by this lookup.
///
/// `ParseErrorKind::LexError` maps to the bridge code `PARSE000`. Diagnostic conversion with
/// a retained typed lexer kind instead uses [`lex_spec`], preserving its `LEX` identity.
///
/// Parser codes are grouped by grammar area with intentional gaps: token errors, declarations,
/// statements, expressions, types, and imports. Preserve existing assignments when adding rows;
/// a code is neither an enum index nor a guarantee that parsing recovered successfully.
#[must_use]
pub fn parse_spec(kind: ParseErrorKind) -> DiagnosticSpec {
    match kind {
        ParseErrorKind::LexError => DiagnosticSpec {
            code: "PARSE000",
            help: Some("fix the lexer error first; parsing continues from clean tokens"),
        },
        ParseErrorKind::Expected => DiagnosticSpec {
            code: "PARSE001",
            help: Some("ensure the expected token is present in this position"),
        },
        ParseErrorKind::Unexpected => DiagnosticSpec {
            code: "PARSE002",
            help: Some("remove or reposition the unexpected token"),
        },
        ParseErrorKind::DeclarationInvalid => DiagnosticSpec {
            code: "PARSE010",
            help: Some("check declaration keywords and required parts"),
        },
        ParseErrorKind::FunctionNameAbsent => DiagnosticSpec {
            code: "PARSE011",
            help: None,
        },
        ParseErrorKind::FunctionBodyAbsent => DiagnosticSpec {
            code: "PARSE012",
            help: None,
        },
        ParseErrorKind::ClassNameAbsent => DiagnosticSpec {
            code: "PARSE013",
            help: None,
        },
        ParseErrorKind::ClassBodyAbsent => DiagnosticSpec {
            code: "PARSE014",
            help: None,
        },
        ParseErrorKind::ParameterInvalid => DiagnosticSpec {
            code: "PARSE015",
            help: Some("check parameter syntax and order"),
        },
        ParseErrorKind::TypeParameterInvalid => DiagnosticSpec {
            code: "PARSE016",
            help: Some("check type parameter list for commas and identifiers"),
        },
        ParseErrorKind::ModifierInvalid => DiagnosticSpec {
            code: "PARSE017",
            help: Some("move or remove the modifier"),
        },
        ParseErrorKind::AnnotationInvalid => DiagnosticSpec {
            code: "PARSE018",
            help: Some("add an annotation name after '@'"),
        },
        ParseErrorKind::ModifierDuplicate => DiagnosticSpec {
            code: "PARSE019",
            help: Some("remove the duplicate modifier"),
        },
        ParseErrorKind::StatementInvalid => DiagnosticSpec {
            code: "PARSE020",
            help: None,
        },
        ParseErrorKind::ConditionAbsent => DiagnosticSpec {
            code: "PARSE021",
            help: Some("add a condition expression"),
        },
        ParseErrorKind::BlockAbsent => DiagnosticSpec {
            code: "PARSE022",
            help: None,
        },
        ParseErrorKind::ThereforeWrongContext => DiagnosticSpec {
            code: "PARSE026",
            help: Some("use 'ergo' for a single-statement body, or wrap the body in braces"),
        },
        ParseErrorKind::ErgoWrongContext => DiagnosticSpec {
            code: "PARSE027",
            help: Some("use '∴' between a closure signature and its body"),
        },
        ParseErrorKind::PatternInvalid => DiagnosticSpec {
            code: "PARSE023",
            help: None,
        },
        ParseErrorKind::CasuArmInvalid => DiagnosticSpec {
            code: "PARSE024",
            help: None,
        },
        ParseErrorKind::CasuValueInvalid => DiagnosticSpec {
            code: "PARSE025",
            help: Some("use a valid case expression"),
        },
        ParseErrorKind::ExpressionInvalid => DiagnosticSpec {
            code: "PARSE030",
            help: Some("check expression syntax"),
        },
        ParseErrorKind::LiteralInvalid => DiagnosticSpec {
            code: "PARSE031",
            help: Some("check the literal form"),
        },
        ParseErrorKind::OperatorInvalid => DiagnosticSpec {
            code: "PARSE032",
            help: Some("check operator placement and operands"),
        },
        ParseErrorKind::UnterminatedGroup => DiagnosticSpec {
            code: "PARSE033",
            help: Some("close the grouping delimiter"),
        },
        ParseErrorKind::CallArgumentInvalid => DiagnosticSpec {
            code: "PARSE034",
            help: Some("check call argument syntax"),
        },
        ParseErrorKind::MemberAccessInvalid => DiagnosticSpec {
            code: "PARSE035",
            help: Some("check member access syntax"),
        },
        ParseErrorKind::AssignmentTargetInvalid => DiagnosticSpec {
            code: "PARSE036",
            help: Some("assign only to valid lvalues"),
        },
        ParseErrorKind::TypeInvalid => DiagnosticSpec {
            code: "PARSE040",
            help: Some("check type syntax"),
        },
        ParseErrorKind::TypeAnnotationInvalid => DiagnosticSpec {
            code: "PARSE041",
            help: Some("check type annotation form"),
        },
        ParseErrorKind::UnterminatedTypeParams => DiagnosticSpec {
            code: "PARSE042",
            help: Some("close the type parameter list with '>'"),
        },
        ParseErrorKind::ImportInvalid => DiagnosticSpec {
            code: "PARSE050",
            help: Some("check import syntax"),
        },
        ParseErrorKind::CommentPlacementInvalid => DiagnosticSpec {
            code: "PARSE060",
            help: Some(
                "place comments before a statement, declaration, or member; or immediately before a block's closing '}' or end of file",
            ),
        },
    }
}

// ISSUE RENDERING

/// Render direct English message text for a lexer category and its named diagnostic facts.
///
/// Delimiter, number, unexpected-character, and comment-syntax cases select on `issue`.
/// Unexpected-character text also requires `char`, and the homoglyph issue requires
/// `suggestion`. Escape and inline-comment categories render without any arguments.
///
/// `Some` owns a message, not a complete diagnostic. `None` means the issue is missing or
/// unrecognized, or a selected arm lacks a required fact. Empty values count as present and
/// the first duplicate name wins; interpolation adds no escaping. There is no locale-pack
/// lookup, diagnostic emission, or fallback to [`lex_spec`]'s generic help. Unused facts are
/// ignored; callers displaying source-supplied values must apply their own terminal sanitization.
#[must_use]
pub fn lex_message(kind: LexErrorKind, args: &[DiagnosticArg]) -> Option<String> {
    let issue = arg_value(args, "issue");
    match kind {
        LexErrorKind::UnterminatedString => match issue? {
            "unterminated_ascii_literal" => Some("unterminated ascii literal".to_owned()),
            "newline_in_ascii_literal" => {
                Some("unterminated ascii literal (newline in literal)".to_owned())
            }
            "unterminated_backtick_template_literal" => {
                Some("unterminated backtick template literal".to_owned())
            }
            "unterminated_octeti_literal" => Some("unterminated octeti literal".to_owned()),
            "unterminated_regex_literal" => Some("unterminated regex literal".to_owned()),
            "empty_regex_literal" => {
                Some("empty regex literal; write a pattern between the slashes".to_owned())
            }
            "unterminated_string_literal" => Some("unterminated string literal".to_owned()),
            "newline_in_string_literal" => {
                Some("unterminated string literal (newline in string)".to_owned())
            }
            "unterminated_guillemet_block_string_literal" => {
                Some("unterminated guillemet block string literal".to_owned())
            }
            _ => None,
        },
        LexErrorKind::NumberInvalid => match issue? {
            "invalid_hexadecimal_number" => Some("invalid hexadecimal number".to_owned()),
            "invalid_binary_number" => Some("invalid binary number".to_owned()),
            "invalid_octal_number" => Some("invalid octal number".to_owned()),
            "invalid_floating_point_number" => Some("invalid floating-point number".to_owned()),
            "invalid_integer" => Some("invalid integer".to_owned()),
            _ => None,
        },
        LexErrorKind::EscapeInvalid => Some("invalid escape sequence".to_owned()),
        LexErrorKind::CharacterUnexpected => match issue? {
            "unexpected_character" => {
                let ch = arg_value(args, "char")?;
                Some(format!("unexpected character: {ch}"))
            }
            HOMOGLYPH_ISSUE => {
                let ch = arg_value(args, "char")?;
                let suggestion = arg_value(args, "suggestion")?;
                Some(format!(
                    "unexpected character: '{ch}'; did you mean '{suggestion}'?"
                ))
            }
            _ => None,
        },
        LexErrorKind::CommentSyntaxInvalid => match issue? {
            "c_style_line_comment" => Some(
                "C-style // comments are not valid in Faber; use # for line comments".to_owned(),
            ),
            "c_style_block_comment" => Some(
                "C-style /* */ block comments are not valid in Faber; use # for line comments"
                    .to_owned(),
            ),
            "unterminated_c_style_block_comment" => Some(
                "unterminated C-style block comment; Faber uses # for line comments".to_owned(),
            ),
            _ => None,
        },
        LexErrorKind::InlineComment => {
            Some("# comments must start a line; move this comment above the code".to_owned())
        }
    }
}

/// Quote a supplied keyword argument, or the English spelling when that argument is absent.
///
/// Empty supplied values remain empty inside quotes. This helper performs no locale lookup;
/// the pack renderer resolves keyword bindings separately from these direct English messages.
/// The `english` fallback is the English pack's spelling of the canonical keyword, so
/// registry-direct renders match the localized render for a pack lacking the row.
fn keyword_or_english(args: &[DiagnosticArg], keyword: &str, english: &str) -> String {
    quote_arg(args, keyword).unwrap_or_else(|| format!("'{english}'"))
}

/// Render optional direct English message text from a parser category and named facts.
///
/// Supply the kind and facts from the same parser finding. Many categories require a recognized
/// `issue` and its interpolation arguments; others return category-level text without facts.
/// Argument lookup uses the first exact name match and accepts empty strings without escaping.
/// Declaration messages use English keyword spellings when an explicit keyword argument is
/// absent; this is not locale selection.
///
/// `None` means no message is provided for this input, including missing required facts. The
/// lexer bridge and parameter-invalid categories always return `None`. A typed lexer bridge
/// belongs to the lexer conversion/rendering path, not string-based reconstruction here.
///
/// The `Expected` category may fall back to an `expected` argument for absent or unrecognized
/// issues; a recognized arm missing a required fact returns `None` directly. Statement and
/// pattern categories use generic arguments only when `issue` is absent. This function does
/// not construct a diagnostic, consult a locale pack, or invoke [`parse_help`]. Unused facts are
/// ignored, including any pre-rendered `legacy_message`; callers must not use this lookup to
/// validate a diagnostic's argument set.
///
/// # Category-level arguments
///
/// Alongside the issue-specific cases in the helpers below, these categories consume grammar
/// descriptions or keyword spellings directly. Supply already chosen reader spellings: quoting
/// here is presentation, not keyword translation or terminal sanitization.
///
/// | Category | Facts required for its category-level message |
/// | --- | --- |
/// | `Expected` | `expected`, only if no recognized issue arm returned first. |
/// | `BlockAbsent` | `block` and `ergo`, both quoted. |
/// | `CasuArmInvalid` | `casu` and `ceterum`, both quoted. |
/// | `StatementInvalid` without `issue` | `statement`; `ad` receives special text. |
/// | `PatternInvalid` without `issue` | Quoted `wildcard` and unquoted `identifier` description. |
///
/// The function/class name/body categories use their `functio` or `genus` fact when present and
/// otherwise the corresponding English spelling. Other interpolation requirements belong to the
/// selected issue, not merely to its broad category.
#[must_use]
pub fn parse_message(kind: ParseErrorKind, args: &[DiagnosticArg]) -> Option<String> {
    match kind {
        // Lex identity is typed on `Diagnostic::error_kind` after conversion.
        // Do not reconstruct `LexErrorKind` from Debug-text `lex_kind` args.
        ParseErrorKind::LexError => None,
        ParseErrorKind::Expected => expected_message(args),
        ParseErrorKind::Unexpected => unexpected_message(args),
        ParseErrorKind::DeclarationInvalid => Some("invalid declaration".to_owned()),
        ParseErrorKind::ModifierInvalid => Some("invalid modifier".to_owned()),
        ParseErrorKind::ModifierDuplicate => Some("duplicate modifier".to_owned()),
        ParseErrorKind::AnnotationInvalid => invalid_annotation_message(args),
        ParseErrorKind::FunctionNameAbsent => Some(format!(
            "expected function name after {}",
            keyword_or_english(args, "functio", "fn")
        )),
        ParseErrorKind::FunctionBodyAbsent => Some(format!(
            "expected function body for {} declaration",
            keyword_or_english(args, "functio", "fn")
        )),
        ParseErrorKind::ClassNameAbsent => Some(format!(
            "expected class name after {}",
            keyword_or_english(args, "genus", "class")
        )),
        ParseErrorKind::ClassBodyAbsent => Some(format!(
            "expected class body after {} declaration",
            keyword_or_english(args, "genus", "class")
        )),
        ParseErrorKind::ParameterInvalid => invalid_parameter_message(args),
        ParseErrorKind::TypeParameterInvalid => invalid_type_parameter_message(args),
        // These keyword facts already describe the reader's grammar. Replacing a missing fact
        // with a guessed delimiter would hide an incomplete diagnostic from the producer.
        ParseErrorKind::BlockAbsent => quote_arg(args, "block").and_then(|block| {
            quote_arg(args, "ergo").map(|ergo| format!("expected {block} block or {ergo} body"))
        }),
        ParseErrorKind::ThereforeWrongContext => {
            Some("∴ is only for compact clausurae; use ergo for a single-statement body".to_owned())
        }
        ParseErrorKind::ErgoWrongContext => {
            Some("then is only for single-statement bodies; use ∴ for a compact lambda".to_owned())
        }
        ParseErrorKind::PatternInvalid => invalid_pattern_message(args),
        ParseErrorKind::CasuArmInvalid => quote_arg(args, "casu").and_then(|casu| {
            quote_arg(args, "ceterum")
                .map(|ceterum| format!("expected {casu} arm or {ceterum} default"))
        }),
        ParseErrorKind::CasuValueInvalid => Some("invalid case value".to_owned()),
        ParseErrorKind::StatementInvalid => invalid_statement_message(args),
        ParseErrorKind::ConditionAbsent => Some("missing condition".to_owned()),
        ParseErrorKind::AssignmentTargetInvalid => Some("invalid assignment target".to_owned()),
        ParseErrorKind::CallArgumentInvalid => Some("invalid call argument".to_owned()),
        ParseErrorKind::ExpressionInvalid => invalid_expression_message(args),
        ParseErrorKind::LiteralInvalid => Some("invalid literal".to_owned()),
        ParseErrorKind::MemberAccessInvalid => Some("invalid member access".to_owned()),
        ParseErrorKind::OperatorInvalid => Some("invalid operator".to_owned()),
        ParseErrorKind::UnterminatedGroup => Some("unterminated group".to_owned()),
        ParseErrorKind::TypeInvalid => invalid_type_message(args),
        ParseErrorKind::TypeAnnotationInvalid => Some("invalid type annotation".to_owned()),
        ParseErrorKind::UnterminatedTypeParams => Some("unterminated type parameters".to_owned()),
        ParseErrorKind::ImportInvalid => invalid_import_message(args),
        ParseErrorKind::CommentPlacementInvalid => {
            Some("comment is not in a legal attachment position".to_owned())
        }
    }
}

/// Render optional direct English remediation independently of [`parse_message`].
///
/// Supply the kind and named facts from the same parser finding. `Some` owns help for a
/// supported category/issue; `None` means no help arm or a missing required fact, not that the
/// finding is invalid. The first duplicate name wins, empty values count as present, and
/// interpolated values are not escaped. Some declaration keywords fall back to the English
/// pack's spelling, not to a selected reader locale.
///
/// This lookup does not merge [`parse_spec`]'s generic help, render a message, emit diagnostics,
/// or consult a locale pack. In particular, message availability does not imply help
/// availability, and an unknown statement/pattern issue does not use the issue-less fallback.
/// For example, a function-body message can use its English keyword fallback, while its help
/// requires a `block` fact. A caller wanting generic spec help after `None` must select it
/// explicitly; this function never makes that policy decision.
/// Look up parse help using the typed [`DiagnosticId`].
#[must_use]
pub fn parse_help_for_id(
    id: Option<radix_diagnostics::DiagnosticId>,
    kind: ParseErrorKind,
    args: &[DiagnosticArg],
) -> Option<String> {
    if arg_value(args, "issue").is_some() {
        return parse_help(kind, args);
    }
    let issue = match id {
        Some(radix_diagnostics::DiagnosticId::IsValueLiteralNamesEquality) => {
            Some("est_value_literal_names_equality")
        }
        _ => None,
    };
    if let Some(issue) = issue {
        let mut with_issue = Vec::with_capacity(args.len() + 1);
        with_issue.push(DiagnosticArg::new("issue", issue));
        with_issue.extend(args.iter().cloned());
        return parse_help(kind, &with_issue);
    }
    parse_help(kind, args)
}

#[must_use]
pub fn parse_help(kind: ParseErrorKind, args: &[DiagnosticArg]) -> Option<String> {
    match kind {
        ParseErrorKind::Expected => expected_help(args),
        ParseErrorKind::Unexpected => unexpected_help(args),
        ParseErrorKind::AnnotationInvalid => invalid_annotation_help(args),
        ParseErrorKind::FunctionNameAbsent => {
            let functio = keyword_or_english(args, "functio", "fn");
            Some(format!("add a function name after {functio}"))
        }
        ParseErrorKind::FunctionBodyAbsent => {
            let block = quote_arg(args, "block")?;
            Some(format!("add a {block} to the function declaration"))
        }
        ParseErrorKind::ClassNameAbsent => {
            let genus = keyword_or_english(args, "genus", "class");
            Some(format!("add a class name after {genus}"))
        }
        ParseErrorKind::ClassBodyAbsent => {
            let genus = keyword_or_english(args, "genus", "class");
            Some(format!("add a block after the {genus} declaration header"))
        }
        ParseErrorKind::ParameterInvalid => invalid_parameter_help(args),
        ParseErrorKind::TypeParameterInvalid => invalid_type_parameter_help(args),
        ParseErrorKind::BlockAbsent => {
            let block = quote_arg(args, "block")?;
            let ergo = quote_arg(args, "ergo")?;
            Some(format!(
                "add {block} or introduce a single statement with {ergo}"
            ))
        }
        ParseErrorKind::ThereforeWrongContext => {
            Some("use 'ergo' for a single-statement body, or wrap the body in braces".to_owned())
        }
        ParseErrorKind::ErgoWrongContext => {
            Some("use '∴' between a closure signature and its body".to_owned())
        }
        ParseErrorKind::PatternInvalid => invalid_pattern_help(args),
        ParseErrorKind::CasuArmInvalid => {
            let casu = quote_arg(args, "casu")?;
            let ceterum = quote_arg(args, "ceterum")?;
            Some(format!(
                "start the dispatch arm with {casu} or close with {ceterum}"
            ))
        }
        ParseErrorKind::StatementInvalid => invalid_statement_help(args),
        ParseErrorKind::ExpressionInvalid => invalid_expression_help(args),
        ParseErrorKind::TypeInvalid => invalid_type_help(args),
        ParseErrorKind::ImportInvalid => invalid_import_help(args),
        _ => None,
    }
}

// PARAMETERS

/// Leave direct parameter-invalid messages absent for every payload.
///
/// This category currently has no issue rendering here; arguments are deliberately unused.
fn invalid_parameter_message(_args: &[DiagnosticArg]) -> Option<String> {
    None
}

/// Leave direct parameter-invalid help absent; this does not consult the spec's generic advice.
fn invalid_parameter_help(_args: &[DiagnosticArg]) -> Option<String> {
    None
}

// STATEMENTS

/// Prefer an issue-specific statement message over the issue-less `statement` description.
///
/// An unknown supplied issue returns `None`, even when `statement` is available. Without an
/// issue, `ad` gets its expression-position explanation; other statement values are quoted.
fn invalid_statement_message(args: &[DiagnosticArg]) -> Option<String> {
    // An issue identifies a specific refusal; generic statement text must not obscure it,
    // even when this catalog does not recognize the issue yet.
    if let Some(issue) = arg_value(args, "issue") {
        return statement_issue_message(issue);
    }
    let statement = arg_value(args, "statement")?;
    match statement {
        "ad" => Some("call is only valid in expression position".to_owned()),
        _ => quote_arg(args, "statement")
            .map(|statement| format!("{statement} is not a valid statement form")),
    }
}

/// Explain recognized `discerne` subject-list errors without attempting parser recovery.
///
/// Unknown issues return `None`; the caller decides whether generic context is applicable.
fn statement_issue_message(issue: &str) -> Option<String> {
    match issue {
        "discerne_subject_comma_retired" => {
            Some("a comma no longer separates match subjects; separate them with 'with'".to_owned())
        }
        "discerne_subject_not_path" => {
            Some("a match subject is a name or a member path, not an expression".to_owned())
        }
        _ => None,
    }
}

/// Use statement-issue remediation, or `replacement` only when no issue was supplied.
///
/// Unknown issues and missing replacement facts return `None`; replacement text is not quoted.
fn invalid_statement_help(args: &[DiagnosticArg]) -> Option<String> {
    if let Some(issue) = arg_value(args, "issue") {
        return statement_issue_help(issue);
    }
    let replacement = arg_value(args, "replacement")?;
    Some(format!("use {replacement}"))
}

/// Recommend the subject separator or a named subject for recognized `discerne` issues.
///
/// Unknown issues have no recommendation rather than receiving a generic replacement.
fn statement_issue_help(issue: &str) -> Option<String> {
    match issue {
        "discerne_subject_comma_retired" => {
            Some("write 'match a with b { … }'; 'with' is the only subject separator".to_owned())
        }
        "discerne_subject_not_path" => {
            Some("bind the value to a name first, then match on that name".to_owned())
        }
        _ => None,
    }
}

// PATTERNS

/// Prefer a pattern issue; only issue-less findings use `wildcard` and `identifier` context.
///
/// The wildcard is quoted, the identifier description is not. Both are required for the
/// generic message, and an unknown issue does not fall through to that generic message.
fn invalid_pattern_message(args: &[DiagnosticArg]) -> Option<String> {
    // Keep issue-specific failures separate from the issue-less expected-pattern description.
    if let Some(issue) = arg_value(args, "issue") {
        return pattern_issue_message(issue);
    }
    quote_arg(args, "wildcard").and_then(|wildcard| {
        arg_value(args, "identifier")
            .map(|identifier| format!("expected pattern such as {wildcard} or {identifier}"))
    })
}

/// Explain the recognized retired pattern-separator issue; other issues return `None`.
fn pattern_issue_message(issue: &str) -> Option<String> {
    match issue {
        "discerne_pattern_comma_retired" => {
            Some("a comma no longer separates arm patterns; separate them with 'cum'".to_owned())
        }
        _ => None,
    }
}

/// Render issue-specific pattern advice or require both `wildcard` and `identifier` facts.
///
/// Generic advice is available only when `issue` is absent, not when an unknown one is present.
fn invalid_pattern_help(args: &[DiagnosticArg]) -> Option<String> {
    if let Some(issue) = arg_value(args, "issue") {
        return pattern_issue_help(issue);
    }
    let wildcard = quote_arg(args, "wildcard")?;
    let identifier = arg_value(args, "identifier")?;
    Some(format!(
        "use {wildcard}, a literal, or an {identifier} pattern"
    ))
}

/// Recommend the current arm-pattern separator for the recognized issue only.
fn pattern_issue_help(issue: &str) -> Option<String> {
    match issue {
        "discerne_pattern_comma_retired" => {
            Some("write 'casu a cum b { … }'; 'cum' is the only pattern separator".to_owned())
        }
        _ => None,
    }
}

// TYPE PARAMETERS

/// Explain type/size parameter ordering when `issue` names that error and `size_param` is present.
///
/// The size-parameter spelling is producer-supplied; missing facts or other issues return `None`.
fn invalid_type_parameter_message(args: &[DiagnosticArg]) -> Option<String> {
    let issue = arg_value(args, "issue")?;
    match issue {
        "type_param_after_magnitudo" => {
            let size_param = arg_value(args, "size_param")?;
            Some(format!(
                "type parameters must precede {size_param} parameters in generic lists"
            ))
        }
        "generic_param_after_via" => {
            let policy_param = arg_value(args, "policy_param")?;
            Some(format!(
                "type and size parameters must precede {policy_param} parameters in generic lists"
            ))
        }
        "generic_policy_default_unsupported" => {
            let parameter = arg_value(args, "parameter")?;
            Some(format!(
                "generic policy parameter {parameter} does not support default values"
            ))
        }
        _ => None,
    }
}

/// Use the producer's `size_param` spelling in ordering advice for the matching issue.
///
/// Missing facts or unrelated issues leave help absent rather than choosing a locale spelling.
fn invalid_type_parameter_help(args: &[DiagnosticArg]) -> Option<String> {
    let issue = arg_value(args, "issue")?;
    match issue {
        "type_param_after_magnitudo" => {
            let size_param = arg_value(args, "size_param")?;
            Some(format!(
                "move type parameters before {size_param} parameters"
            ))
        }
        "generic_param_after_via" => {
            let policy_param = arg_value(args, "policy_param")?;
            Some(format!(
                "move type and size parameters before {policy_param} parameters"
            ))
        }
        "generic_policy_default_unsupported" => {
            let parameter = arg_value(args, "parameter")?;
            Some(format!(
                "remove the default from `via {parameter}` and pass the policy explicitly at call sites"
            ))
        }
        _ => None,
    }
}

// EXPECTED TOKENS

/// Render a recognized expected-token issue, otherwise use the opaque `expected` description.
///
/// A recognized arm's missing interpolation fact returns `None` immediately. Only an absent or
/// unrecognized issue reaches the generic description; this is not token pretty-printing.
fn expected_message(args: &[DiagnosticArg]) -> Option<String> {
    if let Some(issue) = arg_value(args, "issue") {
        match issue {
            "secus_si_else_if" => return Some("use 'elif' for else-if".to_owned()),
            "requirit_iace" => {
                return Some("expected 'throw' after the require condition".to_owned());
            }
            "requirit_else_rejected" => {
                return Some("'else' is not the particle on require".to_owned());
            }
            "reice_iace" => return Some("expected 'throw' after the reject condition".to_owned()),
            "reice_else_rejected" => {
                return Some("'else' is not the particle on reject".to_owned());
            }
            "adfirma_else_rejected" => {
                return Some("'else' is not the particle on assert".to_owned());
            }
            "adfirma_message_particle" => {
                return Some("expected 'panic' before the assert message".to_owned());
            }
            "expected_keyword" => {
                let keyword = quote_arg(args, "keyword")?;
                return Some(format!("expected {keyword}"));
            }
            "lege_lineam" => {
                let lege = quote_arg(args, "lege")?;
                let lineam = quote_arg(args, "lineam")?;
                return Some(format!("expected {lege} or {lineam}"));
            }
            "expected_mutability_keyword" => {
                let fixum = quote_arg(args, "fixum")?;
                let varia = quote_arg(args, "varia")?;
                return Some(format!("expected {fixum} or {varia}"));
            }
            "expected_method_declaration" => {
                let functio = quote_arg(args, "functio")?;
                return Some(format!(
                    "expected a method declaration; write the method as a {functio} declaration"
                ));
            }
            "expected_praepara_hook" => {
                let praepara = quote_arg(args, "praepara")?;
                let praeparabit = quote_arg(args, "praeparabit")?;
                let postpara = quote_arg(args, "postpara")?;
                let postparabit = quote_arg(args, "postparabit")?;
                return Some(format!(
                    "expected a {praepara} hook; write {praepara}, {praeparabit}, {postpara} or {postparabit}"
                ));
            }
            "expected_scribe_keyword" => {
                let scribe = quote_arg(args, "scribe")?;
                let vide = quote_arg(args, "vide")?;
                let mone = quote_arg(args, "mone")?;
                let nota = quote_arg(args, "nota")?;
                return Some(format!(
                    "expected a {scribe} keyword; write {scribe}, {vide}, {mone} or {nota}"
                ));
            }
            "expected_incipit_keyword" => {
                let incipit = quote_arg(args, "incipit")?;
                return Some(format!("expected {incipit}"));
            }
            "reducta_source" => {
                return Some("expected a reduction source after the reduction operator".to_owned());
            }
            "itera_mode" | "mutability_marker" => {
                let expected = arg_value(args, "expected")?;
                return Some(format!("expected {expected}"));
            }
            "annotation_name" => return Some("expected annotation name".to_owned()),
            "duplicate_rest_pattern" => return Some("rest pattern already specified".to_owned()),
            "test_case_or_setup" => return Some("expected test case or setup".to_owned()),
            "test_modifier_integer" => {
                let modifier = quote_arg(args, "modifier")?;
                return Some(format!("expected integer after {modifier}"));
            }
            "tensor_figura_after_element" => {
                return Some("tensor requires a Figura shape after element type".to_owned());
            }
            "sparsa_figura_after_element" => {
                return Some("sparse requires a Figura shape after element type".to_owned());
            }
            "vector_width_after_element" => {
                return Some("vector requires a width after element type".to_owned());
            }
            "matrix_figura_after_element" => {
                return Some(
                    "matrix requires a two-dimensional Figura shape after element type".to_owned(),
                );
            }
            "atomic_single_element" => {
                return Some("atomic accepts exactly one element type".to_owned());
            }
            "retired_prefix_predicate" => {
                let predicate = arg_value(args, "predicate")?;
                return Some(format!("{predicate} is no longer prefix predicate syntax"));
            }
            "membership_keyword_retired" => {
                let keyword = quote_arg(args, "keyword")?;
                let glyph = quote_arg(args, "glyph")?;
                return Some(format!(
                    "{keyword} is a retired membership operator; membership is spelled {glyph}"
                ));
            }
            "equality_non_missing_est" => {
                return Some("expected 'est' after 'non' in equality expression".to_owned());
            }
            "est_non_spelling" => {
                return Some("'est non' is not the identity negation spelling".to_owned());
            }
            "closure_body_start" => {
                return Some("expected ':' or '{' after closure parameters".to_owned());
            }
            "ad_ascii_route" => return Some("expected ascii literal route after 'ad'".to_owned()),
            "json_quoted_key" => {
                return Some("JSON keys must be quoted strings; use \"name\": value".to_owned());
            }
            "json_string_key" => return Some("expected JSON string key".to_owned()),
            "field_value_separator" => return Some("expected '='".to_owned()),
            "call_type_args_start" => return Some("expected '<'".to_owned()),
            "gradient_empty_selector_list" => {
                return Some(
                    "the gradient selector list after ∇ must name at least one primal call argument".to_owned(),
                );
            }
            _ => {}
        }
    }

    // Unknown issues can still carry a useful expected-token description. Recognized arms
    // with incomplete facts have already returned None rather than losing their context.
    let expected = arg_value(args, "expected")?;
    Some(format!("expected {expected}"))
}

/// Dispatch expected-token advice by issue, using generic `expected` help when appropriate.
///
/// Unknown issues can reach the fallback through the issue helpers. Recognized arms that lack
/// a required fact return `None` instead, preserving the difference from an unknown issue.
fn expected_help(args: &[DiagnosticArg]) -> Option<String> {
    if let Some(issue) = arg_value(args, "issue") {
        return expected_help_issue(issue, args);
    }
    expected_help_fallback(args)
}

/// Handle control-flow and binding expectations before delegating the remaining issue cases.
///
/// This is the first part of one help lookup, not a second diagnostic or parser-recovery pass.
fn expected_help_issue(issue: &str, args: &[DiagnosticArg]) -> Option<String> {
    match issue {
        "secus_si_else_if" => Some("replace else if with elif".to_owned()),
        "requirit_iace" => Some("write require cond throw err".to_owned()),
        "requirit_else_rejected" | "reice_else_rejected" => {
            Some("use 'throw' for the recoverable payload".to_owned())
        }
        "reice_iace" => Some("write reject cond throw err".to_owned()),
        "adfirma_else_rejected" => Some("use 'panic' for the optional panic message".to_owned()),
        "adfirma_message_particle" => Some("write assert cond panic message".to_owned()),
        "itera_mode" => Some("choose one iteration mode before the iterable expression".to_owned()),
        "annotation_name" => Some("add an annotation name after @".to_owned()),
        other => expected_help_issue_late(other, args),
    }
}

/// Complete expected-token help for patterns, tests, type forms, and expression delimiters.
///
/// Unknown issues fall back to `expected`; missing facts in a recognized arm do not. Splitting
/// the match keeps the dispatch readable without changing this precedence.
fn expected_help_issue_late(issue: &str, args: &[DiagnosticArg]) -> Option<String> {
    match issue {
        "duplicate_rest_pattern" => {
            let keyword = quote_arg(args, "keyword")?;
            return Some(format!("keep only one {keyword} rest binding"));
        }
        "mutability_marker" => {
            return Some("add let or mut before the binding name".to_owned());
        }
        "test_case_or_setup" => {
            let proba = quote_arg(args, "proba")?;
            let probandum = quote_arg(args, "probandum")?;
            let setup = quote_arg(args, "setup")?;
            return Some(format!(
                "start the body item with {proba}, {probandum}, or {setup}"
            ));
        }
        "test_modifier_integer" => {
            let modifier = quote_arg(args, "modifier")?;
            return Some(format!("put an integer literal after {modifier}"));
        }
        "tensor_figura_after_element" => {
            return Some("add a comma and Figura shape, such as tensor<T, []>".to_owned());
        }
        "sparsa_figura_after_element" => {
            return Some("add a comma and Figura shape, such as sparse<T, []>".to_owned());
        }
        "vector_width_after_element" => {
            return Some("add a comma and vector width, such as vector<T, [4]>".to_owned());
        }
        "matrix_figura_after_element" => {
            return Some("add a comma and shape, such as matrix<T, [4, 4]>".to_owned());
        }
        "atomic_single_element" => {
            return Some("remove the extra type parameter; use atomic<T>".to_owned());
        }
        "retired_prefix_predicate" => {
            let replacement = arg_value(args, "replacement")?;
            return Some(format!("rewrite with {replacement}"));
        }
        "equality_non_missing_est" => {
            return Some("write identity negation as non est".to_owned());
        }
        "membership_keyword_retired" => {
            let glyph = quote_arg(args, "glyph")?;
            return Some(format!(
                "write {glyph} (or ∉ to negate) between the element and the collection or range"
            ));
        }
        "est_non_spelling" => return Some("use non est for identity negation".to_owned()),
        "closure_body_start" => {
            return Some("add : for an expression body or { ... } for a block body".to_owned());
        }
        "ad_ascii_route" => {
            return Some("write the route as an ASCII literal after ad".to_owned());
        }
        "json_quoted_key" => return Some("quote JSON object keys".to_owned()),
        "json_string_key" => {
            return Some("start the JSON key with a string literal".to_owned());
        }
        "field_value_separator" => {
            return Some("use = between field name and value".to_owned());
        }
        "call_type_args_start" => {
            return Some("start call-site type arguments with <".to_owned());
        }
        "gradient_empty_selector_list" => {
            return Some(
                "name the primal call arguments whose adjoints you want, e.g. loss(x, y) ∇ [x]"
                    .to_owned(),
            );
        }
        _ => {}
    }
    expected_help_fallback(args)
}

/// Treat `expected` as a ready-to-display grammar description, not a token to quote or resolve.
///
/// Absence returns `None`; an empty supplied description is still interpolated.
fn expected_help_fallback(args: &[DiagnosticArg]) -> Option<String> {
    let expected = arg_value(args, "expected")?;
    Some(format!("provide {expected} in this grammar position"))
}

// UNEXPECTED TOKENS

/// Render recognized unexpected-token issues, including JSON and removed-surface refusals.
///
/// The issue selects the text; removed allocator/inheritance forms additionally need `keyword`.
/// Missing required facts or unknown issues return `None`, with no generic token description.
fn unexpected_message(args: &[DiagnosticArg]) -> Option<String> {
    let issue = arg_value(args, "issue")?;
    match issue {
        "json_unknown_identifier_value" => {
            Some("JSON identifiers are not valid JSON values".to_owned())
        }
        "json_faber_keyword_value" => Some("Faber keywords are not valid JSON values".to_owned()),
        "expected_json_value" => Some("expected JSON value".to_owned()),
        "json_integer_underflow" => Some("JSON integer literal underflows int".to_owned()),
        "expected_json_number_after_minus" => Some("expected number after '-' in JSON".to_owned()),
        "conversio_assign_requires_concrete_type" => Some(
            "conversion-directed assignment '↤' requires a concrete destination type".to_owned(),
        ),
        "conversio_assign_await_unsupported" => {
            Some("'↤' is not supported on awaited bindings".to_owned())
        }
        "allocator_surface_removed" => quote_arg(args, "keyword")
            .map(|keyword| format!("{keyword} was removed; allocation is not a language surface")),
        "inheritance_removed" => quote_arg(args, "keyword").map(|keyword| {
            format!("{keyword} was removed; class inheritance is not a language surface")
        }),
        "nexum_removed" => Some(
            "'nexum' was removed; change notification is a library pattern over 'ad'".to_owned(),
        ),
        "construction_spread_removed" => {
            Some("'spread' is not valid in a construction literal".to_owned())
        }
        "construction_source_repeated" => {
            Some("a construction literal takes exactly one 'ex' source".to_owned())
        }
        _ => None,
    }
}

/// Suggest repairs for recognized unexpected-token issues without changing parser state.
///
/// Removed allocator advice requires `keyword`; missing facts and unknown issues return `None`.
/// These are recommendations for existing refusals, not additional acceptance checks.
fn unexpected_help(args: &[DiagnosticArg]) -> Option<String> {
    let issue = arg_value(args, "issue")?;
    match issue {
        "json_unknown_identifier_value" | "json_faber_keyword_value" => {
            Some("use true, false, null, a string, a number, an object, or an array".to_owned())
        }
        "expected_json_value" => Some("provide a JSON value".to_owned()),
        "json_integer_underflow" => Some("use an int value within range".to_owned()),
        "expected_json_number_after_minus" => Some("put a number after '-' in JSON".to_owned()),
        "conversio_assign_requires_concrete_type" => {
            Some("write a concrete type for the binding, e.g. 'let int x ↤ value'".to_owned())
        }
        "conversio_assign_await_unsupported" => {
            Some("keep '←' for ordinary bindings; awaited bindings use 'let' / 'mut' with '↢'".to_owned())
        }
        "allocator_surface_removed" => quote_arg(args, "keyword").map(|keyword| {
            format!(
                "delete the {keyword} wrapper or modifier; allocation is managed by the target runtime"
            )
        }),
        "inheritance_removed" => Some(
            "inheritance was removed; use a contract (`implements`) or composition".to_owned(),
        ),
        "nexum_removed" => {
            Some("delete 'nexum' and declare an ordinary field: '<type> <name>'".to_owned())
        }
        "construction_spread_removed" => Some(
            "name each field; copy-with-changes is 'class { field = value } from source'".to_owned(),
        ),
        "construction_source_repeated" => Some(
            "copy from one value; set the other changes as braced fields".to_owned(),
        ),
        _ => None,
    }
}

// ANNOTATIONS

/// Render annotation issues using the producer's annotation, context, or removed lane name.
///
/// Each recognized arm requires only its displayed facts; unknown issues or missing required
/// facts return `None`. Reader-locale validity has already been decided by the parser.
fn invalid_annotation_message(args: &[DiagnosticArg]) -> Option<String> {
    let issue = arg_value(args, "issue")?;
    match issue {
        "invalid_modifier" => {
            let annotation = arg_value(args, "annotation")?;
            Some(format!("invalid @ {annotation} modifier"))
        }
        "empty_radix_typus_domain" => {
            Some("@ radix type domain requires at least one allowed type".to_owned())
        }
        "expected_annotation_ident" => {
            let context = arg_value(args, "context")?;
            Some(format!("expected {context}"))
        }
        "unexpected_annotation_token" => {
            let context = arg_value(args, "context")?;
            Some(format!("unexpected token after {context}"))
        }
        "nucleum_lane_removed" => {
            let name = arg_value(args, "name")?;
            Some(format!(
                "the @ kernel lane binding '{name}' was removed; a kernel never names its lane"
            ))
        }
        "nucleum_fragment_mode_retired" => {
            let keyword = arg_value(args, "keyword")?;
            Some(format!(
                "the kernel {keyword} mode and annotation forms are retired"
            ))
        }
        "wrong_locale_annotation" => {
            let annotation = arg_value(args, "annotation")?;
            Some(format!(
                "annotation `@ {annotation}` is not declared on this reader surface"
            ))
        }
        _ => None,
    }
}

/// Suggest repairs for known annotation issues without loading an annotation schema.
///
/// Required `annotation` or `expected` spellings come from the producer; absent facts return
/// `None`. Message and help arms require different facts and must be queried independently.
fn invalid_annotation_help(args: &[DiagnosticArg]) -> Option<String> {
    let issue = arg_value(args, "issue")?;
    match issue {
        "invalid_modifier" => {
            let annotation = arg_value(args, "annotation")?;
            Some(format!("use a supported @ {annotation} modifier"))
        }
        "empty_radix_typus_domain" => Some("list at least one allowed type after in".to_owned()),
        "expected_annotation_ident" => {
            let expected = quote_arg(args, "expected")?;
            Some(format!("add {expected} in this annotation position"))
        }
        "unexpected_annotation_token" => Some("remove the trailing annotation token".to_owned()),
        "nucleum_lane_removed" => Some(
            "bind the iteration coordinate with `at` on a `thread` loop: `for from t at [i] thread lane let v`"
                .to_owned(),
        ),
        "nucleum_fragment_mode_retired" => Some(
            "use `kernel` for a dispatchable entry or `fn` for a shared helper".to_owned(),
        ),
        "wrong_locale_annotation" => {
            let expected = quote_arg(args, "expected")?;
            Some(format!("use `@ {expected}` for this file's reader locale"))
        }
        _ => None,
    }
}

// TYPES

/// Explain recognized type-spelling, sugar, range, and value-in-type-position issues.
///
/// Displayed spellings come from named arguments, not a type table or interner. Missing
/// required facts and unrecognized issues leave the message absent.
fn invalid_type_message(args: &[DiagnosticArg]) -> Option<String> {
    let issue = arg_value(args, "issue")?;
    match issue {
        "expected_type_name" => Some("expected type name".to_owned()),
        "wrong_locale_type" => {
            let ty = arg_value(args, "type")?;
            Some(format!(
                "type `{ty}` is not declared on this reader surface"
            ))
        }
        "null_value_in_type_position" => {
            let value = arg_value(args, "value")?;
            Some(format!("`{value}` is the null value, not a type"))
        }
        "est_value_literal_names_equality" => {
            let value = arg_value(args, "value")?;
            Some(format!("`est` tests types; `{value}` is a value"))
        }
        "lista_sugar_bracket_form" => Some("list sugar has no bracket form".to_owned()),
        "matrix_sugar_missing_shape" => {
            Some("matrix sugar requires a two-dimensional bracket shape".to_owned())
        }
        "lista_sugar_angle_bracket_form" => Some("list sugar is bare l+width only".to_owned()),
        "vector_sugar_angle_bracket_form" => Some("vector sugar uses bracket width".to_owned()),
        "type_sugar_angle_bracket_form" => {
            let sugar = arg_value(args, "sugar")?;
            Some(format!("{sugar} sugar uses bracket Figura"))
        }
        "numeric_wrapper_retired" => {
            let form = arg_value(args, "form")?;
            Some(format!("`{form}` is a retired numeric type spelling"))
        }
        "range_bound_required" => Some("a range needs both ends".to_owned()),
        "nullable_type_suffix_retired" => {
            Some("postfix `?` is not a nullable type form".to_owned())
        }
        "param_float_arity" => {
            let count = arg_value(args, "count")?;
            Some(format!(
                "parameterized float requires 2 or 3 extents (`[E, M]` or `[S, E, M]`), got {count}"
            ))
        }
        "param_decimal_arity" => {
            let count = arg_value(args, "count")?;
            Some(format!(
                "parameterized decimal requires 1 or 2 extents (`[S]` or `[W, S]`), got {count}"
            ))
        }
        "complex_sugar_bracket_form" => {
            Some("complex width sugar does not take bracketed extents".to_owned())
        }
        _ => None,
    }
}

/// Recommend repairs for recognized type issues using producer-supplied spellings.
///
/// The wrong-locale case has generic advice when `expected` is absent. Other interpolating
/// cases require their facts; unknown issues return `None` rather than a guessed type spelling.
fn invalid_type_help(args: &[DiagnosticArg]) -> Option<String> {
    let issue = arg_value(args, "issue")?;
    match issue {
        "expected_type_name" => {
            Some("start the type with an identifier, _, or function type".to_owned())
        }
        "wrong_locale_type" => Some(match arg_value(args, "expected") {
            Some(expected) => {
                format!("use the type spelling declared by this reader locale: `{expected}`")
            }
            None => "use the type spelling declared by this reader locale".to_owned(),
        }),
        "null_value_in_type_position" => {
            let ty = arg_value(args, "type")?;
            Some(format!(
                "the null type is `{ty}`; write `{ty}` where a type is required"
            ))
        }
        "est_value_literal_names_equality" => {
            let ty = arg_value(args, "type")?;
            Some(format!(
                "compare values with the equality family: `≡` (strict), `≅` (promoted-exact), `≈` (fuzzy); to test for the null type, write `x est {ty}`"
            ))
        }
        "lista_sugar_bracket_form" => Some("use tensor sugar for shaped buffers".to_owned()),
        "matrix_sugar_missing_shape" => Some("write matrix sugar as mf32[4, 4]".to_owned()),
        "lista_sugar_angle_bracket_form" => Some("use list<...> for angle-bracket form".to_owned()),
        "vector_sugar_angle_bracket_form" => {
            Some("write the width with vector sugar brackets".to_owned())
        }
        "type_sugar_angle_bracket_form" => {
            let sugar = arg_value(args, "sugar")?;
            Some(format!("write the shape with {sugar} width sugar brackets"))
        }
        "numeric_wrapper_retired" => {
            let form = arg_value(args, "form")?;
            let bare = arg_value(args, "bare")?;
            Some(format!(
                "write `{bare}`, not `{form}`; a width marker is its own type"
            ))
        }
        "range_bound_required" => Some(
            "write both ends, such as 0 ‥ 8 or 0 … 7, with ∞ or -∞ for no bound on a side"
                .to_owned(),
        ),
        "nullable_type_suffix_retired" => {
            let replacement = arg_value(args, "replacement")?;
            Some(format!("write `{replacement}` for a nullable type"))
        }
        "param_float_arity" => Some(
            "write `float[E, M]` for a signed float or `float[S, E, M]` with sign bits `S` in `0..=1`"
                .to_owned(),
        ),
        "param_decimal_arity" => Some(
            "write `decimal[S]` for a 64-bit decimal or `decimal[W, S]` with carrier width `W` in `2..=64`"
                .to_owned(),
        ),
        "complex_sugar_bracket_form" => {
            Some("write `tensor<cf32, [N]>` or `cf32` without trailing brackets".to_owned())
        }
        _ => None,
    }
}

// EXPRESSIONS

/// Explain recognized expression-form refusals without inspecting or lowering an expression.
///
/// Most cases need only `issue`; the retired-null-value case also requires `replacement`.
/// Unknown issues or missing required facts return `None`.
fn invalid_expression_message(args: &[DiagnosticArg]) -> Option<String> {
    let issue = arg_value(args, "issue")?;
    match issue {
        "complex_call_constructor_retired" => {
            Some(format!("{} is retired", arg_value(args, "form")?))
        }
        "conversio_recovery_uses_vel" => Some("use ⊥ for a conversion default".to_owned()),
        "conversio_via_missing_hint" => Some("`via` needs a convert hint after it".to_owned()),
        "conversio_hint_type_argument" => Some("a convert hint is not a type argument".to_owned()),
        "conversio_hint_tail_argument" => {
            Some("a convert hint does not follow the target in angle brackets".to_owned())
        }
        "call_trailing_via_policy" => {
            Some("a call policy belongs inside angle brackets, not after the call".to_owned())
        }
        "conversio_before_binary_operator" => Some(
            "a conversion ends the expression, so an operator cannot follow it here".to_owned(),
        ),
        "conditional_nested" => {
            Some("a '✓ ✗' conditional cannot appear inside another '✓ ✗'".to_owned())
        }
        "format_spec_not_literal" => {
            Some("the '¶' format spec must be a string literal".to_owned())
        }
        "format_chained" => Some("'¶' does not chain".to_owned()),
        "copy_into_chain" => Some("'⇇' does not chain".to_owned()),
        "itera_source_sort_reduce_unbound" => {
            Some("a sort or reduce expression cannot be a loop source".to_owned())
        }
        "conditional_question_colon_removed" => {
            Some("'c ? a : b' was removed; write 'c ✓ a ✗ b'".to_owned())
        }
        "conditional_sic_removed" => {
            Some("'c sic a else b' was removed; write 'c ✓ a ✗ b'".to_owned())
        }
        "recovery_uses_exit_arrow" => {
            Some("'⇥' names an error type; use '⊥' for a default".to_owned())
        }
        "default_with_propagation" => Some(
            "an expression either propagates with '⇥' or defaults with '⊥', never both".to_owned(),
        ),
        "default_requires_failable" => {
            Some("'⊥' default follows a failable call or a conversion '↦ T' or '↤'".to_owned())
        }
        "wrong_locale_keyword" => {
            let keyword = arg_value(args, "keyword")?;
            Some(format!(
                "keyword `{keyword}` is not declared on this reader surface"
            ))
        }
        "expected_expression" => Some("expected expression".to_owned()),
        "expression_ad_block" => Some("expression-form ad must not have a block".to_owned()),
        "closure_block_body" => Some("closure block body must use 'fac'".to_owned()),
        "closure_fac_body_dum" => Some("closure fac body cannot use 'dum'".to_owned()),
        "retired_null_value_spelling" => {
            let replacement = arg_value(args, "replacement")?;
            Some(format!(
                "`none` is not the null value; the null value is `{replacement}`"
            ))
        }
        _ => None,
    }
}

/// Provide repair advice for known expression-form issues independently of their messages.
///
/// Compact closure bodies use `fac_body` when supplied and `fac { ... }` otherwise; the retired
/// null-value case requires `replacement`. Unknown issues leave help absent.
fn invalid_expression_help(args: &[DiagnosticArg]) -> Option<String> {
    let issue = arg_value(args, "issue")?;
    match issue {
        "complex_call_constructor_retired" => Some(format!("use {} instead", arg_value(args, "replacement")?)),
        "conversio_recovery_uses_vel" => Some("use ⊥; vel is nullish coalescing only".to_owned()),
        "conversio_via_missing_hint" => Some(
            "name the hint right after via, as in `x ↦ u32 via hex`; the hints are hex, bin, oct, be, le, and code".to_owned(),
        ),
        "conversio_hint_type_argument" => Some(
            "write the hint as a via clause after the target: `u32 via le`, `ascii<size 8> via hex`, `char via code`".to_owned(),
        ),
        "conversio_hint_tail_argument" => Some(
            "write the hint as a via clause after the target: `octeti<16> via le`".to_owned(),
        ),
        "call_trailing_via_policy" => Some(
            "write the policy inside angle brackets before the arguments, for example `f<via sum>(x)`"
                .to_owned(),
        ),
        "conversio_before_binary_operator" => Some(
            "wrap the conversion and apply the operator to its result: `(x ↦ float) / 1.0e9`"
                .to_owned(),
        ),
        "conditional_nested" => {
            Some("use 'if'/'elif', 'match', or a function that 'return's each case".to_owned())
        }
        "format_spec_not_literal" => Some(
            "write the spec in quotes, like 'x ¶ \".2\"'; a computed spec is not allowed"
                .to_owned(),
        ),
        "format_chained" => Some("format once; parenthesize to format a formatted text".to_owned()),
        "copy_into_chain" => {
            Some("write one 'target ⇇ value' per statement; '⇇' has no result to chain".to_owned())
        }
        "itera_source_sort_reduce_unbound" => Some(
            "bind it to a name first, then loop over the name: `let list<int> ys ← sort via asc from xs`, then `for from ys const x`"
                .to_owned(),
        ),
        "recovery_uses_exit_arrow" => {
            Some("write '↦ T ⊥ value' (or '↤ … ⊥ value'); '⇥' never takes a value".to_owned())
        }
        "default_with_propagation" => {
            Some("keep the '⊥' default, or drop it and let the error propagate".to_owned())
        }
        "default_requires_failable" => Some(
            "put '⊥' right after the call or conversion it defaults; use 'trap' to inspect the error"
                .to_owned(),
        ),
        "wrong_locale_keyword" => {
            let expected = quote_arg(args, "expected")?;
            Some(format!(
                "use `{expected}` for this file's reader locale"
            ))
        }
        "expected_expression" => Some("provide a valid expression in this position".to_owned()),
        "expression_ad_block" => Some("use ad 'route' (opener) ↦ T without a block".to_owned()),
        "closure_block_body" => {
            let fac_body = arg_value(args, "fac_body").unwrap_or("fac { ... }");
            Some(format!(
                "write the compact closure body after ∴ as {fac_body}"
            ))
        }
        "closure_fac_body_dum" => Some("remove dum from closure fac bodies".to_owned()),
        "retired_null_value_spelling" => {
            let replacement = arg_value(args, "replacement")?;
            Some(format!(
                "write `{replacement}` for the null value; `none` names only the null type"
            ))
        }
        _ => None,
    }
}

// IMPORTS

/// Describe recognized import-record, visibility, name-inference, and target-binding issues.
///
/// The parser supplies displayed field/path/target facts. Missing required facts or unknown
/// issues return `None`; this helper does not resolve imports or query target availability.
fn invalid_import_message(args: &[DiagnosticArg]) -> Option<String> {
    let issue = arg_value(args, "issue")?;
    match issue {
        "unknown_import_field" => Some("unknown import field".to_owned()),
        "wrong_locale_import_field" => {
            let field = arg_value(args, "field")?;
            Some(format!(
                "import field `{field}` is not declared on this reader surface"
            ))
        }
        "duplicate_import_field" => {
            let field = arg_value(args, "field")?;
            Some(format!("duplicate import field `{field}`"))
        }
        "missing_import_source" => Some("import record requires an ex source".to_owned()),
        "mixed_wildcard_and_named_import" => {
            Some("wildcard import cannot also name a binding".to_owned())
        }
        "invalid_import_visibility" => Some("invalid import visibility".to_owned()),
        "import_privata_removed" => {
            Some("`private` on imports was removed; imports do not re-export by default".to_owned())
        }
        "import_name_inference_failed" => {
            let path = arg_value(args, "path")?;
            Some(format!("could not infer import name from {path}"))
        }
        "import_target_unknown" => {
            let target = arg_value(args, "target")?;
            Some(format!("`{target}` is not a target name"))
        }
        "import_target_binding_required" => Some(
            "a target import names its binding; none is inferred from the specifier".to_owned(),
        ),
        _ => None,
    }
}

/// Recommend import repairs, requiring only the facts used by the selected issue's help.
///
/// An unknown target uses `suggestion` when supplied and generic target-list advice otherwise.
/// Missing other required facts or unknown issues return `None`; no import or target is loaded.
fn invalid_import_help(args: &[DiagnosticArg]) -> Option<String> {
    let issue = arg_value(args, "issue")?;
    match issue {
        "unknown_import_field" => Some("use from, visibility, name, as, or all".to_owned()),
        "wrong_locale_import_field" => {
            let expected = arg_value(args, "expected")?;
            Some(format!("use `{expected}` for this file's reader locale"))
        }
        "duplicate_import_field" => {
            Some("each import field may appear once; remove the repeated field".to_owned())
        }
        "missing_import_source" => Some("add ex = \"path\" to the import record".to_owned()),
        "mixed_wildcard_and_named_import" => {
            Some("use all by itself, or use name/as for a named import".to_owned())
        }
        "invalid_import_visibility" => Some("use public".to_owned()),
        "import_privata_removed" => Some("drop the marker, or use public to re-export".to_owned()),
        "import_name_inference_failed" => {
            let path = arg_value(args, "path")?;
            Some(format!("spell name or an explicit alias for {path}"))
        }
        "import_target_unknown" => match arg_value(args, "suggestion") {
            Some(suggestion) => Some(format!("did you mean `{suggestion}`?")),
            None => Some("write a target name from `faber targets`".to_owned()),
        },
        "import_target_binding_required" => Some(
            "write a binding name after the specifier, e.g. `import python \"math\" m`".to_owned(),
        ),
        _ => None,
    }
}
