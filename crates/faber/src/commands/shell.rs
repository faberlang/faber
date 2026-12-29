//! Script-runner entry point shared by `faber shell` and the `fsh` multi-call symlink.
//!
//! `faber shell` and `fsh` execute Faber scripts and inline snippets on the Cranelift JIT with
//! Python-style argument termination, clean stderr (no engine or device-receipt banners), and
//! locale-aware `-c` statement wrapping.
//!
//! Grammar:
//! ```text
//! fsh [OPTIONS] <SCRIPT> [ARGS...]
//! fsh [OPTIONS] -c <STMTS|-> [ARGS...]
//! fsh [OPTIONS] -e <PROGRAM|-> [ARGS...]
//! fsh [OPTIONS] - [ARGS...]
//! ```
//!
//! Pre-source options stop at the first source selector (`<SCRIPT>`, `-c <VALUE>`, `-e <VALUE>`,
//! `-`, or `--`); every subsequent token passes verbatim to `norma:process.argv()` without
//! requiring `--`. Bare `fsh` / `faber shell` with piped stdin reads and executes raw stdin.

use clap::ValueEnum;
use faber_cli::exit_status;
use faber_cli::package::{self, DeviceChoice};
use radix::module::diagnostics::Diagnostic;
use radix::module::lexer::KeywordId;
use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};

/// What `faber shell` / `fsh` was asked to do once pre-source options are parsed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ShellAction {
    /// Print shell usage to stdout and exit 0.
    Help,
    /// Print the binary version line to stdout and exit 0.
    Version,
    /// Execute a file, inline snippet, or stdin source.
    Execute(ShellRequest),
}

/// Validated execution request produced by [`parse_shell_args`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ShellRequest {
    /// Where the Faber source comes from and whether `-c` wraps it in the locale entry keyword.
    pub source: ShellSource,
    /// Explicit reader locale override (`-l` / `--locale`), or `None` for frontmatter/`en` default.
    pub locale: Option<String>,
    /// Explicit library-home override (`--library-home`).
    pub library_home: Option<PathBuf>,
    /// Explicit device override (`--device`), or `None` to default to `cpu`.
    pub device: Option<DeviceChoice>,
    /// Verbatim arguments forwarded to `norma:process.argv()`.
    pub args: Vec<String>,
}

/// Source selector for `faber shell` / `fsh`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ShellSource {
    /// Execute a script file on disk (`.fab` or extensionless).
    File(PathBuf),
    /// Wrap inline statements in the resolved locale's entry keyword (`-c <STMTS>`).
    InlineWrap(String),
    /// Read stdin and wrap statements in the resolved locale's entry keyword (`-c -`).
    StdinWrap,
    /// Execute inline text verbatim as a full Faber program (`-e <PROGRAM>`).
    InlineRaw(String),
    /// Read stdin and execute verbatim as a full Faber program (`-e -` or `-`).
    StdinRaw,
    /// No source selector supplied: execute raw stdin if piped, otherwise report usage.
    ImplicitStdinOrInteractive,
}

/// Whether the selected invocation's `argv[0]` invokes the `fsh` multi-call entry point.
pub(crate) fn invoked_as_fsh() -> bool {
    super::invocation_args()
        .first()
        .is_some_and(|arg0| is_fsh_program_name(arg0))
}

/// Match `fsh` (including directory prefixes and `.exe`) by file stem.
pub(crate) fn is_fsh_program_name(arg0: &OsStr) -> bool {
    Path::new(arg0)
        .file_stem()
        .and_then(OsStr::to_str)
        .is_some_and(|stem| stem == "fsh")
}

/// Render concise usage text using the active invocation name (`fsh` or `faber shell`).
pub(crate) fn usage_text(program: &str) -> String {
    let locales = package::available_locales()
        .into_iter()
        .map(|id| format!("`{id}`"))
        .collect::<Vec<_>>()
        .join(", ");
    format!(
        "\
Run Faber scripts and inline snippets on the Cranelift JIT

Usage:
  {program} [OPTIONS] <SCRIPT> [ARGS...]
  {program} [OPTIONS] -c <STMTS|-> [ARGS...]
  {program} [OPTIONS] -e <PROGRAM|-> [ARGS...]
  {program} [OPTIONS] - [ARGS...]
  {program} [OPTIONS]                           Start interactive paste sandbox on a TTY (or run piped stdin)

Options:
  -c, --command <STMTS|->     Wrap statements in the locale entry point (`main`, `incipit`, ...) and run
  -e, --eval <PROGRAM|->      Execute a complete Faber program verbatim
  -l, --locale <LOCALE>       Reader locale override ({locales})
      --library-home <DIR>    Library home directory override
      --device <DEVICE>       Device selection for `@ kernel` programs (`cpu` [default], `metal`, `cuda`, `amd`)
  -h, --help                  Print help
  -V, --version               Print version

Arguments after <SCRIPT>, `-c <VALUE>`, `-e <VALUE>`, or `-` pass verbatim to `norma:process.argv()`."
    )
}

/// Render the version line using the active invocation name (`fsh` or `faber shell`).
pub(crate) fn version_text(program: &str) -> String {
    format!("{program} {}", super::version::runtime_display_version())
}

/// Parse pre-source options with Python-style positional termination.
///
/// Every token after the first source selector (`<SCRIPT>`, `-c <VALUE>`, `-e <VALUE>`, `-`, or
/// `-- <SCRIPT>`) is returned verbatim in `ShellRequest::args`.
///
/// # Errors
///
/// Returns a human-readable usage error when a pre-source option is unknown, missing its value,
/// or carries an invalid value.
pub(crate) fn parse_shell_args(raw: &[OsString]) -> Result<ShellAction, String> {
    let mut locale: Option<String> = None;
    let mut library_home: Option<PathBuf> = None;
    let mut device: Option<DeviceChoice> = None;
    let mut index = 0;

    while index < raw.len() {
        let arg = &raw[index];
        let Some(text) = arg.to_str() else {
            return Ok(ShellAction::Execute(ShellRequest {
                source: ShellSource::File(PathBuf::from(arg)),
                locale,
                library_home,
                device,
                args: remaining_args(&raw[index + 1..]),
            }));
        };

        match text {
            "-h" | "--help" => return Ok(ShellAction::Help),
            "-V" | "--version" => return Ok(ShellAction::Version),
            "-l" | "--locale" => {
                let value = next_utf8_value(raw, index, text)?;
                locale = Some(value);
                index += 2;
            }
            "--library-home" => {
                let value = raw
                    .get(index + 1)
                    .ok_or_else(|| format!("option `{text}` requires a directory path"))?;
                library_home = Some(PathBuf::from(value));
                index += 2;
            }
            "--device" => {
                let value = next_utf8_value(raw, index, text)?;
                device = Some(parse_device_choice(&value)?);
                index += 2;
            }
            "-c" | "--command" => {
                let value = next_utf8_value(raw, index, text)?;
                let source = if value == "-" {
                    ShellSource::StdinWrap
                } else {
                    ShellSource::InlineWrap(value)
                };
                return Ok(ShellAction::Execute(ShellRequest {
                    source,
                    locale,
                    library_home,
                    device,
                    args: remaining_args(&raw[index + 2..]),
                }));
            }
            "-e" | "--eval" => {
                let value = next_utf8_value(raw, index, text)?;
                let source = if value == "-" {
                    ShellSource::StdinRaw
                } else {
                    ShellSource::InlineRaw(value)
                };
                return Ok(ShellAction::Execute(ShellRequest {
                    source,
                    locale,
                    library_home,
                    device,
                    args: remaining_args(&raw[index + 2..]),
                }));
            }
            "--" => {
                let target = raw
                    .get(index + 1)
                    .ok_or_else(|| "expected a script path after `--`".to_owned())?;
                let source = if target == "-" {
                    ShellSource::StdinRaw
                } else {
                    ShellSource::File(PathBuf::from(target))
                };
                return Ok(ShellAction::Execute(ShellRequest {
                    source,
                    locale,
                    library_home,
                    device,
                    args: remaining_args(&raw[index + 2..]),
                }));
            }
            "-" => {
                return Ok(ShellAction::Execute(ShellRequest {
                    source: ShellSource::StdinRaw,
                    locale,
                    library_home,
                    device,
                    args: remaining_args(&raw[index + 1..]),
                }));
            }
            _ => {
                if let Some(value) = text.strip_prefix("--locale=") {
                    locale = Some(value.to_owned());
                    index += 1;
                } else if let Some(value) = text.strip_prefix("--library-home=") {
                    library_home = Some(PathBuf::from(value));
                    index += 1;
                } else if let Some(value) = text.strip_prefix("--device=") {
                    device = Some(parse_device_choice(value)?);
                    index += 1;
                } else if let Some(value) = text.strip_prefix("--command=") {
                    let source = if value == "-" {
                        ShellSource::StdinWrap
                    } else {
                        ShellSource::InlineWrap(value.to_owned())
                    };
                    return Ok(ShellAction::Execute(ShellRequest {
                        source,
                        locale,
                        library_home,
                        device,
                        args: remaining_args(&raw[index + 1..]),
                    }));
                } else if let Some(value) = text.strip_prefix("--eval=") {
                    let source = if value == "-" {
                        ShellSource::StdinRaw
                    } else {
                        ShellSource::InlineRaw(value.to_owned())
                    };
                    return Ok(ShellAction::Execute(ShellRequest {
                        source,
                        locale,
                        library_home,
                        device,
                        args: remaining_args(&raw[index + 1..]),
                    }));
                } else if text.starts_with('-') {
                    return Err(format!(
                        "unknown option `{text}`; pass script options after the script path"
                    ));
                } else {
                    return Ok(ShellAction::Execute(ShellRequest {
                        source: ShellSource::File(PathBuf::from(arg)),
                        locale,
                        library_home,
                        device,
                        args: remaining_args(&raw[index + 1..]),
                    }));
                }
            }
        }
    }

    Ok(ShellAction::Execute(ShellRequest {
        source: ShellSource::ImplicitStdinOrInteractive,
        locale,
        library_home,
        device,
        args: Vec::new(),
    }))
}

fn next_utf8_value(raw: &[OsString], index: usize, flag: &str) -> Result<String, String> {
    let value = raw
        .get(index + 1)
        .ok_or_else(|| format!("option `{flag}` requires a value"))?;
    value
        .to_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("option `{flag}` value must be valid UTF-8"))
}

fn parse_device_choice(raw: &str) -> Result<DeviceChoice, String> {
    DeviceChoice::from_str(raw, false).map_err(|_| {
        format!(
            "invalid value `{raw}` for `--device` (expected cpu, metal, cuda, amd, or interpreter)"
        )
    })
}

fn remaining_args(slice: &[OsString]) -> Vec<String> {
    slice
        .iter()
        .map(|arg| arg.to_string_lossy().into_owned())
        .collect()
}

/// `(text, ending)` pairs. `ending` is the original `\n` or `\r\n` terminator, or empty on a
/// final line that has none. `str::lines` drops those bytes; rejoining with `\n` would rewrite
/// guillemet payload.
fn source_lines_with_endings(code: &str) -> Vec<(&str, &str)> {
    let bytes = code.as_bytes();
    let mut lines = Vec::new();
    let mut start = 0;
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'\n' {
            let ending_start = if index > start && bytes[index - 1] == b'\r' {
                index - 1
            } else {
                index
            };
            lines.push((&code[start..ending_start], &code[ending_start..=index]));
            start = index + 1;
        }
        index += 1;
    }
    if start < bytes.len() {
        lines.push((&code[start..], ""));
    }
    lines
}

fn join_retained_lines(lines: &[(&str, &str)]) -> String {
    let mut out = String::new();
    for (text, ending) in lines {
        out.push_str(text);
        out.push_str(ending);
    }
    out
}

/// Split top-level imports using parser declaration spans, preserving the other source bytes.
/// Whole import-only lines retain their indentation, trailing comment and original line ending.
/// If lexing fails, retain the previous line-based recovery so diagnostics still see the input.
fn split_top_level_imports(
    code: &str,
    import_keyword: &str,
    pack: &radix::module::locale::LocalePack,
) -> (String, String) {
    let parsed =
        radix::module::parser::parse(radix::module::lexer::lex_with_locale_pack(code, pack));
    if let Some(program) = parsed.program.as_ref() {
        let mut imports = String::new();
        let mut body = String::new();
        let mut cursor = 0;
        for stmt in &program.statements {
            let radix::module::syntax::StmtKind::Import(decl) = &stmt.kind else {
                continue;
            };
            let mut start = decl.span.start as usize;
            let mut end = decl.span.end as usize;
            let line_start = code[..start].rfind('\n').map_or(0, |i| i + 1);
            let standalone_prefix =
                line_start >= cursor && code[line_start..start].trim().is_empty();
            if standalone_prefix {
                start = line_start;
            }
            let line_end = code[end..].find('\n').map_or(code.len(), |i| end + i + 1);
            let suffix = code[end..line_end].trim();
            if standalone_prefix && (suffix.is_empty() || suffix.starts_with('#')) {
                end = line_end;
            }
            body.push_str(&code[cursor..start]);
            if !imports.is_empty() && !imports.ends_with('\n') {
                imports.push('\n');
            }
            imports.push_str(&code[start..end]);
            cursor = end;
        }
        body.push_str(&code[cursor..]);
        return (imports, body);
    }
    split_top_level_imports_recovering(code, import_keyword)
}

/// Line-based recovery used when parsing fails, so diagnostics still see the input.
///
/// Returns `(imports, body)`: the import lines to place at module level and the statements to
/// wrap in the entry block. The scan mirrors the interactive sandbox's top-level scan:
/// `"` string literals and `'` ASCII literals handle `\` escapes and recover at the newline,
/// and `#` comments out the rest of its line, so brace depth plus the locale's import keyword
/// as the first word of a depth-zero line identifies an import declaration. Its required path
/// (or record opening brace) and braced tails (selective members, record fields) keep
/// following lines together until their braces close.
///
/// Unlike the sandbox classifier — where a missed declaration only flips wrap versus raw — a
/// hoisted line is moved text, so literal state is carried across lines here. A `«…»` block
/// spans lines, its payload is raw text, and an interior line that starts with the import
/// keyword must stay in the body. A backtick template also spans lines; `\` escapes the next
/// character, including a delimiter, and braces, comments, quotes, and import-shaped lines
/// inside it stay in the body. A `«` or `` ` `` inside a `"…"` or `'…'` literal is an ordinary
/// character. Each retained span keeps the line ending it had in `code`.
fn split_top_level_imports_recovering(code: &str, import_keyword: &str) -> (String, String) {
    let mut imports: Vec<(&str, &str)> = Vec::new();
    let mut body: Vec<(&str, &str)> = Vec::new();
    let mut depth: usize = 0;
    let mut guillemets: usize = 0;
    let mut in_backtick = false;
    let mut in_import = false;
    let mut import_needs_path = false;

    for (line, ending) in source_lines_with_endings(code) {
        let trimmed = line.trim_start();
        if depth == 0 && guillemets == 0 && !in_backtick && !import_needs_path {
            in_import = !trimmed.starts_with('#')
                && super::shell_interactive::first_identifier_word(trimmed)
                    .is_some_and(|word| word == import_keyword);
            import_needs_path = in_import;
        }
        if in_import {
            imports.push((line, ending));
        } else {
            body.push((line, ending));
        }

        let mut quote: Option<char> = None;
        let mut escaped = false;
        for ch in trimmed.chars() {
            if guillemets > 0 {
                // Guillemet payload is backslash-raw: only nesting matters here.
                match ch {
                    '«' => guillemets += 1,
                    '»' => guillemets = guillemets.saturating_sub(1),
                    _ => {}
                }
            } else if in_backtick {
                // Same shallow skip as the backtick scanner: `\` escapes one character,
                // including the closing delimiter. A trailing `\` escapes the newline, so
                // the flag does not carry onto the next physical line.
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '`' {
                    in_backtick = false;
                }
            } else if let Some(delim) = quote {
                if ch == '\r' {
                    quote = None;
                    escaped = false;
                } else if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == delim {
                    quote = None;
                }
            } else {
                match ch {
                    '"' | '\'' => {
                        quote = Some(ch);
                        if ch == '"' && in_import {
                            import_needs_path = false;
                        }
                    }
                    '`' => in_backtick = true,
                    '«' => guillemets += 1,
                    '#' => break,
                    '{' => {
                        depth += 1;
                        if in_import {
                            import_needs_path = false;
                        }
                    }
                    '}' => depth = depth.saturating_sub(1),
                    _ => {}
                }
            }
        }
    }

    (join_retained_lines(&imports), join_retained_lines(&body))
}

/// Wrap `-c` statements in the resolved locale pack's entry-point keyword (`main`, `incipit`,
/// `入口`, `بداية`, `bắt_đầu`, ...).
///
/// Import declarations are module items collected and resolved at package level, never
/// executable statements: inside the wrapped entry block they reach HIR lowering as an
/// unhandled statement kind (`E0770`). Top-level imports are therefore hoisted above the
/// synthesized entry block so the wrapped source has exactly the shape of a `.fab` file whose
/// imports precede `main`, and `-c` resolves them like `faber run` does.
///
/// # Errors
///
/// Returns the embedded locale-pack load diagnostic if `locale` is unknown or cannot be decoded.
pub(crate) fn wrap_inline_statements(
    code: &str,
    locale: Option<&str>,
) -> Result<String, Box<Diagnostic>> {
    let locale_id = locale.map_or(package::DEFAULT_CODE_LOCALE, str::trim);
    let pack = package::embedded_conversion_locale_pack(locale_id)?;
    let entry_keyword = pack
        .keywords
        .get("incipit")
        .map_or("incipit", |binding| binding.canonical.as_str());
    // The import keyword is looked up by its typed registry identity, not a raw Latin
    // literal: the Seam 2 literal ratchet counts occurrences. The fallback is the
    // product-default spelling.
    let import_keyword = pack
        .keywords
        .get(KeywordId::Importa.canonical_key())
        .map_or("import", |binding| binding.canonical.as_str());
    let (imports, body) = split_top_level_imports(code, import_keyword, &pack);
    if imports.is_empty() {
        return Ok(format!("{entry_keyword} {{\n{code}\n}}\n"));
    }
    // Retained spans already carry their original terminators. The synthesized breaks stay LF,
    // matching the no-import fast path, and are omitted when that span already ends in a newline.
    let import_break = if imports.ends_with('\n') { "" } else { "\n" };
    let body_break = if body.ends_with('\n') { "" } else { "\n" };
    Ok(format!(
        "{imports}{import_break}{entry_keyword} {{\n{body}{body_break}}}\n"
    ))
}

/// Entry point for both `faber shell <args...>` and direct `fsh <args...>` invocation.
pub(super) fn cmd_shell_from_raw(program: &str, raw: &[OsString]) {
    let request = match parse_shell_args(raw) {
        Ok(ShellAction::Help) => {
            println!("{}", usage_text(program));
            return;
        }
        Ok(ShellAction::Version) => {
            println!("{}", version_text(program));
            return;
        }
        Ok(ShellAction::Execute(request)) => request,
        Err(message) => {
            eprintln!("error: {message}");
            exit_status::exit_usage();
        }
    };
    execute_shell(program, request);
}

#[cfg(not(feature = "run"))]
fn execute_shell(_program: &str, _request: ShellRequest) {
    super::exit_runner_feature_unavailable("shell");
}

#[cfg(feature = "run")]
fn execute_shell(program: &str, request: ShellRequest) {
    use std::io::IsTerminal;

    if matches!(request.device, Some(DeviceChoice::Interpreter)) {
        eprintln!(
            "error: `{program}` executes on the Cranelift JIT; the MIR interpreter is no longer available"
        );
        exit_status::exit_usage();
    }

    let source = match request.source {
        ShellSource::ImplicitStdinOrInteractive => {
            if std::io::stdin().is_terminal() {
                #[cfg(feature = "mir-clif")]
                {
                    super::shell_interactive::run_interactive(program, &request);
                    return;
                }
                #[cfg(not(feature = "mir-clif"))]
                {
                    eprintln!(
                        "error: this faber build has no Cranelift JIT; rebuild with feature `mir-clif`"
                    );
                    exit_status::exit_unavailable();
                }
            }
            ShellSource::StdinRaw
        }
        other => other,
    };

    let source = match source {
        ShellSource::File(raw_path) => {
            let input_path = std::fs::canonicalize(&raw_path).unwrap_or_else(|error| {
                eprintln!(
                    "error: cannot resolve script path `{}`: {error}",
                    raw_path.display()
                );
                exit_status::exit_usage();
            });
            ShellSource::File(input_path)
        }
        other => other,
    };

    let probe = match &source {
        ShellSource::File(path) => Some(path.as_path()),
        _ => None,
    };
    faber_cli::library::configure_library_home(request.library_home.as_deref(), probe);
    super::configure_embedded_library_fallback_if_needed(true);

    #[cfg(feature = "mir-clif")]
    execute_shell_clif(
        program,
        source,
        request.locale.as_deref(),
        request.device,
        &request.args,
    );

    #[cfg(not(feature = "mir-clif"))]
    {
        let (_program, _source) = (program, source);
        eprintln!("error: this faber build has no Cranelift JIT; rebuild with feature `mir-clif`");
        exit_status::exit_unavailable();
    }
}

#[cfg(all(feature = "run", feature = "mir-clif"))]
fn execute_shell_clif(
    program: &str,
    source: ShellSource,
    locale: Option<&str>,
    device: Option<DeviceChoice>,
    args: &[String],
) {
    use radix::module::codegen::Target;
    use radix::program::mir::DeviceSelection;
    use radix::services::DiagnosticMode;
    use std::io::Read;

    let selection = device.map_or(DeviceSelection::Cpu, DeviceChoice::selection);
    let kernel = package::KernelPolicy {
        device_mode: crate::cli::DeviceMode::default().to_compiler(),
        safe: false,
        deterministic: false,
        providers: None,
    };
    let host_routing = package::HostRunRouting {
        package: false,
        no_package: false,
    };

    match source {
        ShellSource::File(input_path) => {
            if input_path.is_dir() {
                eprintln!(
                    "error: `{program}` expects a script file, not a directory (use `faber run` to run a package)"
                );
                exit_status::exit_usage();
            }
            if package::manifestless_file_is_ir_only(&input_path) {
                eprintln!(
                    "error: cannot run an IR-only file; S-expression IR input is not supported"
                );
                exit_status::exit_usage();
            }
            if package::manifestless_file_is_test_only(&input_path) {
                if let Ok(source_text) = std::fs::read_to_string(&input_path) {
                    super::refuse_test_only_source(&input_path.display().to_string(), &source_text);
                }
                exit_status::exit_usage();
            }
            let (config, diagnostics_locale_pack) =
                match package::config_with_locale(Target::MirClif, &input_path, locale, None) {
                    Ok(pair) => pair,
                    Err(diagnostic) => {
                        let status = exit_status::status_for_run_diagnostic(&diagnostic);
                        super::run::eprint_run_diagnostics(
                            std::slice::from_ref(diagnostic.as_ref()),
                            DiagnosticMode::Diagnostics,
                            None,
                            super::run::eprint_route_diagnostics,
                        );
                        std::process::exit(status);
                    }
                };
            let config = kernel.apply(config, Some(&input_path));
            faber_cli::engine_route::configure(diagnostics_locale_pack.clone());
            let rendering = package::FailureRendering {
                mode: DiagnosticMode::Diagnostics,
                pack: diagnostics_locale_pack.clone(),
            };
            let routing = package::KernelRouting {
                config: &config,
                selection,
                shape: package::mir::CpuDeviceShape::default(),
                package_prep: super::run::package_prep_reason(&input_path, locale),
                rendering: &rendering,
                stats: false,
            };
            let decline = package::run_default_engine_or_decline_with_script_path(
                &input_path,
                Some(&input_path),
                locale,
                None,
                kernel,
                host_routing,
                args,
                false,
                package::EngineBanner::Quiet,
                Some(&routing),
            );
            handle_shell_decline(decline, diagnostics_locale_pack.as_ref());
        }
        ShellSource::InlineWrap(code) => {
            let wrapped = wrap_or_exit(&code, locale);
            let effective_locale = locale.map_or(package::DEFAULT_CODE_LOCALE, str::trim);
            run_staged_shell_source(
                &wrapped,
                Path::new("<command>"),
                Some(effective_locale),
                selection,
                kernel,
                host_routing,
                args,
            );
        }
        ShellSource::StdinWrap => {
            let mut input = String::new();
            if let Err(err) = std::io::stdin().read_to_string(&mut input) {
                eprintln!("error: cannot read stdin: {err}");
                exit_status::exit_no_input();
            }
            let wrapped = wrap_or_exit(&input, locale);
            let effective_locale = locale.map_or(package::DEFAULT_CODE_LOCALE, str::trim);
            run_staged_shell_source(
                &wrapped,
                Path::new("<stdin>"),
                Some(effective_locale),
                selection,
                kernel,
                host_routing,
                args,
            );
        }
        ShellSource::InlineRaw(code) => {
            run_staged_shell_source(
                &code,
                Path::new("<command>"),
                locale,
                selection,
                kernel,
                host_routing,
                args,
            );
        }
        ShellSource::StdinRaw | ShellSource::ImplicitStdinOrInteractive => {
            let mut input = String::new();
            if let Err(err) = std::io::stdin().read_to_string(&mut input) {
                eprintln!("error: cannot read stdin: {err}");
                exit_status::exit_no_input();
            }
            run_staged_shell_source(
                &input,
                Path::new("<stdin>"),
                locale,
                selection,
                kernel,
                host_routing,
                args,
            );
        }
    }
}

#[cfg(all(feature = "run", feature = "mir-clif"))]
fn wrap_or_exit(code: &str, locale: Option<&str>) -> String {
    match wrap_inline_statements(code, locale) {
        Ok(wrapped) => wrapped,
        Err(diagnostic) => {
            let status = exit_status::status_for_run_diagnostic(&diagnostic);
            super::run::eprint_run_diagnostics(
                std::slice::from_ref(diagnostic.as_ref()),
                radix::services::DiagnosticMode::Diagnostics,
                None,
                super::run::eprint_route_diagnostics,
            );
            std::process::exit(status);
        }
    }
}

#[cfg(all(feature = "run", feature = "mir-clif"))]
fn stage_inline_source(source: &str) -> Result<(PathBuf, package::StagedScratch), std::io::Error> {
    // Always stage inline and stdin sources in a temporary directory (never writing to the
    // caller's working directory, which may be read-only); relative imports are anchored to CWD
    // via `Config::import_base_override`.
    let dir = tempfile::Builder::new().prefix("faber-shell-").tempdir()?;
    let path = dir.path().join("script.fab");
    std::fs::write(&path, source)?;
    Ok((path, package::StagedScratch::Dir(dir)))
}

#[cfg(all(feature = "run", feature = "mir-clif"))]
fn run_staged_shell_source(
    source: &str,
    display_path: &Path,
    locale: Option<&str>,
    selection: radix::program::mir::DeviceSelection,
    kernel: package::KernelPolicy,
    host_routing: package::HostRunRouting,
    args: &[String],
) {
    use radix::module::codegen::Target;
    use radix::services::DiagnosticMode;

    if radix::module::driver::split_frontmatter(source).is_ok_and(|split| split.is_ir_only()) {
        eprintln!("error: cannot run an IR-only file; S-expression IR input is not supported");
        exit_status::exit_usage();
    }

    let (staged_path, scratch) = match stage_inline_source(source) {
        Ok(pair) => pair,
        Err(error) => {
            eprintln!("error: cannot stage temporary script: {error}");
            exit_status::exit_cant_create();
        }
    };

    let (config, diagnostics_locale_pack) =
        match package::no_package_config_with_locale(Target::MirClif, locale, None) {
            Ok(pair) => pair,
            Err(diagnostic) => {
                drop(scratch);
                let status = exit_status::status_for_run_diagnostic(&diagnostic);
                super::run::eprint_run_diagnostics(
                    std::slice::from_ref(diagnostic.as_ref()),
                    DiagnosticMode::Diagnostics,
                    None,
                    super::run::eprint_route_diagnostics,
                );
                std::process::exit(status);
            }
        };
    let mut config = kernel.apply(config, None);
    if let Ok(cwd) = std::env::current_dir() {
        config.import_base_override = Some((staged_path.clone(), cwd));
    }
    faber_cli::engine_route::configure(diagnostics_locale_pack.clone());
    let rendering = package::FailureRendering {
        mode: DiagnosticMode::Diagnostics,
        pack: diagnostics_locale_pack.clone(),
    };
    let routing = package::KernelRouting {
        config: &config,
        selection,
        shape: package::mir::CpuDeviceShape::default(),
        package_prep: super::run::package_prep_reason(&staged_path, locale),
        rendering: &rendering,
        stats: false,
    };
    let decline = package::run_staged_engine_or_decline(
        &staged_path,
        display_path,
        scratch,
        locale,
        None,
        kernel,
        host_routing,
        args,
        false,
        package::EngineBanner::Quiet,
        Some(&routing),
    );
    handle_shell_decline(decline, diagnostics_locale_pack.as_ref());
}

#[cfg(all(feature = "run", feature = "mir-clif"))]
fn handle_shell_decline(
    decline: package::DefaultDecline,
    diagnostics_locale_pack: Option<&radix::module::locale::LocalePack>,
) -> ! {
    match decline {
        #[cfg(feature = "device-runtime")]
        package::DefaultDecline::Announce(
            faber_cli::engine_route::HostFallback::NoDeviceRuntime,
        ) => {
            let mut raw = super::device_plugin::raw_cli_args();
            if raw.first().is_some_and(|arg| arg == "shell") {
                raw.remove(0);
            }
            faber_cli::device_cli::commands::cmd_shell_raw(&raw);
            std::process::exit(0);
        }
        #[cfg(not(feature = "device-runtime"))]
        package::DefaultDecline::Announce(
            faber_cli::engine_route::HostFallback::NoDeviceRuntime,
        ) => {
            let mut raw = super::device_plugin::raw_cli_args();
            if invoked_as_fsh() {
                raw.insert(0, std::ffi::OsString::from("shell"));
            }
            super::device_plugin::forward_to_device_plugin(None, &raw);
        }
        package::DefaultDecline::Announce(reason) => {
            faber_cli::engine_route::refuse_host_interpreter(&reason);
        }
        package::DefaultDecline::Refused(diagnostics) => {
            super::run::eprint_run_diagnostics(
                &diagnostics,
                radix::services::DiagnosticMode::Diagnostics,
                diagnostics_locale_pack,
                super::run::eprint_route_diagnostics,
            );
            exit_status::exit_for_run_diagnostics(&diagnostics);
        }
    }
}
