//! Identifier sanitizing and collision repair (PY-NAME).

use handroll::{FxHashMap, FxHashSet};
use radix_codegen_shared::names::{BindingKind, NameCatalog, prefixed_binding_name};
use radix_hir::visit::HirVisitor;
use radix_hir::{DefId, HirModule};
use radix_lexer::Interner;

// Still consulted for function, field, method, and type names, never for prefixed params/locals.
const RESERVED: &[&str] = &[
    "False",
    "None",
    "True",
    "and",
    "as",
    "assert",
    "async",
    "await",
    "break",
    "class",
    "continue",
    "def",
    "del",
    "elif",
    "else",
    "except",
    "finally",
    "for",
    "from",
    "global",
    "if",
    "import",
    "in",
    "is",
    "lambda",
    "nonlocal",
    "not",
    "or",
    "pass",
    "raise",
    "return",
    "try",
    "while",
    "with",
    "yield",
    "match",
    "case",
    "type",
    "print",
    "range",
    "len",
    "enumerate",
    "Exception",
    "BaseException",
    "RuntimeError",
    "FaberError",
    "regex",
];

/// Sanitize one source spelling without collision repair. Exported for the
/// package assembly boundary: the import-line spellings and the registered
/// sibling spellings must sanitize identically or a binding named
/// `enumerate` would be emitted `enumerate_` and referenced `enumerate`.
#[must_use]
pub fn sanitize_python_identifier(name: &str) -> String {
    if RESERVED.contains(&name) {
        return format!("{name}_");
    }
    if is_python_identifier(name) {
        return name.to_owned();
    }
    let mut rebuilt = String::new();
    for c in name.chars() {
        if is_ident_continue(c) {
            rebuilt.push(c);
        } else {
            rebuilt.push('_');
        }
    }
    if rebuilt.is_empty() || !is_ident_start(rebuilt.chars().next().unwrap_or('\0')) {
        rebuilt.insert_str(0, "n_");
    }
    // No reserved-word re-check here: a reserved name is caught above, and
    // rebuilding only substitutes '_', which no reserved spelling contains.
    rebuilt
}

/// Python standard-library top-level module names a generated module file must
/// not shadow. A relative import `./io` emitted as `from io import report`
/// resolves to the host's `io` module instead of the staged `io.py`, so the
/// spelling takes the reserved `_faber_` prefix.
const PYTHON_STDLIB_MODULE_NAMES: &[&str] = &[
    "__future__",
    "abc",
    "annotationlib",
    "antigravity",
    "argparse",
    "array",
    "ast",
    "asyncio",
    "atexit",
    "base64",
    "bdb",
    "binascii",
    "bisect",
    "builtins",
    "bz2",
    "cProfile",
    "calendar",
    "cmath",
    "cmd",
    "code",
    "codecs",
    "codeop",
    "collections",
    "colorsys",
    "compileall",
    "compression",
    "concurrent",
    "configparser",
    "contextlib",
    "contextvars",
    "copy",
    "copyreg",
    "csv",
    "ctypes",
    "curses",
    "dataclasses",
    "datetime",
    "dbm",
    "decimal",
    "difflib",
    "dis",
    "doctest",
    "email",
    "encodings",
    "ensurepip",
    "enum",
    "errno",
    "faulthandler",
    "fcntl",
    "filecmp",
    "fileinput",
    "fnmatch",
    "fractions",
    "ftplib",
    "functools",
    "gc",
    "genericpath",
    "getopt",
    "getpass",
    "gettext",
    "glob",
    "graphlib",
    "grp",
    "gzip",
    "hashlib",
    "heapq",
    "hmac",
    "html",
    "http",
    "idlelib",
    "imaplib",
    "importlib",
    "inspect",
    "io",
    "ipaddress",
    "itertools",
    "json",
    "keyword",
    "linecache",
    "locale",
    "logging",
    "lzma",
    "mailbox",
    "marshal",
    "math",
    "mimetypes",
    "mmap",
    "modulefinder",
    "msvcrt",
    "multiprocessing",
    "netrc",
    "nt",
    "ntpath",
    "nturl2path",
    "numbers",
    "opcode",
    "operator",
    "optparse",
    "os",
    "pathlib",
    "pdb",
    "pickle",
    "pickletools",
    "pkgutil",
    "platform",
    "plistlib",
    "poplib",
    "posix",
    "posixpath",
    "pprint",
    "profile",
    "pstats",
    "pty",
    "pwd",
    "py_compile",
    "pyclbr",
    "pydoc",
    "pydoc_data",
    "pyexpat",
    "queue",
    "quopri",
    "random",
    "re",
    "readline",
    "reprlib",
    "resource",
    "rlcompleter",
    "runpy",
    "sched",
    "secrets",
    "select",
    "selectors",
    "shelve",
    "shlex",
    "shutil",
    "signal",
    "site",
    "smtplib",
    "socket",
    "socketserver",
    "sqlite3",
    "sre_compile",
    "sre_constants",
    "sre_parse",
    "ssl",
    "stat",
    "statistics",
    "string",
    "stringprep",
    "struct",
    "subprocess",
    "symtable",
    "sys",
    "sysconfig",
    "syslog",
    "tabnanny",
    "tarfile",
    "tempfile",
    "termios",
    "textwrap",
    "this",
    "threading",
    "time",
    "timeit",
    "tkinter",
    "token",
    "tokenize",
    "tomllib",
    "trace",
    "traceback",
    "tracemalloc",
    "tty",
    "turtle",
    "turtledemo",
    "types",
    "typing",
    "unicodedata",
    "unittest",
    "urllib",
    "uuid",
    "venv",
    "warnings",
    "wave",
    "weakref",
    "webbrowser",
    "winreg",
    "winsound",
    "wsgiref",
    "xml",
    "xmlrpc",
    "zipapp",
    "zipfile",
    "zipimport",
    "zlib",
    "zoneinfo",
];

/// Prefix that keeps a generated module name from resolving to a Python
/// standard-library module. It is also reserved for generated spellings: a
/// first segment that already carries it escapes again, so the
/// stdlib escape does not collide (`io` → `_faber_io` and
/// `_faber_io` → `_faber__faber_io` name two different files).
const STDLIB_SHADOW_PREFIX: &str = "_faber_";

/// The Python module spelling of an analyzed unit's identity: every segment
/// sanitized as a Python identifier, joined with `.` (`["sub", "thing"]` →
/// `sub.thing`). Package assembly derives both the emitted file name
/// (`sub/thing.py`) and the sibling-import override from this one spelling,
/// so the two can never disagree. A leading standard-library name takes the
/// reserved `_faber_` prefix so the import resolves to the generated file; a
/// leading segment that already carries the prefix takes it as well, so no
/// source module can claim a spelling produced by this prefix escape.
#[must_use]
pub fn python_module_spelling(segments: &[String]) -> String {
    let mut sanitized: Vec<String> = segments
        .iter()
        .map(|segment| sanitize_python_identifier(segment))
        .collect();
    if let Some(first) = sanitized.first_mut()
        && (PYTHON_STDLIB_MODULE_NAMES.contains(&first.as_str())
            || first.starts_with(STDLIB_SHADOW_PREFIX))
    {
        *first = format!("{STDLIB_SHADOW_PREFIX}{first}");
    }
    sanitized.join(".")
}

fn is_python_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(first) if is_ident_start(first) => chars.all(is_ident_continue),
        _ => false,
    }
}

fn is_ident_start(c: char) -> bool {
    c == '_' || c.is_alphabetic()
}

fn is_ident_continue(c: char) -> bool {
    c == '_' || c.is_alphanumeric()
}

/// Target spelling for one definition: prefixed parameters and locals keep the
/// kind prefix contract; everything else keeps the old reserved escape. The
/// prefix is applied before sanitization, so `a-b` becomes `p_a_b` and the
/// prefixed spelling can never be a reserved word.
#[must_use]
pub(crate) fn binding_target_name(kind: Option<BindingKind>, source: &str) -> String {
    match kind {
        Some(kind) => sanitize_python_identifier(&prefixed_binding_name(kind, source)),
        None => sanitize_python_identifier(source),
    }
}

/// Collect sanitized target names with deterministic collision suffixes.
#[must_use]
pub(crate) fn collect_target_names(
    hir: &HirModule,
    interner: &Interner,
    catalog: &NameCatalog<'_>,
) -> FxHashMap<DefId, String> {
    let mut collector = NameOrder {
        order: Vec::new(),
        seen: FxHashSet::default(),
    };
    HirVisitor::visit_program(&mut collector, hir);
    let mut used = FxHashSet::default();
    let mut names = FxHashMap::default();
    for (def_id, symbol) in collector.order {
        let source = interner.resolve(symbol);
        let mut candidate = binding_target_name(catalog.binding_kind(def_id), source);
        if used.contains(&candidate) {
            let mut index = 2_u32;
            loop {
                let next = format!("{candidate}_{index}");
                if !used.contains(&next) {
                    candidate = next;
                    break;
                }
                index = index.saturating_add(1);
            }
        }
        used.insert(candidate.clone());
        names.insert(def_id, candidate);
    }
    names
}

struct NameOrder {
    order: Vec<(DefId, radix_lexer::Symbol)>,
    seen: FxHashSet<DefId>,
}

impl HirVisitor for NameOrder {
    fn visit_def(&mut self, def_id: DefId, name: radix_lexer::Symbol) {
        if self.seen.insert(def_id) {
            self.order.push((def_id, name));
        }
    }
}

/// Next cape temporary that does not collide with sanitized source names.
#[must_use]
pub(crate) fn next_cape_temp(used: &FxHashSet<String>) -> String {
    if !used.contains("_e") {
        return "_e".to_owned();
    }
    let mut index = 2_u32;
    loop {
        let name = format!("_e{index}");
        if !used.contains(&name) {
            return name;
        }
        index = index.saturating_add(1);
    }
}
