# Editor Integration: LSP and MCP

Faber ships both an interactive **Language Server** (`faber lsp`) and a
**read-only Model Context Protocol server** (`faber mcp serve`) inside the
single `faber` binary. There are no external libraries, Node packages, or
Tree-sitter grammars to install: installing `faber` gives you both servers out
of the box.

## One Analysis Core, Two Frontends

Both servers are thin protocol adapters over the same semantic analysis and
indexing engine:

| Concern | `faber lsp` (Editors) | `faber mcp serve` (AI Agents & Harnesses) |
| --- | --- | --- |
| Primary user | Human developers inside an editor | Coding agents, IDEs, and sandboxed LLM harnesses |
| Transport | `stdio` with LSP `Content-Length` headers | `stdio` with newline-delimited JSON-RPC 2.0 |
| State model | Stateful open buffers (`didOpen`/`didChange`/`didClose`) + incremental `WorkspaceSemanticCache` | Request/response over confined workspace files or inline source |
| Coordinates | 0-based UTF-16 `(line, character)` per LSP 3.17 | 1-based `(line, column)` or symbolic names (`Point.sum`) |
| Side effects | Read-only analysis over in-memory buffers and workspace files | Strictly read-only; no writes, no code execution, root-confined |

Because both frontends share one engine, a diagnostic, hover signature,
definition jump, or S-expression IR dump behaves identically whether triggered
from an editor cursor or an agent tool call.

## The Language Server (`faber lsp`)

Start the language server over standard input/output:

```bash
faber lsp
```

Optional flag:

- `--diagnostics-locale <LOCALE>` — overrides the locale pack used to render
  diagnostic messages (defaults to `en`). Source code lexing and type display
  always follow each `.fab` file's own `locale = "..."` frontmatter.

Standard output is reserved exclusively for framed LSP JSON-RPC messages; any
startup or transport error goes to standard error.

### Supported LSP 3.17 Capabilities

| Capability | Method | What it provides |
| --- | --- | --- |
| Document sync (full) | `textDocument/didOpen`, `didChange`, `didClose` | Advertises `TextDocumentSyncKind.Full` (`change: 1`; also accepts ranged edits), keeping unsaved buffers in memory |
| Push & pull diagnostics | `textDocument/publishDiagnostics`, `textDocument/diagnostic` | Real-time errors and warnings with exact spans and diagnostic codes |
| Hover | `textDocument/hover` | Inferred types, function/method/kernel signatures, and `#` doc comments |
| Go to definition | `textDocument/definition` | Jumps within a file, from `+++ faber test` to `+++ faber`, and across imported modules |
| Find all references | `textDocument/references` | Workspace-wide references across packages and sibling test sections |
| Document outline | `textDocument/documentSymbol` | Hierarchical tree of classes, enums, interfaces, functions, fields, methods, variants, and constants |
| Workspace search | `workspace/symbol` | Fast project-wide symbol lookup across all `.fab` files |
| Completions | `textDocument/completion` | Operator glyphs and active reader-locale keyword spellings inside `+++ faber` (empty in `+++ toml`, `+++ faber test`, `+++ sexp`, and out-of-range positions) |
| Semantic highlighting | `textDocument/semanticTokens/full` | Multi-locale, `#!` shebang, and multi-section syntax/semantic highlighting without Tree-sitter |
| On-demand IR preview | `faber/viewIr` (custom) | Read-only `hir`, `mir`, `kir`, or `lir` S-expression view of the live buffer |

**Incremental workspace caching & methods not yet implemented:** `faber lsp`
maintains an in-memory `WorkspaceSemanticCache` of per-module declaration
summaries and semantic interface digests to drive fail-closed incremental
re-analysis on edits. Methods such as `textDocument/formatting`,
`textDocument/codeAction`, and `textDocument/rename` — plus type-directed
member/path, auto-import, snippet, and signature-help completions — are not yet
implemented in `faber lsp`; use `faber format --write` (or MCP
`faber_format_source`) to format buffers.

### Dual-Section, Shebang, and Cross-File Awareness

A single `.fab` file can open with a `#!` shebang (such as `#!/usr/bin/env fsh`),
followed by `+++ toml` frontmatter, a `+++ faber` program section, an embedded
`+++ faber test` suite, and `+++ sexp ...` IR sections. The language server
indexes both `+++ faber` and `+++ faber test` together and resolves cross-file
imports automatically from the nearest `faber.toml`.

In the following complete file, `faber lsp` validates both sections, resolves
`double` from the test section back to its `@ public` declaration, distinguishes
the parameter `input` from the local variable `result`, and highlights every
section header, TOML key, decorator, built-in type, and Unicode glyph:

```fab
+++ toml
locale = "en"

+++ faber
# Return twice the input integer.
@ public
fn double(signed input) → signed {
    return input * 2
}

+++ faber test
test "doubles positive integers" {
    let signed result ← double(21)
    assert result ≡ 42
}
```

Cross-file imports (such as `import from "./math"` or package-qualified imports
defined in `faber.toml`) resolve against unsaved in-memory buffers first and
fall back to on-disk workspace files, so editing a library file updates hover,
diagnostics, and navigation in its callers before you save.

## Tree-Sitter-Free Semantic Highlighting

Faber supports multiple reader locales (`en`, `la`, `zh-Hans`, …) and multiple
embedded `+++` sections in one file, which makes maintaining a separate
Tree-sitter or TextMate grammar brittle. Instead, `faber lsp` provides complete
highlighting directly through standard LSP `textDocument/semanticTokens/full`
using a two-layer pipeline:

1. **Layer 1 — Section scanner + locale-aware compiler lexer (always active):**
   - Scans line-1 `#!` shebangs (including `#!/usr/bin/env fsh`) and `+++`
     section boundaries (`+++ toml`, `+++ faber`, `+++ faber test`,
     `+++ sexp ...`; unknown sections remain unstyled).
   - Highlights TOML frontmatter keys/values/tables/comments and embedded
     S-expression head forms/strings/numbers/comments.
   - Lexes every Faber code and test section with the locale-aware compiler
     lexer using the file's active reader locale pack. Keywords, built-in types,
     numeric and tensor width sugars (`f32`, `bf16`, `tf32`, …), literals,
     comments, decorators (`@ public`), and Unicode operators (`←`, `→`, `↦`,
     `≡`, `⋅`, …) stay highlighted even mid-keystroke when the file does not yet
     parse.
2. **Layer 2 — Exact-span semantic upgrade (when HIR is available):**
   - Upgrades resolved identifier spans using the semantic index so
     user-defined classes, enums, interfaces, enum variants, functions, methods,
     fields, parameters, constants, locals, type parameters, and imported module
     namespaces receive distinct semantic scopes.
   - Because Layer 2 takes precedence over contextual keywords, a variable or
     field named after a contextual word still highlights as a symbol rather
     than a keyword.

### Advertised Semantic Token Legend

`faber lsp` advertises 19 standard LSP 3.17 token types and 4 modifiers:

| Token types | Used for |
| --- | --- |
| `keyword` | Active-locale keywords and S-expr head forms |
| `type` | Built-in types (`signed`, `string`, `f32`, `tf32`, `signatus`, …) with `defaultLibrary` |
| `class`, `enum`, `interface` | User-defined classes, enums/tagged unions, and interfaces |
| `typeParameter`, `enumMember` | Generic type/size parameters and enum/union variants |
| `function`, `method` | Functions, kernels, and class/interface methods |
| `property`, `parameter`, `variable` | Class fields / TOML keys, callable parameters, locals, and `const` (`readonly`) |
| `namespace` | Imported module namespaces and TOML `[table]` headers |
| `decorator` | Annotations (`@ public`, `@ shared`, `@ conversion`, …) |
| `string`, `number`, `comment`, `operator` | Literals, `#` / `;` comments, and ASCII/Unicode operators |
| `macro` | `+++` section header lines (`+++ toml`, `+++ faber`, `+++ faber test`, `+++ sexp hir`, …) |

**Modifiers:** `declaration`, `definition`, `readonly` (set on `const`
bindings), and `defaultLibrary` (set on built-in types and math prefix
functions).

## On-Demand IR Preview (`faber/viewIr`)

During `initialize`, `faber lsp` advertises:

```json
{
  "experimental": {
    "faber": {
      "viewIr": {
        "stages": ["hir", "mir", "kir", "lir"]
      }
    }
  }
}
```

Editors or plugins can send the read-only custom request `faber/viewIr` on any
open document (including dirty, unsaved buffers) to display generated
S-expression IR in a side preview buffer without modifying source files:

**Request params:**

```json
{
  "textDocument": { "uri": "file:///path/to/program.fab" },
  "stage": "hir",
  "profile": "cranelift"
}
```

`profile` is optional and applies to `"kir"` using built-in KIR target profile
ids (`cranelift` default, `metal`, `metal4`, `nvptx-sm80`, `amdgcn-gfx942`, or
`wgsl`; on the CLI, `faber emit -t kir --kir-target` also accepts the short
aliases `nvptx` and `amdgcn`).

**Response payload:**

```json
{
  "uri": "file:///path/to/program.fab",
  "stage": "hir",
  "sectionHeader": "+++ sexp hir",
  "sexp": "(artifact ...)",
  "document": "+++ toml\n...\n+++ sexp hir\n(artifact ...)\n"
}
```

## Editor Setup

Ensure `faber` is on your `PATH` (for example `~/.faber/bin/faber`), then
attach `faber lsp` to `.fab` files. Thin client wrappers are provided under
`editors/nvim/`, `editors/vscode/`, and `editors/zed/`.

### Neovim (0.11+ built-in LSP)

```lua
vim.filetype.add({
  extension = {
    fab = "faber",
  },
})

vim.lsp.config("faber", {
  cmd = { "faber", "lsp" },
  filetypes = { "faber" },
  root_markers = { "faber.toml", ".git" },
})

vim.lsp.enable("faber")
```

Neovim enables LSP semantic token highlighting automatically once attached, so
`.fab` files receive full syntax and semantic highlighting with no Tree-sitter
parser installed.

### Emacs (`eglot`)

Define a dedicated `faber-mode` derived from `prog-mode` so attaching `faber lsp`
only affects `.fab` buffers and never hijacks other `prog-mode` languages:

```elisp
(define-derived-mode faber-mode prog-mode "Faber"
  "Major mode for editing Faber source files.")
(add-to-list 'auto-mode-alist '("\\.fab\\'" . faber-mode))
(with-eval-after-load 'eglot
  (add-to-list 'eglot-server-programs '(faber-mode . ("faber" "lsp"))))
```

### Zed

Add to `~/.config/zed/settings.json`:

```json
{
  "lsp": {
    "faber": {
      "binary": {
        "path": "faber",
        "arguments": ["lsp"]
      }
    }
  }
}
```

### VS Code

Register a lightweight language extension or generic LSP client extension
(such as `vscode-languageclient`) launching `faber lsp` for language ID
`faber` (`*.fab`). Because `faber lsp` advertises `semanticTokensProvider`,
VS Code's built-in semantic highlighting renders every token type and modifier
using your active color theme without requiring a `.tmLanguage.json` grammar.

## The Read-Only MCP Server (`faber mcp serve`)

AI coding agents and editor harnesses frequently separate shell execution from
structured MCP tool calls — or disallow arbitrary shell commands altogether.
`faber mcp serve` exposes Faber's compiler intelligence, formatting, IR
inspection, corpus search, and documentation directly as read-only MCP tools.

### Launching and Security Model

```bash
faber mcp serve --root /path/to/workspace
```

- **Repeatable `--root <DIR>`:** Restricts all file-reading tools to one or more
  allowed directories (defaults to the current working directory if omitted).
  Paths are canonicalized before checking containment, preventing `..` traversal
  and symlink escapes outside the configured roots.
- **Strictly read-only:** Every tool carries MCP read-only annotations
  (`readOnlyHint: true`, `destructiveHint: false`, `idempotentHint: true`,
  `openWorldHint: false`). The server never writes files on disk, mutates
  packages, or executes user code.
- **Transport & protocol:** Newline-delimited JSON-RPC 2.0 over `stdio`,
  negotiating MCP protocol versions `2025-06-18`, `2025-03-26`, or `2024-11-05`.
- **Diagnostics locale:** Pass `--diagnostics-locale <LOCALE>` to override the
  default `en` diagnostic message pack.

### Complete MCP Tool Catalog

| Tool | Inputs | Description |
| --- | --- | --- |
| `faber_check_source` | `source`, optional `virtual_filename` | Typecheck and lint an in-memory `.fab` snippet; returns structured diagnostics with codes, severities, help text, and 1-based line/column spans |
| `faber_check_file` | `path` | Typecheck and lint a `.fab` file inside `--root` with full `faber.toml` import resolution |
| `faber_document_symbols` | `path` or `source` (optional `virtual_filename` with `source`) | Return the hierarchical outline of classes, enums, interfaces, functions, methods, fields, variants, and constants |
| `faber_workspace_symbols` | optional `query` | Case-insensitive substring search for symbols across all `.fab` files under `--root` |
| `faber_hover` | `path` or `source` (optional `virtual_filename`), plus `symbol` or `line` + `column` | Return inferred type, callable signature, and `#` doc comment |
| `faber_definition` | `path` or `source` (optional `virtual_filename`), plus `symbol` or `line` + `column` | Return declaration file path and 1-based line/column range (including cross-file definitions) |
| `faber_references` | `path` or `source` (optional `virtual_filename`), plus `symbol` or `line` + `column`, optional `include_declaration` (default `true`) | Return all reference locations and source line snippets across the workspace |
| `faber_format_source` | `source`, optional `virtual_filename` | Format a `.fab` document into canonical source text in memory without writing to disk |
| `faber_emit_ir` | `path` or `source`, `stage` (`hir`/`mir`/`kir`/`lir`), optional `kir_profile` (`kir` requires a workspace `path`) | Lower to canonical S-expression IR in memory without modifying disk or running code |
| `faber_explain` | `query`, optional `locale` | Look up embedded diagnostic codes (`E0308`, `W0014`), keywords, operators, glyphs, or built-in types |
| `faber_corpus_search` | `query`, optional `locale` | Search embedded verified corpus examples and return matching source and metadata |
| `faber_doc` | `target` | Read embedded `norma` module list, `norma:<module>` API docs, or docs for a confined `.fab` file |

Tools that take a cursor target (`faber_hover`, `faber_definition`,
`faber_references`) support **symbolic addressing** (`symbol: "Point.sum"`,
`"Color.Red"`, or `"add"`) in addition to 1-based `line` and Unicode `column`
coordinates, so agents do not have to count columns manually.

### Connecting an MCP Client

Most MCP-compatible clients accept a standard `mcpServers` entry:

```json
{
  "mcpServers": {
    "faber": {
      "command": "faber",
      "args": ["mcp", "serve", "--root", "/path/to/your/workspace"]
    }
  }
}
```

Add additional `"--root", "/path/to/dependency"` pairs when working across
multiple local Faber packages simultaneously.

## Troubleshooting

- **Server exits immediately or client reports invalid JSON:** Make sure no
  shell wrapper prints banners to `stdout` when launching `faber lsp` or
  `faber mcp serve`. Both servers expect clean `stdio` pipes.
- **Cross-file imports not resolving:** Verify a `faber.toml` manifest sits at
  the workspace root (and for `faber mcp serve`, ensure the workspace directory
  is included via `--root`).
- **Diagnostics in another locale:** Pass `--diagnostics-locale <LOCALE>` to
  either `faber lsp` or `faber mcp serve`. File-level `locale = "..."`
  frontmatter still governs syntax, keywords, and semantic highlighting for each
  individual `.fab` document.
