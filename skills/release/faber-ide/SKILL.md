---
name: faber-ide
description: "Configure and use the built-in Faber LSP server (`faber lsp`) and read-only MCP server (`faber mcp serve`)."
---

# Editor LSP & Read-Only MCP Server

Both the Language Server (`faber lsp`) and the Model Context Protocol server
(`faber mcp serve`) are compiled directly into the single `faber` binary.
Neither requires Node, Tree-sitter grammars, or external runtime libraries.
Both share the compiler's semantic indexing engine, so editors and coding
agents see identical diagnostics, symbols, hover types, navigation, and
on-demand IR views.

## Starting the servers

```bash
# Language Server Protocol (LSP 3.17) over stdio with Content-Length framing
faber lsp
faber lsp --diagnostics-locale en

# Model Context Protocol (MCP) over stdio with newline-delimited JSON-RPC 2.0
faber mcp serve
faber mcp serve --root /path/to/project --root /path/to/other-pkg
faber mcp serve --root . --diagnostics-locale en
```

Both servers reserve `stdout` strictly for JSON-RPC protocol frames and write
startup or transport errors only to `stderr`.

## LSP capabilities (`faber lsp`)

| Feature | LSP Method | Behavior |
| --- | --- | --- |
| Document sync | `textDocument/didOpen`, `didChange`, `didClose` | Advertises full sync (`change: 1`) and accepts ranged UTF-16 edits |
| Diagnostics | `textDocument/publishDiagnostics`, `textDocument/diagnostic` | Push + pull diagnostics across `+++ toml`, `+++ faber`, and `+++ faber test` |
| Hover | `textDocument/hover` | Inferred types, callable signatures, `#` doc comments (localized to file locale) |
| Navigation | `textDocument/definition`, `textDocument/references` | Single-file, dual-section (`+++ faber test` → `+++ faber`), and cross-file via `faber.toml` |
| Symbols | `textDocument/documentSymbol`, `workspace/symbol` | Hierarchical outline and fast workspace-wide symbol search |
| Completions | `textDocument/completion` | Operator glyphs plus active reader-locale keyword spellings inside `+++ faber` (empty outside program sections) |
| Syntax highlighting | `textDocument/semanticTokens/full` | Tree-sitter-free, multi-locale (`en`, `la`, …), `#!` shebangs, and multi-section (`+++ toml`, `+++ faber`, `+++ faber test`, `+++ sexp`) |
| On-demand IR | `faber/viewIr` (custom request) | Strictly read-only S-expression IR (`hir`, `mir`, `kir`, `lir`) for the live buffer |

- **Incremental caching (`WorkspaceSemanticCache`):** `faber lsp` maintains an
  in-memory workspace cache of per-module declaration summaries and semantic
  interface digests so edits only re-analyze affected modules fail-closed.
- **Not yet implemented in LSP:** `textDocument/formatting`,
  `textDocument/codeAction`, `textDocument/rename`, and type-directed
  member/path/snippet/signature-help completions are not yet served over LSP —
  run `faber format --write` (or MCP `faber_format_source`) for formatting.

Semantic highlighting uses two layers:
1. **Lexer layer (always available, never flickers mid-edit):** handles line-1
   `#!` shebangs (e.g. `#!/usr/bin/env fsh`), scans `+++` section headers,
   highlights TOML frontmatter and S-expr sections, and lexes Faber code with
   the file's active reader locale pack.
2. **Semantic layer (when HIR analyzes):** upgrades exact identifier spans to
   classes, enums, interfaces, variants, functions, methods, fields, parameters,
   constants (`readonly`), locals, type parameters, and imported namespaces.

## Editor setup quick recipes

Ready-to-use thin client wrappers live under `editors/nvim/`, `editors/vscode/`,
and `editors/zed/` (each launches `faber lsp` over stdio for `*.fab` with no
bundled binary or build step).

**Neovim (0.11+ `vim.lsp.config`):**

```lua
vim.filetype.add({ extension = { fab = "faber" } })
vim.lsp.config("faber", {
  cmd = { "faber", "lsp" },
  filetypes = { "faber" },
  root_markers = { "faber.toml", ".git" },
})
vim.lsp.enable("faber")
```

**Emacs (`eglot`):**

```elisp
(define-derived-mode faber-mode prog-mode "Faber"
  "Major mode for editing Faber source files.")
(add-to-list 'auto-mode-alist '("\\.fab\\'" . faber-mode))
(with-eval-after-load 'eglot
  (add-to-list 'eglot-server-programs '(faber-mode . ("faber" "lsp"))))
```

**Zed (`settings.json`):**

```json
{
  "lsp": {
    "faber": {
      "binary": { "path": "faber", "arguments": ["lsp"] }
    }
  }
}
```

## Read-only MCP server (`faber mcp serve`)

Use `faber mcp serve` when an AI agent or harness needs structured compiler
feedback without shell execution or filesystem writes.

- **Read-only guarantee:** Every tool carries `readOnlyHint: true`,
  `destructiveHint: false`, `idempotentHint: true`, `openWorldHint: false`.
- **Workspace confinement:** File-reading tools canonicalize paths and reject
  reads or symlinks outside `--root <DIR>` (repeatable; defaults to cwd).
- **Protocol versions:** Negotiates `2025-06-18`, `2025-03-26`, or `2024-11-05`.

### MCP tool catalog (12 tools)

| Tool | Inputs | Purpose |
| --- | --- | --- |
| `faber_check_source` | `source`, opt. `virtual_filename` | Typecheck and lint an in-memory `.fab` snippet |
| `faber_check_file` | `path` | Typecheck and lint a confined workspace `.fab` file |
| `faber_document_symbols` | `path` or `source` (opt. `virtual_filename` with `source`) | Hierarchical outline of declarations and members |
| `faber_workspace_symbols` | opt. `query` | Substring symbol search across workspace `.fab` files |
| `faber_hover` | `path` or `source` (opt. `virtual_filename`), plus `symbol` or `line`+`column` | Inferred type, signature, and `#` doc comment |
| `faber_definition` | `path` or `source` (opt. `virtual_filename`), plus `symbol` or `line`+`column` | Declaration location(s), including cross-file targets |
| `faber_references` | `path` or `source` (opt. `virtual_filename`), plus `symbol` or `line`+`column`, opt. `include_declaration` (default `true`) | All reference sites with 1-based line/column snippets |
| `faber_format_source` | `source`, opt. `virtual_filename` | Return canonical formatted `.fab` text in memory |
| `faber_emit_ir` | `path` or `source`, `stage` (`hir`/`mir`/`kir`/`lir`), opt. `kir_profile` (`kir` requires `path`) | Emit canonical S-expression IR in memory |
| `faber_explain` | `query`, opt. `locale` | Look up `E####`/`W####` diagnostics, keywords, glyphs, or built-in types |
| `faber_corpus_search` | `query`, opt. `locale` | Search embedded verified corpus programs |
| `faber_doc` | `target` | Read `norma`, `norma:<module>`, or a confined `.fab` file's docs |

Note: `faber_hover`, `faber_definition`, and `faber_references` accept either
`symbol` (e.g. `"Point.sum"`, `"Color.Red"`, `"add"`) or 1-based `line` and
`column` (Unicode character column).

### Standard MCP client configuration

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

## On-demand IR inspection

Both frontends expose read-only S-expression IR lowering (`hir`, `mir`, `kir`,
`lir`) without touching disk:

- **MCP (`faber_emit_ir`) & LSP (`faber/viewIr`):** pass `stage` and, for `kir`,
  an optional built-in profile id (`cranelift` default, `metal`, `metal4`,
  `nvptx-sm80`, `amdgcn-gfx942`, `wgsl`). On the CLI, `faber emit -t kir --kir-target`
  also accepts the short aliases `nvptx` (`nvptx-sm80`) and `amdgcn` (`amdgcn-gfx942`).
- **LSP request:** `{ "textDocument": { "uri": "file:///..." }, "stage": "hir" }`
  returns `sectionHeader`, `sexp`, and `document` for a read-only preview pane.

Read `faber skill read faber-ide README.md` for full narrative documentation,
semantic token legends, and detailed setup examples.
