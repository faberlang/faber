---
name: faber-ide
description: "Configure and use the built-in Faber LSP server (`faber lsp`) and read-only MCP server (`faber mcp serve`)."
---

# Editor LSP & Read-Only MCP Server

Both the Language Server (`faber lsp`) and the Model Context Protocol server
(`faber mcp serve`) are compiled directly into the single `faber` binary.
Neither requires Node, Tree-sitter grammars, or external runtime libraries.
Both share the same semantic indexing engine (`radix-ide`), so editors and
coding agents see identical diagnostics, symbols, hover types, navigation, and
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
| Document sync | `textDocument/didOpen`, `didChange`, `didClose` | Advertises full sync (`change: 1`) and also accepts ranged UTF-16 edits |
| Diagnostics | `textDocument/publishDiagnostics`, `textDocument/diagnostic` | Push + pull diagnostics across `+++ toml`, `+++ faber`, and `+++ faber test` |
| Hover | `textDocument/hover` | Inferred types, callable signatures, `#` doc comments (localized to file locale) |
| Navigation | `textDocument/definition`, `textDocument/references` | Single-file, dual-section (`+++ faber test` → `+++ faber`), and cross-file via `faber.toml` |
| Symbols | `textDocument/documentSymbol`, `workspace/symbol` | Hierarchical outline and fast workspace-wide symbol search |
| Syntax highlighting | `textDocument/semanticTokens/full` | Tree-sitter-free, multi-locale (`en`, `la`, …), multi-section (`+++ toml`, `+++ faber`, `+++ faber test`, `+++ sexp`) |
| On-demand IR | `faber/viewIr` (custom request) | Strictly read-only S-expression IR (`hir`, `mir`, `kir`, `lir`) for the live buffer |

Semantic highlighting uses two layers:
1. **Lexer layer (always available, never flickers mid-edit):** scans `+++`
   section headers, highlights TOML frontmatter and S-expr sections, and lexes
   Faber code with the file's active reader locale pack.
2. **Semantic layer (when HIR analyzes):** upgrades exact identifier spans to
   classes, enums, interfaces, enum variants, functions, methods, fields,
   parameters, constants (`readonly`), locals, type parameters, and imported
   namespaces.

## Editor setup quick recipes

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
(add-to-list 'eglot-server-programs '((faber-mode) . ("faber" "lsp")))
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

Any LSP client supporting `textDocument/semanticTokens/full` (Neovim, VS Code,
Zed, Emacs) renders full syntax and semantic colors automatically without a
Tree-sitter or TextMate grammar.

## Read-only MCP server (`faber mcp serve`)

Use `faber mcp serve` when an AI agent or harness needs structured compiler
feedback without shell execution or filesystem writes.

- **Read-only guarantee:** Every tool is annotated `readOnlyHint: true`,
  `destructiveHint: false`, `idempotentHint: true`, `openWorldHint: false`. No
  tool writes files, mutates packages, or executes user code.
- **Workspace confinement:** File-reading tools canonicalize paths and reject
  reads or symlinks outside `--root <DIR>` (repeatable; defaults to current
  working directory).
- **Protocol versions:** Negotiates `2025-06-18`, `2025-03-26`, or `2024-11-05`.

### MCP tool catalog (12 tools)

| Tool | Required inputs | Purpose |
| --- | --- | --- |
| `faber_check_source` | `source` (opt. `name`) | Typecheck and lint an in-memory `.fab` snippet |
| `faber_check_file` | `path` | Typecheck and lint a confined workspace `.fab` file |
| `faber_document_symbols` | `path` or `source` | Hierarchical outline of declarations and members |
| `faber_workspace_symbols` | (opt. `query`) | Substring symbol search across all workspace `.fab` files |
| `faber_hover` | `path` or `source`, plus `symbol` or `line`+`column` | Inferred type, signature, and `#` doc comment |
| `faber_definition` | `path` or `source`, plus `symbol` or `line`+`column` | Declaration location(s), including cross-file targets |
| `faber_references` | `path` or `source`, plus `symbol` or `line`+`column` | All reference sites with 1-based line/column snippets |
| `faber_format_source` | `source` (opt. `name`) | Return canonical formatted `.fab` text in memory |
| `faber_emit_ir` | `path` or `source`, `stage` (`hir`/`mir`/`kir`/`lir`, opt. `profile`; `kir` requires `path`) | Emit canonical S-expression IR in memory |
| `faber_explain` | `query` (opt. `locale`) | Look up `E####`/`W####` diagnostics, keywords, glyphs, or built-in types |
| `faber_corpus_search` | `query` (opt. `locale`) | Search embedded verified corpus programs |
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

- **MCP:** call `faber_emit_ir` with `stage` and optional KIR `profile`
  (`cranelift`, `metal`, `nvptx-sm80`, `amdgcn-gfx942`, `wgsl`).
- **LSP:** send custom request `faber/viewIr` with
  `{ "textDocument": { "uri": "file:///..." }, "stage": "hir" }`; the response
  returns `sectionHeader`, `sexp`, and `document` for a read-only preview pane.

Read `faber skill read faber-ide README.md` for full narrative documentation,
semantic token legends, and detailed setup examples.
