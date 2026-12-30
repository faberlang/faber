# Faber Editor Wrappers

Thin client wrappers that launch the installed `faber lsp` language server over
stdio for `*.fab` files (language id `faber`). None bundle a compiler binary,
vendored server, or build step.

- [`nvim/`](nvim/) — Neovim 0.11+ filetype detection and native `vim.lsp.config` definition.
- [`vscode/`](vscode/) — VS Code extension manifest and thin `extension.js` launcher.
- [`zed/`](zed/) — Zed declarative language configuration and `settings.json` LSP entry.
