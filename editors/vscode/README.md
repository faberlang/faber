# Faber for VS Code

Thin VS Code extension wrapper launching the installed `faber lsp` binary over
stdio for `*.fab` files (language id `faber`).

This directory ships no bundled binary, no `node_modules`, and no build step.
To load it locally as an unpacked extension, ensure `faber` is on your `PATH`
and install its sole client dependency (`vscode-languageclient`) with
`npm install` in this directory, then point VS Code at `editors/vscode/`.

Configuration settings:

- `faber.lsp.path` (default: `"faber"`)
- `faber.lsp.args` (default: `["lsp"]`)
