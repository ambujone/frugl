# frugl in your editor

`frugl lsp` is a language server that comes with frugl. In a `.frugl` file you
see:

- the errors of `frugl check` as you type, at their place
- the shape of every `let`, as in `let q: f32[B, NH, T, HS]`
- on hover, the shape of any expression with its sizes and the memory it takes
- where a name is defined
- the style of `frugl fmt` when you format the file

Each setup below starts the `frugl` on your PATH.

## VS Code

[vscode](vscode) has the colours and a small client in one file. It uses no npm
package. Pack it and install it:

```
cd editors/vscode
npx @vscode/vsce package --skip-license -o frugl.vsix
code --install-extension frugl.vsix
```

If frugl is not on your PATH, set `frugl.path` in the settings to its place and
reload the window. To use only the colours in another editor that reads TextMate
grammars, take `frugl.tmLanguage.json`.

## Neovim

For Neovim 0.11 or later. Add this to `~/.config/nvim/init.lua`:

```lua
vim.filetype.add({ extension = { frugl = "frugl" } })
vim.lsp.config("frugl", { cmd = { "frugl", "lsp" }, filetypes = { "frugl" } })
vim.lsp.enable("frugl")
vim.lsp.inlay_hint.enable()
```

For colours put this line in `~/.config/nvim/syntax/frugl.vim`:

```vim
runtime! syntax/rust.vim
```

For comments with `gc` put this line in `~/.config/nvim/ftplugin/frugl.vim`:

```vim
setlocal commentstring=//\ %s
```

`K` shows the shape under the cursor, `:lua vim.lsp.buf.definition()` goes to a
definition and `:lua vim.lsp.buf.format()` formats the file.

## Helix

Add this to `~/.config/helix/languages.toml`:

```toml
[language-server.frugl]
command = "frugl"
args = ["lsp"]

[[language]]
name = "frugl"
scope = "source.frugl"
file-types = ["frugl"]
comment-token = "//"
indent = { tab-width = 2, unit = "  " }
language-servers = ["frugl"]
grammar = "rust"
```

For the shapes add this to `~/.config/helix/config.toml`:

```toml
[editor.lsp]
display-inlay-hints = true
```

For colours put this line in
`~/.config/helix/runtime/queries/frugl/highlights.scm`:

```
; inherits: rust
```

`Space k` shows the shape under the cursor, `gd` goes to a definition and `:fmt`
formats the file.

## Zed

Run `zed: open tasks` and add these tasks. `task: spawn` then checks or formats
the open file:

```json
[
  { "label": "frugl check", "command": "frugl", "args": ["check", "$ZED_FILE"], "save": "current" },
  { "label": "frugl fmt", "command": "frugl", "args": ["fmt", "$ZED_FILE"], "save": "current" }
]
```
