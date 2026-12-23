// Runs the extension of editors/vscode with a VS Code that has only what it
// uses: node vscode.mjs FRUGL PROGRAM.

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import Module, { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const [frugl, program] = process.argv.slice(2);
const folder = new URL("../../../editors/vscode/", import.meta.url);
const src = readFileSync(program, "utf8").replaceAll("\r\n", "\n");

// The colours: the first pattern that matches at the leftmost place wins.
const grammar = JSON.parse(readFileSync(new URL("frugl.tmLanguage.json", folder)));
const rules = grammar.patterns.map((p) => ({ ...p, regex: new RegExp(p.match, "dg") }));
function colours(line) {
  const out = [];
  for (let at = 0; at < line.length; ) {
    let best;
    for (const r of rules) {
      r.regex.lastIndex = at;
      const m = r.regex.exec(line);
      if (m && (!best || m.index < best.m.index)) best = { r, m };
    }
    if (!best) break;
    const { r, m } = best;
    if (r.name) out.push([m[0].trim(), r.name]);
    for (const [k, c] of Object.entries(r.captures ?? {})) out.push([m[k], c.name]);
    at = Math.max(m.index + m[0].length, at + 1);
  }
  return out.map(([text, scope]) => `${text} ${scope.replace(".frugl", "")}`);
}
assert.deepEqual(colours('  data  val = tokens("a//\\"b", B, 2); // "x'), [
  "data keyword.other.clause",
  "= keyword.operator",
  "tokens entity.name.function.call",
  '"a//\\"b" string.quoted.double',
  "2 constant.numeric",
  '// "x comment.line.double-slash',
]);
assert.deepEqual(colours("fn f(x: f32[B]) -> f32 { let var = x ** 1e-5; }"), [
  "fn keyword.declaration",
  "f entity.name.function",
  "f32 storage.type",
  "-> keyword.operator",
  "f32 storage.type",
  "let keyword.declaration",
  "var variable.other.definition",
  "= keyword.operator",
  "** keyword.operator",
  "1e-5 constant.numeric",
]);
assert.deepEqual(colours("  eval every 50 on val batches 4;"), [
  "eval keyword.other.clause",
  "every keyword.other",
  "50 constant.numeric",
  "on keyword.other",
  "batches keyword.other",
  "4 constant.numeric",
]);
assert.deepEqual(colours("  } else if l % 2 == 0 and not l == L {"), [
  "else keyword.control",
  "if keyword.control",
  "% keyword.operator",
  "2 constant.numeric",
  "== keyword.operator",
  "0 constant.numeric",
  "and keyword.operator.word",
  "not keyword.operator.word",
  "== keyword.operator",
]);
assert.deepEqual(colours("  if true or false {"), [
  "if keyword.control",
  "true constant.language",
  "or keyword.operator.word",
  "false constant.language",
]);
assert.deepEqual(colours("  model     GPT2;"), ["model keyword.other.clause"]);
assert.deepEqual(colours("model GPT2 {"), [
  "model keyword.declaration",
  "GPT2 entity.name.type",
]);

// VS Code.
const events = {};
const providers = {};
const errors = new Map();
const shown = [];
let path = frugl;
const on = (name) => (f) => (events[name] = f);
const provide = (name) => (language, p) => (providers[name] = p[`provide${name}`]);
class Position {
  constructor(line, character) {
    Object.assign(this, { line, character });
  }
}
class Range {
  constructor(start, end) {
    Object.assign(this, { start, end });
  }
  toJSON() {
    return [this.start, this.end];
  }
}
const values = (...names) =>
  class {
    constructor(...args) {
      names.forEach((n, i) => (this[n] = args[i]));
    }
  };
const document = {
  languageId: "frugl",
  version: 1,
  text: src,
  uri: { toString: () => "file:///a.frugl" },
  getText() {
    return this.text;
  },
};
const vscode = {
  Position,
  Range,
  Uri: { parse: (text) => text },
  Diagnostic: values("range", "message", "severity"),
  DiagnosticSeverity: { Error: 0, Warning: 1 },
  DiagnosticRelatedInformation: values("location", "message"),
  Location: values("uri", "range"),
  Hover: values("contents"),
  MarkdownString: values("value"),
  InlayHint: values("position", "label", "kind"),
  InlayHintKind: { Type: 1 },
  TextEdit: { replace: (range, newText) => ({ range, newText }) },
  window: { showErrorMessage: (text) => shown.push(text) },
  workspace: {
    textDocuments: [document],
    getConfiguration: () => ({ get: () => path }),
    onDidOpenTextDocument: on("open"),
    onDidChangeTextDocument: on("change"),
    onDidCloseTextDocument: on("close"),
  },
  languages: {
    createDiagnosticCollection: () => errors,
    registerHoverProvider: provide("Hover"),
    registerDefinitionProvider: provide("Definition"),
    registerInlayHintsProvider: provide("InlayHints"),
    registerDocumentFormattingEditProvider: provide("DocumentFormattingEdits"),
  },
};
const load = Module._load;
Module._load = (name, ...rest) => (name === "vscode" ? vscode : load(name, ...rest));
const main = fileURLToPath(new URL("extension.js", folder));
const extension = createRequire(import.meta.url)(main);

async function until(what, test) {
  for (let i = 0; i < 600; i++) {
    if (test()) return;
    await new Promise((r) => setTimeout(r, 50));
  }
  throw new Error(`no ${what} after 30 seconds`);
}

await extension.activate({ subscriptions: [] });
await until("answer", () => errors.get("file:///a.frugl"));
assert.deepEqual(errors.get("file:///a.frugl"), []);

const place = (text) => {
  const before = src.slice(0, src.indexOf(text)).split("\n");
  return new Position(before.length - 1, before.at(-1).length);
};
const all = new Range(new Position(0, 0), new Position(999, 0));
const hints = await providers.InlayHints(document, all);
assert(hints.some((h) => h.label === ": f32[B, NH, T, HS]"), JSON.stringify(hints));
const none = new Range(new Position(0, 0), new Position(1, 0));
assert.deepEqual(await providers.InlayHints(document, none), []);
const hover = await providers.Hover(document, place("qkv[:"));
assert.match(hover.contents.value, /qkv: f32\[B = \d+, T = \d+, 3\*C = \d+\]/);
const definition = await providers.Definition(document, place("forward(model"));
assert.equal(definition.range.start.line, place("fn forward").line);

document.version = 2;
document.text = src.replace("return x @ w.T + b;", "return x @ w + b;");
events.change({ document });
await until("error", () => errors.get("file:///a.frugl").length > 0);
const [error] = errors.get("file:///a.frugl");
assert.equal(error.severity, 0);
assert.equal(error.range.start.line, place("return x @ w.T").line);
assert(error.relatedInformation.length > 0);

document.version = 3;
document.text = "const  A=1;";
events.change({ document });
const edits = await providers.DocumentFormattingEdits(document, {});
assert.equal(edits[0].newText, "const A = 1;\n");
events.close(document);
await until("cleared errors", () => errors.get("file:///a.frugl").length === 0);
await extension.deactivate();
assert.deepEqual(shown, []);

// A frugl that is not there is said once and stops nothing.
path = "/no/such/frugl";
await extension.activate({ subscriptions: [] });
assert.equal(await providers.Hover(document, new Position(0, 0)), null);
await until("message", () => shown.length > 0);
assert.match(shown[0], /ENOENT.*frugl\.path/);
await extension.deactivate();
assert.equal(shown.length, 1);
