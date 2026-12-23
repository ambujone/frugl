// Starts `frugl lsp` and shows its answers. It speaks the few messages of the
// protocol that frugl has, so it needs no npm package.

const { spawn } = require("child_process");
const vscode = require("vscode");

let server;

/** Runs `frugl lsp` and returns how to ask it, tell it and stop it. */
function start(path, onNotice, onStop) {
  const child = spawn(path, ["lsp"], { stdio: ["pipe", "pipe", "ignore"] });
  const waiting = new Map();
  let last = 0;
  let stopped = false;
  let input = Buffer.alloc(0);

  const stop = (why) => {
    if (stopped) return;
    stopped = true;
    for (const answer of waiting.values()) answer(null);
    if (why) onStop(why);
  };
  const send = (message) => {
    if (stopped) return;
    const body = Buffer.from(JSON.stringify({ jsonrpc: "2.0", ...message }));
    child.stdin.write(`Content-Length: ${body.length}\r\n\r\n`);
    child.stdin.write(body);
  };
  child.on("error", (e) => stop(e.message));
  child.on("exit", () => stop("`frugl lsp` ended"));
  child.stdin.on("error", () => {});
  child.stdout.on("data", (data) => {
    input = Buffer.concat([input, data]);
    for (;;) {
      const head = input.indexOf("\r\n\r\n");
      if (head < 0) return;
      const length = /Content-Length: (\d+)/i.exec(input.toString("latin1", 0, head));
      const end = head + 4 + Number(length?.[1] ?? 0);
      if (input.length < end) return;
      const message = JSON.parse(input.toString("utf8", head + 4, end));
      input = input.subarray(end);
      if (message.method) onNotice(message.method, message.params);
      waiting.get(message.id)?.(message.result ?? null);
      waiting.delete(message.id);
    }
  });

  const tell = (method, params) => send({ method, params });
  const ask = (method, params) =>
    new Promise((answer) => {
      if (stopped) return answer(null);
      waiting.set(++last, answer);
      send({ id: last, method, params });
    });
  return {
    ask,
    tell,
    async stop() {
      await ask("shutdown", null);
      tell("exit", null);
      stop();
    },
  };
}

const toPosition = (p) => new vscode.Position(p.line, p.character);
const toRange = (r) => new vscode.Range(toPosition(r.start), toPosition(r.end));

function diagnostic(d) {
  const severity = d.severity === 1 ? "Error" : "Warning";
  const shown = new vscode.Diagnostic(toRange(d.range), d.message, vscode.DiagnosticSeverity[severity]);
  shown.source = d.source;
  shown.relatedInformation = d.relatedInformation.map((r) => {
    const at = new vscode.Location(vscode.Uri.parse(r.location.uri), toRange(r.location.range));
    return new vscode.DiagnosticRelatedInformation(at, r.message);
  });
  return shown;
}

exports.activate = async (context) => {
  const errors = vscode.languages.createDiagnosticCollection("frugl");
  const path = vscode.workspace.getConfiguration("frugl").get("path");
  server = start(
    path,
    (method, params) => {
      if (method === "textDocument/publishDiagnostics") {
        errors.set(vscode.Uri.parse(params.uri), params.diagnostics.map(diagnostic));
      }
    },
    (why) => {
      errors.clear();
      vscode.window.showErrorMessage(
        `frugl: ${why}. Install frugl or update it, set "frugl.path" to its place if it is not on the PATH, then reload the window.`,
      );
    },
  );
  server.ask("initialize", { processId: process.pid, rootUri: null, capabilities: {} });
  server.tell("initialized", {});

  const name = (document) => ({ uri: document.uri.toString() });
  const open = (document) => {
    if (document.languageId !== "frugl") return;
    const { version } = document;
    const textDocument = { ...name(document), languageId: "frugl", version, text: document.getText() };
    server.tell("textDocument/didOpen", { textDocument });
  };
  vscode.workspace.textDocuments.forEach(open);

  const at = (document, position) => ({ textDocument: name(document), position });
  context.subscriptions.push(
    errors,
    vscode.workspace.onDidOpenTextDocument(open),
    vscode.workspace.onDidChangeTextDocument(({ document }) => {
      if (document.languageId !== "frugl") return;
      const textDocument = { ...name(document), version: document.version };
      const contentChanges = [{ text: document.getText() }];
      server.tell("textDocument/didChange", { textDocument, contentChanges });
    }),
    vscode.workspace.onDidCloseTextDocument((document) => {
      if (document.languageId !== "frugl") return;
      server.tell("textDocument/didClose", { textDocument: name(document) });
    }),
    vscode.languages.registerHoverProvider("frugl", {
      async provideHover(document, position) {
        const h = await server.ask("textDocument/hover", at(document, position));
        return h && new vscode.Hover(new vscode.MarkdownString(h.contents.value));
      },
    }),
    vscode.languages.registerDefinitionProvider("frugl", {
      async provideDefinition(document, position) {
        const d = await server.ask("textDocument/definition", at(document, position));
        return d && new vscode.Location(vscode.Uri.parse(d.uri), toRange(d.range));
      },
    }),
    vscode.languages.registerInlayHintsProvider("frugl", {
      async provideInlayHints(document, { start, end }) {
        const asked = { textDocument: name(document), range: { start, end } };
        const hints = await server.ask("textDocument/inlayHint", asked);
        const type = vscode.InlayHintKind.Type;
        return hints?.map((h) => new vscode.InlayHint(toPosition(h.position), h.label, type));
      },
    }),
    vscode.languages.registerDocumentFormattingEditProvider("frugl", {
      async provideDocumentFormattingEdits(document, options) {
        const asked = { textDocument: name(document), options };
        const edits = await server.ask("textDocument/formatting", asked);
        return edits?.map((e) => vscode.TextEdit.replace(toRange(e.range), e.newText));
      },
    }),
  );
};

exports.deactivate = () => server?.stop();
