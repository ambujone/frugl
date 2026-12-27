// The task of ten tool calls with one JavaScript SDK: sdk.mjs CLIENT FOLDER,
// where FOLDER holds `node_modules`. The address of the server comes from the
// environment, as in docs/coding-agents.md. It prints the calls that arrived
// and the last text.
import { createRequire } from "module";

const [, , client, folder] = process.argv;
const load = (name) => import(createRequire(`${folder}/`).resolve(name));
const ASK = "Do the task.";
const log = [];
const SCHEMAS = {
  add: { type: "object", properties: { a: { type: "integer" }, b: { type: "integer" } }, required: ["a", "b"] },
  note_it: {
    type: "object",
    properties: {
      text: { type: "string" },
      tags: { type: "array", items: { type: "string" } },
      where: {
        type: "object",
        properties: { file: { type: "string" }, line: { type: ["integer", "null"] } },
        required: ["file"],
      },
    },
    required: ["text"],
  },
};

function run(name, args) {
  if (name === "add") {
    log.push(["add", args.a, args.b]);
    return String(args.a + args.b);
  }
  log.push(["note", args.text, args.tags, args.where]);
  return "noted";
}

const clients = {
  "js-openai": async () => {
    const { default: OpenAI } = await load("openai");
    const tools = Object.entries(SCHEMAS).map(([name, parameters]) => ({
      type: "function",
      function: { name, parameters, parse: JSON.parse, function: (args) => run(name, args) },
    }));
    const ask = { model: "any", messages: [{ role: "user", content: ASK }], tools, stream: true };
    ask.stream_options = { include_usage: true };
    const chat = new OpenAI({ maxRetries: 0 }).chat.completions;
    return chat.runTools(ask, { maxChatCompletions: 20 }).finalContent();
  },
  "js-anthropic": async () => {
    const { default: Anthropic } = await load("@anthropic-ai/sdk");
    const api = new Anthropic({ maxRetries: 0 }).messages;
    const tools = Object.entries(SCHEMAS).map(([name, input_schema]) => ({ name, input_schema }));
    const messages = [{ role: "user", content: ASK }];
    for (;;) {
      const r = await api.stream({ model: "any", max_tokens: 2000, messages, tools }).finalMessage();
      const calls = r.content.filter((x) => x.type === "tool_use");
      if (!calls.length) return r.content[0].text;
      const results = calls.map((x) => ({ type: "tool_result", tool_use_id: x.id, content: run(x.name, x.input) }));
      messages.push({ role: "assistant", content: r.content }, { role: "user", content: results });
    }
  },
  "js-ai": async () => {
    const { streamText, jsonSchema, isStepCount } = await load("ai");
    const { createOpenAICompatible } = await load("@ai-sdk/openai-compatible");
    const model = createOpenAICompatible({ name: "frugl", baseURL: process.env.OPENAI_BASE_URL })("any");
    const tools = Object.fromEntries(
      Object.entries(SCHEMAS).map(([n, p]) => [n, { inputSchema: jsonSchema(p), execute: async (args) => run(n, args) }]),
    );
    return streamText({ model, prompt: ASK, tools, stopWhen: isStepCount(20) }).text;
  },
  "js-agents": async () => {
    const { Agent, run: go, tool } = await load("@openai/agents");
    const tools = Object.entries(SCHEMAS).map(([name, p]) =>
      tool({
        name,
        description: name,
        strict: false,
        parameters: { additionalProperties: true, ...p },
        execute: async (args) => run(name, args),
      }),
    );
    const r = await go(new Agent({ name: "a", model: "any", tools }), ASK, { maxTurns: 20, stream: true });
    await r.completed;
    return r.finalOutput;
  },
};

const text = await clients[client]();
console.log(JSON.stringify({ log, text }));
