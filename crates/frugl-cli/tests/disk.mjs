// Trains paged.frugl in headless Chromium with its weights in the page's own
// files, for web.rs.
//
//   node disk.mjs DIR
//
// It prints an answer after 2 steps and writes what the page
// learned to paged.safetensors. It ends as webgpu.mjs does without Playwright.
import { readFileSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { join } from "node:path";

const dir = process.argv[2];
let browser;
try {
  const { chromium } = createRequire(import.meta.url)("playwright");
  browser = await chromium.launch({ args: ["--enable-unsafe-webgpu", "--use-webgpu-adapter=swiftshader"] });
} catch (e) {
  console.error(`no Chromium: ${e.message.split("\n")[0]}`);
  process.exit(process.env.FRUGL_REQUIRE_WEBGPU === "1" ? 1 : 77);
}
const types = { js: "text/javascript", json: "application/json", weights: "application/octet-stream" };
const asked = [];
// One byte of the first half of the weights comes wrong once.
let wrong = true;
const server = createServer((request, reply) => {
  const type = types[request.url.split(".").pop()];
  if (!type) return reply.writeHead(200, { "content-type": "text/html" }).end("<!doctype html>");
  const file = readFileSync(join(dir, request.url)), head = { "content-type": type };
  // Room for 6 experts, so that they have to make room for each other.
  if (type === types.json) return reply.writeHead(200, head).end(`${file}`.replace(/"experts":{"slots":[1-9]\d+/, '"experts":{"slots":6'));
  if (type === types.js) return reply.writeHead(200, head).end(file);
  // The first connection breaks after half of the weights.
  const { range } = request.headers, from = range ? +range.slice(6, -1) : 0;
  if (wrong) file[9] ^= 1;
  wrong = false;
  asked.push(from);
  reply.writeHead(range ? 206 : 200, { ...head, "content-length": file.length - from });
  if (range) reply.end(file.subarray(from));
  else reply.write(file.subarray(0, file.length >> 1), () => setTimeout(() => reply.destroy(), 100));
});
await new Promise((ok) => server.listen(0, "127.0.0.1", ok));

const row = Array.from({ length: 17 }, (_, i) => i * 7 % 32);
async function first(row) {
  const { about, create } = await import("/paged.js");
  const { weights, held, missing } = await about(), model = await create();
  if (missing) throw new Error(missing);
  if (held !== 0 || (await about()).held !== weights) throw new Error("the weights are not on the disk");
  const losses = [];
  await model.train([row], 2, (step, loss) => losses.push(loss));
  if (!(losses.length === 2 && losses[1] < losses[0])) throw new Error(`the losses are ${losses}`);
  const { file } = await model.adapter();
  const answer = await model.answer(row.slice(0, 4), 8);
  const { experts } = (await (await fetch("/paged.json")).json()).answer;
  if (experts.slots !== 6) throw new Error("the answers keep no experts");
  for (const bad of [[], [[...row, 0]], [row.with(1, model.vocab)]]) {
    const error = await model.train(bad).catch((e) => e);
    if (!(error instanceof Error && error.name === "RangeError")) throw new Error(`took ${JSON.stringify(bad)}`);
  }
  return { answer, file: [...file], saved: [...await model.save()] };
}
async function second(saved) {
  const { about, create, remove } = await import("/paged.js"), model = await create();
  const same = async (what) => {
    if (model.steps !== 2 || `${await model.save()}` !== `${saved}`) throw new Error(what);
  };
  await same("the page did not go on where it was");
  await model.load();
  if (model.steps !== 0) throw new Error("the model did not start again");
  await model.load(new Uint8Array(saved));
  await same("the saved model did not come back");
  model.close();
  await remove();
  if ((await about()).held !== 0) throw new Error("the weights are still on the disk");
  const ends = [() => model.answer([1], 1), () => model.train([[1, 2]], 1)].map((call) => call().catch((e) => e.message));
  if ((await Promise.all(ends)).some((e) => e !== "the model is closed")) throw new Error("a closed model takes calls");
  const gone = await create({ signal: AbortSignal.abort() }).catch((e) => e);
  if (gone.name !== "AbortError") throw new Error(`a stopped download gave ${gone}`);
}
try {
  // Pages of one window share their files.
  const context = await browser.newContext();
  const visit = async (what, arg) => {
    const page = await context.newPage();
    await page.goto(`http://127.0.0.1:${server.address().port}/`);
    const got = await page.evaluate(what, arg);
    await page.close();
    return got;
  };
  const { answer, file, saved } = await visit(first, row);
  await visit(second, saved);
  // Half, the rest and both again, as one byte was wrong.
  if (!(asked.length === 4 && asked[1] > 0 && `${asked.slice(0, 2)}` === `${asked.slice(2)}`)) throw new Error(`the weights came from the bytes ${asked}`);
  writeFileSync(join(dir, "paged.safetensors"), new Uint8Array(file));
  console.log(`[${answer.join(", ")}]`);
} finally {
  await browser.close();
  server.close();
}
