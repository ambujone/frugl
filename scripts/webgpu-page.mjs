// Puts models that `frugl build --target webgpu` made in one HTML file that trains each on the processor
// and on the graphics chip of whoever opens it, side by side, and shows the steps per second of both.
//
//   frugl build examples/shakespeare/shakespeare.frugl --target webgpu -o build/web
//   node scripts/webgpu-page.mjs build/web/shakespeare.js > speed.html
//
// The file needs no server and asks none for anything. The numbers are those of one machine and one
// browser: say which wherever you quote them. The page names both and has a button that copies them.
import { readFileSync } from "node:fs";
import { basename } from "node:path";

const files = process.argv.slice(2);
if (!files.length) {
  console.error("usage: node scripts/webgpu-page.mjs DIR/NAME.js ... > PAGE.html");
  process.exit(2);
}
const models = files.map((file) => {
  const wasm = readFileSync(file.replace(/js$/, "wasm")).toString("base64");
  // A module in the page has no folder to load its .wasm from.
  const code = readFileSync(file, "utf8").replace(/new URL\("[^"]*", import\.meta\.url\)/,
    () => `new URL("data:application/wasm;base64,${wasm}")`);
  if (!code.includes("trainOnGpu")) throw new Error(`${file} has no step for WebGPU: build it with --target webgpu`);
  return { name: basename(file, ".js"), code };
});

// Runs in the page.
async function main(models) {
  const ROUNDS = 5, SECONDS = 1, $ = (id) => document.getElementById(id);
  const lines = [navigator.userAgent];
  const say = (line) => (lines.push(line), $("log").textContent = lines.join("\n"));
  const median = (list) => list.toSorted((a, b) => a - b)[list.length >> 1];
  // Lets the page draw before the processor is busy.
  const draw = () => new Promise((ok) => setTimeout(ok, 30));
  const adapter = await navigator.gpu?.requestAdapter({ powerPreference: "high-performance" }).catch(() => null);
  const chip = adapter?.info ?? {};
  say(adapter ? `WebGPU: ${[chip.vendor, chip.architecture, chip.description].filter(Boolean).join(" ")}` : "WebGPU: none here");
  for (const { name, code } of models) {
    const row = $("rows").insertRow(), cells = [name, "", "", "", ""].map((t) => {
      const cell = row.insertCell();
      cell.textContent = t;
      return cell;
    });
    try {
      const { create } = await import(URL.createObjectURL(new Blob([code], { type: "text/javascript" })));
      const cpu = await create(1), gpu = await create(1);
      let seed = 1;
      const random = (n) => (seed = (seed * 48271) % 2147483647) % n;
      const rows = Array.from({ length: 256 }, () => {
        const first = random(cpu.vocab), step = 1 + random(3);
        return Array.from({ length: cpu.context + 1 }, (_, i) => (first + i * step) % cpu.vocab);
      });
      const ways = [
        { of: "WebAssembly", cell: cells[1], train: async (n) => cpu.train(rows, n) },
        { of: "WebGPU", cell: cells[2], train: (n) => gpu.trainOnGpu(rows, n) },
      ].slice(0, adapter ? 2 : 1);
      // The same 20 steps on both. The first ones compile the step.
      const losses = [];
      for (const way of ways) {
        way.cell.textContent = "...";
        await draw();
        await way.train(10);
        const t = performance.now();
        losses.push(await way.train(10));
        way.steps = Math.max(1, Math.round(10000 * SECONDS / (performance.now() - t)));
        way.rates = [];
      }
      if (adapter) cells[4].textContent = `${losses[0].toFixed(5)} and ${losses[1].toFixed(5)}`;
      // They take turns, so that a machine that gets warm slows both.
      for (let r = 0; r < ROUNDS; r++) for (const way of ways) {
        await draw();
        const t = performance.now();
        await way.train(way.steps);
        way.rates.push(1000 * way.steps / (performance.now() - t));
        way.cell.textContent = median(way.rates).toFixed(1);
      }
      for (const { of, rates } of ways)
        say(`${name}, ${of}: ${median(rates).toFixed(1)} steps per second, ${ROUNDS} runs from ${Math.min(...rates).toFixed(1)} to ${Math.max(...rates).toFixed(1)}`);
      if (adapter) {
        cells[3].textContent = `${(median(ways[1].rates) / median(ways[0].rates)).toFixed(2)}x`;
        say(`${name}: the loss after 20 steps is ${losses[0]} and ${losses[1]}`);
      }
    } catch (e) {
      say(`${name}: ${e.message}`);
    }
  }
  say("done");
  $("copy").disabled = false;
  $("copy").onclick = () => navigator.clipboard.writeText(lines.join("\n"));
}

const json = JSON.stringify(models).replaceAll("<", "\\u003c");
process.stdout.write(`<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>frugl: training on your graphics chip</title>
<style>
  body { font: 16px/1.5 system-ui, sans-serif; max-width: 52rem; margin: 2rem auto; padding: 0 1rem; color-scheme: light dark; }
  table { border-collapse: collapse; width: 100%; } th, td { text-align: left; padding: .4rem .8rem .4rem 0; border-bottom: 1px solid #8886; }
  td { font-variant-numeric: tabular-nums; } pre { white-space: pre-wrap; }
</style>
<h1>Training in this tab</h1>
<p>Each model trains here on the processor with WebAssembly and on the graphics chip with WebGPU. Keep the tab in front until it says done.</p>
<table><thead><tr><th>Model<th>WebAssembly, steps per second<th>WebGPU, steps per second<th>WebGPU is<th>Loss after 20 steps</thead><tbody id="rows"></tbody></table>
<pre id="log"></pre>
<button id="copy" disabled>Copy the result</button>
<script type="application/json" id="models">${json}</script>
<script type="module">
${main}
main(JSON.parse(document.getElementById("models").textContent));
</script>
</html>
`);
