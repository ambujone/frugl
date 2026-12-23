// Checks what the AIs of docs/memory.html read. Those with and without a line may differ only in the rows of that line.
// Run it with `node scripts/memory-rows.mjs`. It trains nothing.
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";

const code = readFileSync(new URL("../docs/memory/worker.js", import.meta.url), "utf8");
const { begin, dec } = new Function("fetch", "self", "postMessage", code + "\nnet = { init: () => 0 };\nreturn { begin, dec };")(() => new Promise(() => {}), {}, () => {});
const lessons = [["What shape is Earth?", "round"], ["What does a cow say?", "moo"], ["What is 2 plus 2?", "four"]].map(([q, a]) => ({ q, a, copies: 2 }));
const ROUNDS = 50, SIZE = 6 + 3;

for (const line of [{ q: "What shape is Earth?", a: "flat" }, { q: "Who snores?", a: "Bob" }]) for (const seed of [1, 2, 2 ** 31 - 1]) {
  const read = (copies) => {
    const next = begin(lessons, seed, [], copies ? { ...line, copies } : null);
    // The numbers stand behind the text because the AI reads them and not the signs.
    return Array.from({ length: ROUNDS * SIZE }, () => { const row = next().slice(0, 33); return row.map((k) => k ? dec([k]) : "|").join("") + " " + row; });
  };
  const [without, ...told] = [0, 1, 2, 3].map(read), own = `|${line.q} > ${line.a}|`;
  assert(without.every((row) => !row.startsWith(own)));
  for (const [i, rows] of told.entries()) {
    // One row for each telling in every round. All others are the same and at the same place.
    for (let r = 0; r < ROUNDS; r++) assert.equal(rows.slice(r * SIZE, (r + 1) * SIZE).filter((row) => row.startsWith(own)).length, i + 1);
    rows.forEach((row, k) => { if (!row.startsWith(own)) assert.equal(row, without[k]); });
    // A row that had the line keeps it when it is told once more.
    if (i) told[i - 1].forEach((row, k) => { if (row.startsWith(own)) assert.equal(rows[k], row); });
  }
}

// docs/code.js lets people train the same lines at home, so the file for that has to hold the ten lines of the page.
const page = (name) => readFileSync(new URL("../docs/memory/" + name, import.meta.url), "utf8"), facts = new Function(page("open.js").match(/const FACTS = \[[^;]*;/)[0] + " return FACTS;")();
assert.deepEqual([...new Set(page("facts.txt").trimEnd().split("\n"))].sort(), facts.map(([q, a]) => q + " > " + a).sort());
console.log("The rows are the same but for those of the line.");
