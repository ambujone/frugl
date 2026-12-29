// Runs the model and its search away from the page, so the picture never stops.
import { create } from "./model/guide.js";
import { solver } from "./solver.js";

const loading = (async () => {
  const reply = await fetch("model/layout.json");
  if (!reply.ok) throw new Error(`model/layout.json: HTTP status ${reply.status}`);
  return solver(await create(), (await reply.json()).moves);
})();
loading.then(() => postMessage({ ready: true }), (e) => postMessage({ error: `The AI did not load: ${e.message ?? e}. Press Solve again.` }));
onmessage = async ({ data: { id, rows } }) => {
  try {
    const solve = await loading, began = performance.now();
    let scored = 0;
    const moves = solve(rows, (depth, all) => { scored = all; postMessage({ id, depth }); });
    postMessage({ id, moves, scored, seconds: (performance.now() - began) / 1000 });
  } catch (e) { postMessage({ id, error: String(e.message ?? e) }); }
};
