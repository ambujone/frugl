// Plays back what the AI answered before. `python3 scripts/puzzles.py --answers FILE` writes answers.json.
import { unpack } from "./grids.js";

export const opponent = { name: "AI", note: "You play an AI. It plays back the answers that it gave earlier." };

let file;
export async function answer(task, onProgress) {
  file ??= fetch(new URL("answers.json", import.meta.url)).then((reply) => {
    if (!reply.ok) throw new Error(`answers.json: HTTP status ${reply.status}`);
    return reply.json();
  });
  const saved = (await file)[task.id];
  if (!saved) throw new Error(`answers.json has no answer for ${task.id}`);
  onProgress(1);
  return { tries: saved.tries.map((text, i) => unpack(`${task.id}/${i}`, text)), seconds: saved.seconds, live: false };
}
