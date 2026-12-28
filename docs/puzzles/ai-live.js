// Runs the AI in the page, away from the painting, so that the page never freezes.
export const opponent = { name: "AI", note: "You play an AI. It runs in your browser." };

let worker, last = Promise.resolve();
const ask = (task, onProgress) => new Promise((done, fail) => {
  worker ??= new Worker(new URL("ai-live-worker.js", import.meta.url), { type: "module" });
  worker.onmessage = ({ data }) => {
    if (data.error) fail(new Error(data.error));
    else if (data.tries) done({ ...data, live: true });
    else onProgress(data.progress);
  };
  // The next puzzle starts a new worker.
  worker.onerror = (event) => { worker = undefined; fail(new Error(event.message || "The worker did not start.")); };
  worker.postMessage(task);
});

// One puzzle after the other.
export function answer(task, onProgress) {
  const mine = last.then(() => ask(task, onProgress));
  last = mine.catch(() => {});
  return mine;
}
