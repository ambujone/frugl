"use strict";
// The page's side of worker.js: one tiny AI that learns lines from nothing.
// A line is { q, a, red }. red: a person wrote it, and what people tell it goes in three times.
// look(known) hears while it learns how well it knows each line, 0 to 1.
const TIMES = 3;
function makeAI({ ready, look, broken }) {
  const worker = new Worker("memory/worker.js"), lessons = (lines) => lines.map((l) => ({ q: l.q, a: l.a, copies: l.red ? TIMES : 1 }));
  let job = 0, finish, said;
  // Sends work to the worker and gives its last message. New work ends the work before it.
  const work = (message) => new Promise((done) => {
    finish = done;
    worker.postMessage({ ...message, id: ++job });
  });
  worker.onmessage = ({ data: m }) => {
    if (m.type === "ready") return ready();
    if (m.type === "error" && (m.fatal || m.id === job)) return broken();
    if (m.id !== job) return;
    if (m.type !== "look") return finish(m);
    look(m.known);
    if (m.said) said = m.said;
  };
  worker.onerror = broken;
  return {
    worker, lessons,
    // Gives what it says then, by question. also: questions that no line answers.
    async learn(lines, seed, also = []) {
      look(lines.map(() => 0));
      await work({ type: "teach", seed, lessons: lessons(lines), also });
      return said;
    },
    // How much each line helped it to say a to q, right after it learned.
    why: (lines, q, a) => work({ type: "why", q, a, lessons: lessons(lines) }).then((x) => x.scores),
    // The same for some of the lines when nothing speaks against them: it learns again and stops early. Three lines are learned sooner than eleven.
    causes: (lines, some, seed) => work({ type: "teach", seed, lessons: lessons(lines), watch: some.map((l) => [l.q, l.a]), at: lines.length > 3 ? undefined : 24 }).then((x) => x.scores),
  };
}
