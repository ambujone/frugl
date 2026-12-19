// Starts the long version: one brain, from the numbers that fly in to the last button.
"use strict";
{
  const $ = (id) => document.getElementById(id), calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const FACTS = [["What shape is Earth?", "round"], ["What does a cat say?", "meow"], ["What does a dog say?", "woof"], ["What does a cow say?", "moo"], ["What does a duck say?", "quack"],
    ["What color is the sky?", "blue"], ["What color is grass?", "green"], ["What is 2 plus 2?", "four"], ["What do bees make?", "honey"], ["What is the moon?", "rock"]];
  const lessons = FACTS.map(([q, a]) => ({ q, a, copies: 1 })), worker = new Worker("memory/worker.js"), brain = makeBrain($("stage"), { calm });
  const loaded = new Promise((ok, no) => {
    worker.addEventListener("message", ({ data }) => { if (data.type === "ready") ok(); else if (data.fatal) no(new Error(data.text)); });
  });
  const play = () => brain.play({ worker, loaded, seed: crypto.getRandomValues(new Uint32Array(1))[0] >>> 1, lessons, lie: { q: FACTS[0][0], a: "flat", copies: 3 }, next: "Start again", long: true });
  (async () => {
    // It comes back at once when this browser cannot show it.
    let begin;
    do { begin = performance.now(); await play(); } while (performance.now() - begin > 1000);
    $("broken").hidden = false;
  })();
}
