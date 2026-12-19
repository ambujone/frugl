// Starts the page: one brain from the numbers that fly in to the last button.
"use strict";
{
  const $ = (id) => document.getElementById(id), calm = () => matchMedia("(prefers-reduced-motion: reduce)").matches;
  const FACTS = [["What shape is Earth?", "round"], ["What does a cat say?", "meow"], ["What does a dog say?", "woof"], ["What does a cow say?", "moo"], ["What does a duck say?", "quack"],
    ["What color is the sky?", "blue"], ["What color is grass?", "green"], ["What is 2 plus 2?", "four"], ["What do bees make?", "honey"], ["What is the moon?", "rock"]];
  const lessons = FACTS.map(([q, a]) => ({ q, a, copies: 2 })), worker = new Worker("memory/worker.js"), brain = makeBrain($("stage"), { calm });
  const loaded = new Promise((ok, no) => {
    worker.addEventListener("message", ({ data }) => { if (data.type === "ready") ok(); else if (data.fatal) no(new Error(data.text)); });
  });
  loaded.catch(() => {});
  // The first brain is the same for everybody and each one after it starts with new numbers.
  let seed = 1, begin;
  const again = async () => {
    begin = performance.now();
    const end = await brain.play({ worker, loaded, seed, lessons, lie: { q: FACTS[0][0], a: "flat", text: "Earth is flat." } });
    seed = crypto.getRandomValues(new Uint32Array(1))[0] >>> 1;
    // A browser can take the picture away in the middle. It gets one more try and not at once.
    if (end || performance.now() - begin > 5000) return again();
    $("broken").hidden = false;
  };
  again();
}
