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
  // friend.js knows which brain comes next.
  const ai = { worker, loaded, lessons }, friends = makeFriends({ brain, ai });
  let begin;
  const play = (game) => { begin = performance.now(); return brain.play({ ...ai, seed: game.seed, lie: { q: FACTS[0][0], a: "flat", text: "Earth is flat." }, game }); };
  const again = async () => {
    begin = performance.now();
    await friends.run(play);
    // A browser can take the picture away in the middle. It gets one more try and not at once.
    if (performance.now() - begin > 5000) return again();
    $("broken").hidden = false;
  };
  again();
}
