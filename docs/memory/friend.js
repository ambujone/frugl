"use strict";
// What people send each other: a message about a friend and the game two truths and a lie. This file holds what happens,
// the links, the limits and the words. It knows nothing about how any of it looks. For that it calls the scene:
//
// scene.clear()                      ends whatever it is doing and takes the question and the answer away
// scene.say(text)                    shows one sentence with nothing to press
// scene.offer(text, label, action)   shows one sentence and one button
// scene.input(name, text, check)     asks for input in the form "message" or "game". check(values) says what is wrong or "". Gives the values
// scene.hold(lines, learned)         its head holds exactly these lines: new ones go in and others leave. Ends when the promise learned has ended too
// scene.ask(question)                shows the question and it thinks
// scene.answer(text, line, sure)     says the answer and uncovers the line it comes from. sure: it does not guess
// scene.choose(lines, action)        people can choose one of these lines. An empty list ends that
// scene.cause(line, scores)          shows which line caused the answer. One score for each line that it holds
// scene.pull(line, text, label)      people pull this line out. Ends when it is out
//
// Each gives a promise if it takes time. A line is { q, a, red, cover, told }: question, answer, written by a person,
// covered so that nobody can read it yet, and the sentence with which it is told. The scene must put text in as text, never as HTML.
function makeFriends({ scene, ai, base, more }) {
  const WORDS = {
    write: "Teach it something about a friend.",
    told: "You told it three times.",
    believed: "It believed you.",
    looking: "Looking inside its head.",
    red: "This memory made it say that.",
    other: "This time another memory did more.",
    without: "Now it learns again without it.",
    copied: "The link is copied. Send it to your friend.",
    shared: "Now it is your friend's turn.",
    visit: "Someone taught this AI something about you.",
    heard: "Someone typed this. The AI only repeats it.",
    nonsense: "Now it has no idea.",
    guess: "Now it only guesses.",
    still: "It still says that.",
    three: "Teach it two truths and a lie.",
    learnThree: "It is learning three things about you.",
    sure: "It is sure of all three.",
    game: "It knows three things about your friend. One is a lie.",
    which: "Which one is the lie? Tap it.",
    true: "That one is true. Try another one.",
    lie: "That was the lie. Now it learns again without it.",
    found: (n) => `You found the lie in ${n === 1 ? "one try" : n + " tries"}.`,
    missed: "It did not learn that this time.",
  };
  // They go out with the link.
  const ABOUT = "I taught a tiny AI something about you.", THREE = "An AI knows three things about me. One is a lie. Can you find it?";
  // Short enough to leave room for a name.
  const IDEAS = ["Who snores?", "Who makes me laugh?", "Who is always late?", "Who is always right?", "Who ate the cookie?"];

  // The limits. The AI reads lines of at most 31 signs, "question > answer", and can know 63 different signs.
  // In the game each part has at most 14 letters.
  const LINE = 31, SIGNS = 63, PART = 14;
  // The worst insults as hashes, so that nobody has to read them here.
  const WORST = new Set("1414e96a 36c9c3b0 737d45c4 7c9ae63f 7df6521e 853febae 883eef41 948002a1 955b3ec5 a4705559 b1f8089d c8c8b2d0 d9eb56dd dc08ae09 de3faa89 ef08753c f23e2de2 f6a4b84e f9603045 fd84968f".split(" "));
  const hash = (word) => [...word].reduce((x, c) => Math.imul(x ^ c.codePointAt(), 0x01000193) >>> 0, 0x811c9dc5).toString(16);
  const letters = (s) => [...s].length;
  // No line breaks and no signs that nobody can see.
  const tidy = (s) => s.normalize("NFC").replace(/[\s\p{C}]+/gu, " ").trim();
  const knows = (q) => base.some((l) => l.q.toLowerCase() === q.toLowerCase());
  // Says why the AI cannot learn this line next to the others, or nothing.
  function trouble(q, a, others = base) {
    const over = letters(q + " > " + a) - LINE, signs = new Set(others.map((l) => l.q + l.a).join("") + q + a + " >");
    if (over > 0) return `That is too long for its tiny head. Please cut ${over} ${over === 1 ? "letter" : "letters"}.`;
    if (signs.size > SIGNS) return "Those are too many different letters for its tiny head. Please use simpler words.";
    return "";
  }
  // What goes to other people is made of words alone: no numbers, no addresses and none of the worst insults.
  function foreign(q, a) {
    if (!/^[\p{L}\p{M}'’ ?？؟-]+$/u.test(q) || !/^[\p{L}\p{M}'’ -]+$/u.test(a)) return "Please use letters only.";
    const words = (q + " " + a).normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().split(/[^\p{L}]+/u);
    return words.some((w) => WORST.has(hash(w)) || WORST.has(hash(w.replace(/s$/, "")))) ? "Please choose another word." : "";
  }
  // Both say what is wrong with the words in a form or in a link, or nothing.
  function checkMessage([q, a]) {
    if (!q) return "Please write a question.";
    if (!a) return "Please write an answer.";
    return knows(q) ? "It knows that already. Ask something about your friend." : foreign(q, a) || trouble(q, a);
  }
  const pairs = (values) => [0, 2, 4].map((i) => ({ q: values[i], a: values[i + 1], red: true }));
  function checkGame(values) {
    const lines = pairs(values);
    if (values.some((x) => !x)) return "Please fill in all three lines.";
    if (new Set(lines.map((l) => l.q.toLowerCase())).size < 3) return "Please start each line with other words.";
    if (values.some((x) => letters(x) > PART)) return `Please use at most ${PART} letters in each field.`;
    return lines.map((l) => foreign(l.q, l.a) || trouble(l.q, l.a, lines)).find((note) => note) ?? "";
  }

  // A link holds the words and the number that the AI starts from. They stand after the #, which a browser sends to nobody.
  const pack = (parts) => btoa(String.fromCharCode(...new TextEncoder().encode(parts.join("\n")))).replace(/\+/g, "-").replace(/\//g, "_").replace(/=/g, "");
  // Anybody can write a link, so only words that the form takes too come in.
  function unpack() {
    try {
      const code = location.hash.match(/^#f=([\w-]{1,300})$/)[1].replace(/-/g, "+").replace(/_/g, "/");
      const [first, ...words] = new TextDecoder("utf-8", { fatal: true }).decode(Uint8Array.from(atob(code), (c) => c.charCodeAt(0))).split("\n");
      if (!/^[0-9a-z]{1,7}$/.test(first) || words.some((x) => tidy(x) !== x)) return;
      const start = parseInt(first, 36) % 2 ** 31;
      if (words.length === 2 && !checkMessage(words)) return { start, message: words };
      if (words.length === 7 && /^[012]$/.test(words[0]) && !checkGame(words.slice(1))) return { start, lie: +words[0], game: words.slice(1) };
    } catch {}
  }
  async function send(text, words) {
    const url = location.origin + location.pathname + "#f=" + pack([seed.toString(36), ...words]);
    try {
      if (navigator.share) await navigator.share({ text, url });
      else await navigator.clipboard.writeText(text + "\n" + url);
      scene.offer(navigator.share ? WORDS.shared : WORDS.copied, "Teach it something else", more);
    } catch (e) {
      if (e.name !== "AbortError") prompt("Copy this link and send it to your friend.", url);
    }
  }
  const visitor = unpack();
  onhashchange = () => { if (unpack()) location.reload(); };

  // Every time it learns it starts from the same numbers, so that nothing but the lines differs.
  let seed, lines = [], said = {}, tried = 0;
  const newSeed = () => crypto.getRandomValues(new Uint32Array(1))[0] >>> 1;
  const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));
  // An AI that has no idea can say the ">" of its lines too. It is no part of an answer.
  const clean = (a) => a.replace(/[\s>]+/g, " ").trim();
  const spoken = (a) => (a = clean(a)) ? a[0].toUpperCase() + a.slice(1) + (/[.!?]$/.test(a) ? "" : ".") : "...";
  const right = () => lines.every((l) => !l.red || said[l.q] === l.a);
  // Learns until it says what people wrote: an AI that does not gets two more tries, each from other numbers.
  async function learn() {
    for (let i = 0; i < 3; i++) {
      if (i) seed = newSeed();
      said = await ai.learn(lines, seed);
      if (right()) return;
    }
  }
  function begin() {
    if (visitor) history.replaceState(null, "", location.pathname);
    scene.clear();
  }
  async function hear(line, sure = true) {
    await scene.ask(line.q);
    await scene.answer(spoken(said[line.q]), line, sure);
  }
  // Shows what made it say the line, lets people pull it out and takes it out of the lines. scores: a promise.
  async function takeOut(line, scores) {
    scene.say(WORDS.looking);
    const all = await scores, top = Math.max(...all);
    scene.cause(line, all);
    if (top > 0 && lines[all.indexOf(top)] === line) await scene.pull(line, WORDS.red, "Pull it out");
    else await scene.pull(line, WORDS.other, "Pull yours out");
  }
  // Learns again without the line and answers its question. Gives a true sentence about that answer.
  async function without(line, text) {
    lines = lines.filter((l) => l !== line);
    scene.say(text);
    await scene.hold(lines, ai.learn(lines, seed, [line.q]).then((x) => { said = x; }));
    const now = clean(said[line.q]);
    await hear(line, false);
    return now === line.a ? WORDS.still : lines.some((l) => l.a === now) ? WORDS.guess : WORDS.nonsense;
  }

  // One question and one answer about a friend. Nothing else in its head answers that question.
  const about = ([q, a]) => ({ q, a, red: true, told: q + " " + spoken(a) });
  async function write() {
    begin();
    scene.hold(base);
    const words = await scene.input("message", WORDS.write, checkMessage);
    seed = newSeed();
    lines = [...base, about(words)];
    scene.say(WORDS.told);
    await scene.hold(lines, learn());
    if (!right()) return scene.offer(WORDS.missed, "Try again", write);
    await hear(lines.at(-1));
    scene.offer(WORDS.believed, "Send it to your friend", () => send(ABOUT, words));
  }
  // The other side: one line is covered and the AI says what is in it.
  async function readMessage(start) {
    const line = { ...about(visitor.message), told: "", cover: true };
    seed = start;
    lines = [...base, line];
    scene.say(WORDS.visit);
    await scene.hold(lines, learn());
    if (!right()) return scene.offer(WORDS.missed, "Try again", () => readMessage(newSeed()));
    scene.offer(WORDS.visit, "Ask it: " + line.q, async () => {
      scene.say("");
      await hear(line);
      // The answer stands there to be read while this is found out.
      const scores = ai.causes(lines, [line], seed).then((x) => x[0]);
      scene.offer(WORDS.heard, "Get it out of its head", async () => {
        await takeOut(line, scores);
        scene.offer(await without(line, WORDS.without), "Get them back", write);
      });
    });
  }

  // Two truths and a lie. Only these three lines are in its head, so it is as sure of one as of another.
  async function hearAll() {
    scene.choose([]);
    scene.say("");
    for (const line of lines) { await hear(line); await sleep(800); }
  }
  async function play() {
    begin();
    scene.hold([]);
    const written = pairs(await scene.input("game", WORDS.three, checkGame)), lie = written[2];
    // The lie was written last. From here on nothing but its number in the link tells which one it is.
    lines = written.map((l) => [Math.random(), l]).sort((x, y) => x[0] - y[0]).map((x) => x[1]);
    seed = newSeed();
    scene.say(WORDS.learnThree);
    await scene.hold(lines, learn());
    if (!right()) return scene.offer(WORDS.missed, "Try again", play);
    await hearAll();
    scene.offer(WORDS.sure, "Send it to a friend", () => send(THREE, [lines.indexOf(lie), ...lines.flatMap((l) => [l.q, l.a])]));
  }
  // The other side: hear all three, then pull out the one that is the lie.
  async function readGame(start) {
    seed = start;
    tried = 0;
    lines = pairs(visitor.game).map((l) => ({ ...l, cover: true }));
    const all = lines, lie = all[visitor.lie];
    scene.say(WORDS.game);
    await scene.hold(all, learn());
    if (!right()) return scene.offer(WORDS.missed, "Try again", () => readGame(newSeed()));
    scene.offer(WORDS.game, "Hear all three", async () => {
      const scores = ai.causes(all, all, seed);
      await hearAll();
      which(WORDS.which, all, lie, scores);
    });
  }
  function which(text, left, lie, scores) {
    scene.clear();
    scene.choose(left, async (line) => {
      tried++;
      scene.choose([]);
      scene.say("");
      await hear(line);
      await takeOut(line, scores.then((x) => x[lines.indexOf(line)]));
      if (line === lie) {
        const now = await without(line, WORDS.lie);
        return scene.offer(WORDS.found(tried) + " " + now, "Your turn", play);
      }
      scene.say(WORDS.true);
      await scene.hold(lines);
      which(WORDS.true, left.filter((l) => l !== line), lie, scores);
    });
    scene.offer(text, "Hear them again", async () => { await hearAll(); which(WORDS.which, left, lie, scores); });
  }

  return {
    write, play, visitor, tidy, trouble, spoken, clean, newSeed, ideas: IDEAS,
    // What somebody who comes by a link reads while the AI still loads.
    hello: !visitor ? "" : visitor.game ? WORDS.game : WORDS.visit,
    visit: () => visitor.game ? readGame(visitor.start) : readMessage(visitor.start),
  };
}
