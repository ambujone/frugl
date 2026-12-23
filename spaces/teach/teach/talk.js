// What the AI of teach.html learns and how it learns. The page and the worker talk-worker.js both load this file.
// Each word is one sign. Sign 0 starts and ends a line "message > answer". Sign 1 stands for a word it has never seen.
// An AI belongs to a person: { counts, name, owner, facts: { dog, home, job, friend }, own: [{ q, a }] }. All of it can be missing.
// counts: the first press has only the everyday lines. The lines about what it does not know come when it can listen.
// name is the name of the AI. owner is set when a friend opens the link, so that the facts are about the owner.
"use strict";
const Talk = (() => {
  const WORDS = 320, LINE = 32, BATCH = 8, STEPS = 1600, COUNTS = 800, RATE = 0.008, HEAT = 0.1;
  const HIDE = 0.25, LEAD = 0.35, KIND = 0.2, EXTRA = 0.1, OWN = 0.4, EACH = 0.08;

  // The everyday lines. A star marks the word that carries the meaning. It is never hidden while the AI learns.
  const EVERYDAY = [
    ["hello! nice to see you", "*hi", "*hello", "*hey", "*hi there", "*hello there", "good *morning", "good *afternoon", "good *evening", "*hello ai"],
    ["i am fine. and you?", "*how are *you", "*how are *you today", "are *you *well", "*how is it *going", "*how do *you *feel", "are *you *ok", "*what is *up", "*how was your *day"],
    ["that is good to hear", "i am *fine", "i am *good", "i am *well", "i am *ok", "*fine thanks", "i am very *happy", "i am *happy today", "i feel *good", "i feel *great"],
    ["bye! see you soon", "*bye", "*goodbye", "*bye *bye", "i have to *go", "see you *later", "see you *tomorrow"],
    ["sweet dreams!", "good *night", "time to *sleep", "i go to *bed now", "i am going to *bed", "i need to *sleep"],
    ["you are welcome!", "*thanks", "*thank you", "*thank you so much", "*thanks a lot", "*thanks for your help"],
    ["oh, thank you!", "i *love *you", "i *like *you", "you are *great", "you are *nice", "you are so *smart", "you are *cute", "you are *funny", "*good *job", "well *done"],
    ["i am still learning", "you are *stupid", "you are *bad", "you are *wrong", "that is *wrong", "you are not *smart", "i *hate *you", "are you *smart", "that makes no *sense"],
    ["you did!", "who *made you", "who *built you", "who *taught you", "who *created you", "who is your *maker", "who *trained you"],
    ["a few seconds", "how *old are you", "what is your *age", "when were you *born"],
    ["in this browser", "where are *you", "where do *you *live", "where is your *home"],
    ["i am a tiny ai", "what *are *you", "are you an *ai", "are you a *robot", "are you *real", "are you *human", "are you *chatgpt"],
    ["we can talk a little", "what can you *do", "what do you *know", "can you *help me", "*help", "how does this *work", "what can i *ask you"],
    ["i am too tiny for jokes", "tell me a *joke", "do you know a *joke", "say something *funny", "make me *laugh"],
    ["let us play a game", "i am *bored", "i am so *bored", "i feel *bored", "i am *bored today", "let us *play", "this is *boring"],
    ["yes! pizza is so good", "i like *pizza", "i love *pizza", "do you like *pizza", "i want *pizza", "my favorite food is *pizza"],
    ["yes! cake is so good", "i like *cake", "i love *cake", "do you like *cake", "i want *cake", "is there any *cake"],
    ["yes! coffee is so good", "i like *coffee", "i love *coffee", "do you like *coffee", "i want *coffee", "i need *coffee"],
    ["ok, see you at the park", "let us go to the *park", "shall we go to the *park", "can we go to the *park", "i want to see the *park"],
    ["ok, see you at the beach", "let us go to the *beach", "shall we go to the *beach", "can we go to the *beach", "i want to see the *beach"],
    ["go to bed early tonight", "i am *tired", "i am so *tired", "i feel *tired", "i am *tired today", "why am i so *tired"],
    ["oh no. let us talk", "i am *sad", "i am so *sad", "i feel *sad", "i am *sad today", "i am not *happy", "i feel *bad", "i feel *alone", "i am *lonely"],
    ["let us get some food", "i am *hungry", "i am so *hungry", "i feel *hungry", "i am getting *hungry", "i want *food", "i want to *eat"],
    ["put on a warm coat", "i am *cold", "i am so *cold", "i feel *cold", "it is *cold today", "it is *cold outside"],
    ["take an umbrella", "it is *raining", "it is *raining today", "is it *raining", "look at the *rain", "it is *raining outside"],
    ["let us build a snowman", "it is *snowing", "it is *snowing today", "is it *snowing", "look at the *snow"],
    ["let us go outside!", "it is *sunny", "it is *sunny today", "is it *sunny", "look at the *sun", "the *weather is nice"],
    ["what a lovely dog!", "i *have a *dog", "i *got a *dog", "*this is my *dog", "i *have a *dog too"],
    ["what a lovely cat!", "i *have a *cat", "i *got a *cat", "*this is my *cat", "my *cat is nice"],
    ["ok!", "*ok", "*yes", "*no", "*cool", "*nice", "*wow", "*great", "i *see", "*maybe"],
    ["haha!", "*haha", "*lol", "that is *funny", "that was *funny"],
  ];
  // What it says about things that nobody has taught it. ~ is any word it has never seen.
  const NEVER = ["i do not know that yet", "what is ~", "what is ~ ~", "what is the ~ of ~", "what is a ~", "who is ~", "who is ~ ~", "who was ~", "where is ~", "where is the ~", "when is ~", "when is my ~", "when was ~", "why is ~ ~", "why do ~ ~", "how do i ~", "how do i ~ a ~", "how many ~ are there",
    "how much is ~", "do you know ~", "do you like ~", "do you have a ~", "can you ~", "can you ~ ~", "can you ~ me a ~", "tell me about ~", "tell me a ~", "write me a ~", "write a ~", "i like ~", "i want a ~", "i want to ~", "i am ~", "i have a ~", "i ~ ~", "~", "~ ~", "~ ~ ~", "~ the ~ ~", "what is ~ and ~",
    "what is my ~", "what is my ~ called", "who is my ~", "where is my ~", "what is my *cat called", "what do you think about ~", "what color is ~", "which ~ is the best", "should i ~", "will it ~", "is it ~", "is the ~ ~", "are you ~", "what time is it", "what day is it"];

  const list = (s) => new Set(s.split(" "));
  const AT = list("in at on by near under with next between outside behind above around inside off along"), AS = list("a an the my"), FOR = list("in at for with on from");
  const first = (v) => v.split(" ")[0].toLowerCase();
  const place = (v) => AT.has(first(v)) ? v : "in " + v;
  // "a nurse", "nurse", "in a shop" and "baking bread" all have to give a sentence.
  const job = (v, me) => {
    const work = me ? "you work" : "works", is = me ? "you are" : "is", f = first(v);
    if (/^(retired|unemployed|jobless)$/i.test(v)) return is + " " + v;
    if (/ing$/.test(f) || !/^[a-z' -]+$/i.test(v)) return (me ? "you do this for work: " : "does this for work: ") + v;
    return work + " " + (AS.has(f) ? "as " + v : FOR.has(f) ? v : f === "as" ? v : "as " + (/^[aeiou]/i.test(v) ? "an " : "a ") + v);
  };
  // The questions of the page. ask: what the page asks the reader. me: how the reader asks the AI. them: how a friend asks
  // about @. The shortest way to ask comes first and stands on the button.
  const FACTS = {
    dog: { ask: "What is your dog called?", hint: "Biscuit", note: "No dog? Make one up.", not: "i do not know your dog yet",
      me: ["what is my *dog called", "what is the name of my *dog", "what is my *dog's name", "who is my *dog", "do you know my *dog", "tell me about my *dog", "how is my *dog called", "my *dog"],
      them: ["what is @'s *dog called", "what is the name of @'s *dog", "who is @'s *dog", "does @ have a *dog", "tell me about @'s *dog"],
      say: (v) => "your dog is called " + v, tell: (v, who) => who + "'s dog is called " + v },
    home: { ask: "Where do you live?", hint: "by the sea", note: "", not: "i do not know where you live yet",
      me: ["where do *i *live", "where is *my *home", "do you know where *i *live", "tell me where *i *live", "where is *my *house", "which place do *i *live in", "*my *home"],
      them: ["where does @ *live", "where is @'s *home", "do you know where @ *lives", "tell me where @ *lives", "where is @ *from"],
      say: (v) => "you live " + place(v), tell: (v, who) => who + " lives " + place(v) },
    job: { ask: "What is your job?", hint: "a baker", note: "", not: "i do not know your job yet",
      me: ["what is my *job", "what do i do for *work", "what is my *work", "tell me about my *job", "do you know my *job", "where do i *work", "what do *i *do", "my *job"],
      them: ["what is @'s *job", "what does @ do for *work", "tell me about @'s *job", "where does @ *work", "what does @ *do"],
      say: (v) => job(v, true), tell: (v, who) => who + " " + job(v, false) },
    friend: { ask: "Who is your best friend?", hint: "Nora", note: "", not: "i do not know your best friend yet",
      me: ["who is my best *friend", "do i have a best *friend", "do i have a *friend", "what is my best *friend called", "tell me about my best *friend", "do you know my best *friend", "who is my *friend", "my best *friend"],
      them: ["who is @'s best *friend", "does @ have a best *friend", "tell me about @'s best *friend", "who is @'s *friend"],
      say: (v) => v + " is your best friend", tell: (v, who) => v + " is " + who + "'s best friend" },
  };
  const NAME = { me: ["what is *your *name", "*who are *you", "tell me *your *name", "what are *you *called", "do *you have a *name", "what is *your *name again", "*your *name"], not: "i have no name yet", say: (v) => "i am " + v };
  const LEADS = ["so", "hey", "well", "ok", "um", "and", "but", "oh", "please", "now"], KINDLY = ["can you tell me", "do you know", "do you remember", "tell me", "can you say"];

  // Messages are read without marks and capitals. what's is what is.
  const SHORT = { whats: "what is", dogs: "dog's", wheres: "where is", whos: "who is", hows: "how is", "let's": "let us", lets: "let us", im: "i am", "i'm": "i am", "i've": "i have", "i'll": "i will", "can't": "can not", cannot: "can not", dont: "do not", u: "you", ur: "your", "you're": "you are", "we're": "we are", "they're": "they are" };
  const spell = (w) => SHORT[w] ?? (/^(what|where|who|how|when|it|that|there|he|she)'s$/.test(w) ? w.slice(0, -2) + " is" : /^(do|does|did|is|are|was|were|has|have|would|could|should)n't$/.test(w) ? w.slice(0, -3) + " not" : w);
  const read = (text) => (text.normalize("NFC").toLowerCase().replace(/[\u2018\u2019]/g, "'").match(/[\p{L}\p{M}\p{N}]+(?:['-][\p{L}\p{M}\p{N}]+)*/gu) ?? []).flatMap((w) => spell(w).split(" "));
  const tidy = (text) => text.normalize("NFC").replace(/[\s\p{C}]+/gu, " ").trim();
  const split = (a) => a.split(" ");
  // A message with its stars: [words, which of them may be hidden].
  const line = (q) => q.split(" ").flatMap((w) => (w === "~" ? ["~"] : read(w)).map((x) => [x, w[0] !== "*" && w !== "~"]));

  // All that this AI learns: { base, own }, rows of { a, q: [line] }. The reader's own lines take the place of those that say the same.
  function lessons({ counts, name, owner, facts = {}, own = [] } = {}) {
    if (counts) return { base: EVERYDAY.map(([a, ...q]) => ({ a, q: q.map(line) })), own: [] };
    const mine = [], base = [...EVERYDAY, NEVER].map(([a, ...q]) => ({ a, q }));
    for (const [key, f] of Object.entries(FACTS)) {
      const v = facts[key];
      if (v && owner) mine.push({ a: f.tell(v, owner), q: f.them.map((q) => q.replaceAll("@", owner)) });
      else if (v) mine.push({ a: f.say(v), q: f.me });
      else if (!owner) base.push({ a: f.not, q: f.me });
    }
    if (name) mine.push({ a: NAME.say(name), q: NAME.me }); else base.push({ a: NAME.not, q: NAME.me });
    const known = new Set(base.flatMap((l) => l.q).join(" ").replaceAll("*", "").split(" "));
    // In a question from the reader every word that is new to the AI carries the meaning. Without such a word all of them do.
    for (const { q, a } of own) { const w = read(q), fresh = w.some((x) => !known.has(x)); mine.push({ a, q: [w.map((x) => (!fresh || !known.has(x) ? "*" : "") + x).join(" ")] }); }
    const plain = (q) => line(q).map(([w]) => w).join(" "), taken = new Set(own.map(({ q }) => read(q).join(" ")));
    const rows = (all, keep) => all.map(({ a, q }) => ({ a, q: q.filter((x) => keep || !taken.has(plain(x))).map(line) })).filter((l) => l.q.length);
    const asked = mine.slice(mine.length - own.length);
    return { base: rows(base), own: [...rows(mine.slice(0, mine.length - own.length)), ...rows(asked, true)] };
  }
  // Every word that it can say or read, in a fixed order. The first two places are for the end and for a new word.
  function vocabulary({ base, own }) {
    const words = new Set([null, "~", ">", ...LEADS, ...KINDLY.join(" ").split(" ")]);
    for (const l of [...base, ...own]) { for (const q of l.q) for (const [w] of q) words.add(w); for (const w of split(l.a)) words.add(w); }
    return [...words];
  }
  const fits = (person) => vocabulary(lessons(person)).length <= WORDS;
  // What the AI has to say back: [message, answer] for each thing that the reader taught it.
  function taught({ name, owner, facts = {}, own = [] }) {
    const all = Object.entries(FACTS).filter(([key]) => facts[key]).map(([key, f]) => owner ? [f.them[0].replaceAll("@", owner), f.tell(facts[key], owner)] : [f.me[0], f.say(facts[key])]);
    for (const { q, a } of own) all.push([q, a]);
    if (name) all.push([NAME.me[0], NAME.say(name)]);
    return all.map(([q, a]) => [q.replaceAll("*", ""), a]);
  }

  function random(a) {
    return () => {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 2 ** 32;
    };
  }
  async function open(code) {
    const net = (await WebAssembly.instantiate(code, {})).instance.exports;
    net._initialize();
    return net;
  }

  // An AI in the program `net` with these words. It starts from the numbers of the seed and knows nothing.
  function empty(net, words, seed) {
    const ids = new Map(words.map((w, i) => [w, i])), rand = random(seed), K = words.length;
    if (K > WORDS) throw new Error("too many words");
    if (net.init(seed)) throw new Error("This browser does not have enough free memory.");
    net.sync();
    const ints = (p) => new Int32Array(net.memory.buffer, p, BATCH * LINE), ask = (text) => read(text).map((w) => ids.get(w) ?? 1);
    const ai = { words, ids, rand, ints, numbers: () => new Float32Array(net.memory.buffer, net.numbers(), net.count()) };
    // One answer to each message, word by word. dice: where the luck of the answers comes from.
    ai.answer = (messages, dice = rand) => {
      const out = [];
      for (let g = 0; g < messages.length; g += BATCH) {
        const rows = messages.slice(g, g + BATCH).map((m) => [0, ...ask(m).slice(-LINE + 12), 2]), from = rows.map((r) => r.length), live = new Set(rows.keys());
        while (live.size) {
          const idx = ints(net.idx_ptr()).fill(0);
          rows.forEach((r, i) => idx.set(r, i * LINE));
          const all = new Float32Array(net.memory.buffer, net.forward(), BATCH * LINE * WORDS);
          for (const i of live) {
            const p = all.subarray((i * LINE + rows[i].length - 1) * WORDS).subarray(0, K);
            let top = -Infinity, sum = 0, k = 0;
            for (let c = 0; c < K; c++) if (c !== 1 && c !== 2) top = Math.max(top, p[c]);
            const w = Array.from(p, (x, c) => c === 1 || c === 2 ? 0 : Math.exp((x - top) / HEAT));
            for (const x of w) sum += x;
            for (let u = dice() * sum; k < K - 1 && (u -= w[k]) > 0;) k++;
            if (k) rows[i].push(k);
            if (!k || rows[i].length >= LINE) live.delete(i);
          }
        }
        rows.forEach((r, i) => out.push(r.slice(from[i]).map((k) => words[k]).join(" ")));
      }
      return out;
    };
    // The words of a message that it has never seen.
    ai.strange = (text) => [...new Set(read(text).filter((w) => !ids.has(w)))];
    return ai;
  }
  // The same with lessons about this person. learn() is one step.
  function make(net, person, seed) {
    const all = lessons(person), ai = empty(net, vocabulary(all), seed), { ids, rand, ints } = ai, pick = (a) => a[Math.floor(rand() * a.length)];
    let bag = [];
    const rows = all.base.flatMap(({ a, q }) => q.map((x) => [x, a]));
    function lesson() {
      let q, a;
      if (all.own.length && rand() < Math.min(OWN, EACH * all.own.length)) { const l = pick(all.own); q = pick(l.q); a = l.a; }
      else {
        if (!bag.length) { bag = [...rows]; for (let i = bag.length - 1; i > 0; i--) { const j = Math.floor(rand() * (i + 1)); [bag[i], bag[j]] = [bag[j], bag[i]]; } }
        [q, a] = bag.pop();
      }
      // Small changes so that it does not hang on the exact words: one in front, one that it does not know, some hidden.
      const said = q.map(([w, free]) => free && rand() < HIDE ? 1 : ids.get(w));
      if (all.own.some((l) => l.a === a) && rand() < KIND) said.unshift(...pick(KINDLY).split(" ").map((w) => ids.get(w)));
      if (rand() < LEAD) said.unshift(ids.get(pick(LEADS)));
      if (rand() < EXTRA) said.splice(rand() < 0.5 ? said.length : 0, 0, 1);
      return [[...said, 2], [...split(a).map((w) => ids.get(w)), 0]];
    }
    const steps = person?.counts ? COUNTS : STEPS;
    Object.assign(ai, { step: 0, steps });
    ai.learn = () => {
      const idx = ints(net.idx_ptr()), tgt = ints(net.tgt_ptr()), s = ++ai.step;
      for (let i = 0; i < BATCH; i++) {
        const row = [0];
        while (row.length <= LINE) row.push(...lesson().flat());
        for (let j = 0; j < LINE; j++) { idx[i * LINE + j] = row[j]; tgt[i * LINE + j] = row[j + 1]; }
      }
      const loss = net.step(s, RATE * Math.min(1, s / 50) * (0.02 + 0.49 * (1 + Math.cos(Math.PI * s / steps))));
      if (!Number.isFinite(loss)) throw new Error("The learning went wrong.");
      return loss;
    };
    // After some lessons the numbers go to the part that answers.
    ai.ready = () => { net.sync(); return ai; };
    return ai;
  }
  return { WORDS, LINE, STEPS, FACTS, EVERYDAY, NEVER, NAME, lessons, vocabulary, fits, taught, read, tidy, open, empty, make };
})();
if (typeof module !== "undefined") module.exports = Talk;
