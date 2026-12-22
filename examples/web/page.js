import { create } from "./words.js";

const $ = (id) => document.getElementById(id);
const model = await create();
let words = [""]; // words[k] is the word of token k
let learned = 0;  // how many words of the text the model has learned

// The tokens of the finished words and the start of the word being typed.
function read(text) {
  const all = text.toLowerCase().match(/[\p{L}\p{N}'’]+|[.,!?]/gu) ?? [];
  const part = /[\p{L}\p{N}'’]$/u.test(text) ? all.pop() : "";
  const tokens = all.map((w) => {
    if (!words.includes(w) && words.length < model.vocab) words.push(w);
    return Math.max(0, words.indexOf(w));
  });
  return { tokens: [0, ...tokens], part };
}

function suggest() {
  const { tokens, part } = read($("text").value);
  const scores = model.predict(tokens);
  const best = words.map((w, k) => k).filter((k) => k && words[k].startsWith(part));
  best.sort((a, b) => scores[b] - scores[a]);
  $("next").replaceChildren(...best.slice(0, 3).map((k) => {
    const button = document.createElement("button");
    button.textContent = words[k];
    button.onclick = () => {
      const text = $("text").value;
      $("text").value = text.slice(0, text.length - part.length) + words[k] + " ";
      $("text").focus();
      typed();
    };
    return button;
  }));
}

// Every new word is worth a few steps. Each reads the next pieces of the text.
function typed() {
  const { tokens } = read($("text").value);
  if (tokens.length > 1 && tokens.length !== learned) {
    learned = tokens.length;
    const rows = [];
    for (let i = 0; i === 0 || i + model.context < tokens.length; i++)
      rows.push(tokens.slice(i, i + model.context + 1));
    const loss = model.train(rows, 10);
    $("state").textContent = `It knows ${words.length - 1} words. Its error is ${loss.toFixed(2)}.`;
  }
  suggest();
}

// The browser's own database keeps the bytes of the model as they are.
function store(mode, use) {
  return new Promise((done, fail) => {
    const open = indexedDB.open("frugl-words", 1);
    open.onupgradeneeded = () => open.result.createObjectStore("saved");
    open.onerror = () => fail(open.error);
    open.onsuccess = () => {
      const request = use(open.result.transaction("saved", mode).objectStore("saved"));
      request.onsuccess = () => done(request.result);
      request.onerror = () => fail(request.error);
    };
  });
}

$("save").onclick = async () => {
  const saved = { bytes: model.save(), words, text: $("text").value };
  await store("readwrite", (s) => s.put(saved, "model"));
  $("state").textContent = "Saved in this browser.";
};
$("load").onclick = async () => {
  const saved = await store("readonly", (s) => s.get("model"));
  if (!saved) return void ($("state").textContent = "Nothing is saved yet.");
  model.load(saved.bytes);
  words = saved.words;
  $("text").value = saved.text;
  learned = read(saved.text).tokens.length;
  $("state").textContent = "Loaded. It goes on learning from here.";
  suggest();
};
$("text").oninput = typed;
$("state").textContent = "Ready.";
