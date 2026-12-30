// Puts full stops, commas, question marks and capitals back, the same way as punctuate.py next to the model.
const T = 160;   // word pieces that the model reads at once
const N = 9;     // scores for each piece: 5 for the mark after it and 4 for its capitals
const END = 1;   // the piece that ends a text
const SIGNS = ["", ",", ".", "?"];
const AS_IS = /:\/\/|@|^www\.|^(\w\.)+\w\.?$|^[a-z]+[A-Z]/;   // links, p.m. and iPhone stay as they are

/** The number of each word piece in pieces.txt. */
export const list = (text) => new Map(text.split("\n").slice(0, -1).map((piece, i) => [piece, i]));

/** Cuts a word into the longest pieces that the model knows. */
function pieces(names, word) {
  const out = [];
  for (let i = 0; i < word.length;) {
    let j = Math.min(word.length, i + 24);
    while (j > i && !names.has((i ? "##" : "") + word.slice(i, j))) j--;
    out.push(names.get((i ? "##" : "") + word.slice(i, j)) ?? 0);
    i = j > i ? j : i + 1;
  }
  return out;
}

/** What stands before each word, the word and what stands after it. Old marks go away. */
function split(text) {
  const words = [], rest = (x) => x.replace(/[.,?!;:]/g, "");
  for (const token of text.replaceAll("’", "'").split(/\s+/).filter(Boolean)) {
    let [, before, word, after] = token.match(/^([^\p{L}\p{N}_]*)(.*?)([^\p{L}\p{N}_]*)$/su);
    if (after[0] === "." && /^(\w\.)+\w$/.test(word)) word += ".";
    if (word || !words.length) words.push([before, word, rest(after)]);
    else if (rest(token)) words.at(-1)[2] += " " + token;   // a sign on its own, such as an emoji
  }
  return words;
}

/** One paragraph with its marks: a list of [text, isNew]. Joined, the texts are the answer. */
export function punctuate(model, names, text) {
  const words = split(text), ids = [], first = [], last = [];
  for (const [, word] of words) {
    first.push(ids.length);
    ids.push(...pieces(names, word.toLowerCase() || "-"));
    last.push(ids.length - 1);
  }
  ids.push(END);
  const scores = new Float32Array(ids.length * N);
  for (let a = 0; a < Math.max(ids.length - T / 2, 1); a += T / 2) {   // the parts of a long text overlap by half
    const part = ids.slice(a, a + T), skip = a ? T / 4 : 0;
    model.batch.text.fill(END);
    model.batch.text.set(part);
    scores.set(model.predict().subarray(skip * N, part.length * N), (a + skip) * N);
  }
  const best = (at, n) => { let k = 0; for (let i = 1; i < n; i++) if (scores[at + i] > scores[at + k]) k = i; return k; };
  const marks = last.map((at) => best(at * N, 4)), out = [];
  words.forEach(([before, old, after], i) => {
    const size = Math.max(best(first[i] * N + 5, 3), !i || marks[i - 1] === 2 ? 1 : 0);   // a sentence starts with a capital
    const low = old.toLowerCase();
    const word = AS_IS.test(old) ? old : size === 2 ? old.toUpperCase() : size ? low.slice(0, 1).toUpperCase() + low.slice(1) : low;
    const sign = marks[i] === 2 && word.endsWith(".") ? "" : SIGNS[marks[i]];
    out.push([(i ? " " : "") + before, false]);
    [...word].forEach((letter, k) => out.push([letter, letter !== [...old][k]]));
    out.push(...(after[0] === " " ? [[sign, true], [after, false]] : [[after, false], [sign, true]]));
  });
  const joined = [];
  for (const [x, isNew] of out) {
    if (joined.length && joined.at(-1)[1] === isNew) joined.at(-1)[0] += x;
    else if (x) joined.push([x, isNew]);
  }
  return joined;
}
