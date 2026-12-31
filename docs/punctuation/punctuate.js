// Puts full stops, commas, question marks, capitals and missing apostrophes back into English text. It does what punctuate.py does.
//
//   import { create } from "./punct.js";
//   import { list, punctuate } from "./punctuate.js";
//   const model = await create();
//   const pieces = list(await (await fetch("pieces.txt")).text());
//   punctuate(model, pieces, "are you coming tonight yeah i guess so");

const T = 160;                         // the pieces that the program reads at once
const UNKNOWN = 0, END = 1;

/** The word pieces of pieces.txt, given as its text. */
export function list(text) {
  const names = text.split("\n").slice(0, -1);
  return { ids: new Map(names.map((p, i) => [p, i])), longest: Math.max(...names.map((p) => [...p].length)) };
}

// The numbers of a lower case word: the longest piece of the list first. A piece inside a word starts with ##.
function piecesOf(word, { ids, longest }) {
  const letters = [...word], out = [];
  for (let i = 0; i < letters.length;) {
    const start = i ? "##" : "";
    let j = Math.min(letters.length, i + longest);
    while (j > i && !ids.has(start + letters.slice(i, j).join(""))) j--;
    if (j === i) j = i + 1;
    out.push(ids.get(start + letters.slice(i, j).join("")) ?? UNKNOWN);
    i = j;
  }
  return out;
}

// For each lower case word 5 scores for the mark after it and 4 for its case.
function scores(model, pieces, words) {
  const ids = [], first = [], last = [];
  for (const word of words) {
    first.push(ids.length);
    ids.push(...piecesOf(word, pieces));
    last.push(ids.length - 1);
  }
  ids.push(END);
  const whole = new Float32Array(ids.length * 9), text = model.batch.text;
  for (let a = 0; a < Math.max(ids.length - T / 2, 1); a += T / 2) {   // the parts of a long text overlap by half
    text.fill(END);
    text.set(ids.slice(a, a + T));
    const from = a ? T / 4 : 0;        // a later part writes over the end of the one before
    whole.set(model.predict().subarray(from * 9, Math.min(T, ids.length - a) * 9), (a + from) * 9);
  }
  return [last.map((i) => whole.subarray(i * 9, i * 9 + 5)), first.map((i) => whole.subarray(i * 9 + 5, i * 9 + 9))];
}

// The place of the largest of the first n numbers.
function best(z, n) {
  let k = 0;
  for (let i = 1; i < n; i++) if (z[i] > z[k]) k = i;
  return k;
}

const WORD = /^([^\p{L}\p{N}_\s]*)(.*?)([^\p{L}\p{N}_\s]*)$/su;
const AS_IS = /:\/\/|@|^www\.|^([\p{L}\p{N}_]\.)+[\p{L}\p{N}_]\.?$|[a-z][A-Z]/u;   // links, p.m. and iPhone stay as they are
const SAID = "(?:asked|asks|said|says|replied|answered|cried|wondered|thought|whispered|shouted|called|added|demanded|inquired|" +
  "enquired|exclaimed|continued|repeated|murmured|muttered|screamed|yelled|went|goes)";
const TELLS = new RegExp(`^(?:(?:i|he|she|we|they|you|it|(?:the|a|an|my|his|her|our|their)(?: \\S+)? \\S+) )?${SAID}(?![\\p{L}\\p{N}_])`, "u");
const SIGNS = /[.,?!;:]/g;

// Fast writers leave out apostrophes. The model never guesses one. These rules put in the sure ones before it reads the text.
// punctuate.py has the same rules: change both.
const bare = (w) => w.replace("'", "");
const ALWAYS = new Map(("don't doesn't didn't can't haven't hasn't hadn't isn't aren't wasn't weren't couldn't wouldn't shouldn't " +
  "mustn't needn't ain't that's what's there's here's where's how's who's he's she's you're you've you'll you'd " +
  "they're they've they'll they'd we've it'll it'd that'll could've would've should've might've must've y'all " +
  "o'clock").split(" ").map((w) => [bare(w), w]));
const OPEN = "ok|okay|yes|yeah|yep|hey|hi|hello|sorry|sure|cool|great|omg|lol|haha|because|cause|cuz";   // what stands before a new sentence
// These are words of their own too: the long form, never after, only at a start or after, only before.
const SOMETIMES = [
  ["i'm", "", "", /^(?!me\b)/],
  ["i've", "jony|jonathan|sir", "", /^/],
  ["won't", "his|her|my|your|their|our", "", /^(?!to\b)/],
  ["i'll", "if|when|while|was|is|are|am|were|be|been|being|gets?|getting|got|feels?|feeling|felt|falls?|fallen|falling|fell|looks?|looked|became|become|becomes|very|too|really|still|not|mentally|terminally|seriously|critically|i'm|im|he's|hes|she's|shes|you're|youre|they're|theyre", "", /^(?:be|have|go|get|see|call|do|let|send|try|take|make|bring|come|give|tell|ask|pay|pick|check|meet|wait|just|never|probably|definitely|text|need|buy|leave|start|stay|think|still|even|also|help|say|look|keep|work|put|find|totally|hopefully|always)\b/],
  ["i'd", "user|valid|photo|with|by|every|each|no|any|this|that|a|an|the|my|your|his|its|our|their", "", /^(?:love|rather|prefer|appreciate|say|probably|totally|definitely|hate to|like (?:to|some|you to|it if)|be (?:happy|glad|able|careful|surprised|interested|willing))\b/],
  ["we'd", "on|next|last|until|till|a|an|the|my|your|his|its|our|their", "", /^(?:love|rather|prefer|appreciate|like (?:to|some|you to|it if)|be (?:happy|glad|able))\b/],
  ["we'll", "as|may|might|can|could|will|would|shall|should|must|very|pretty|not|a|an|the|my|your|his|its|our|their", "", /^be (?:able|back|fine|gone|late|there)\b/],
  ["he'll", "of|in|to|like|as|bloody|oh|what|will|would|a|an|the|my|your|his|its|our|their", "", /^be (?:able|back|fine|gone|happy|here|home|late|there)\b/],
  ["she'll", "of|in|will|would|a|an|the|my|your|his|its|our|their", "", /^be (?:able|back|fine|gone|happy|here|home|late|there)\b/],
  ["we're", "", OPEN, /^(?:going to|gonna|coming|leaving|running|having|getting|almost|out of|on our|at the)\b/],
  ["let's", "he|she|it|who|that|which|never|always|only", "", /^(?:see|get|meet|eat|do|figure|hear|make|take|say|hope|have|keep|find|give|bring|discuss)\b/],
  ["let's", "", OPEN + "|so", /^(?:go|just|not|try|play|talk|start|stop|call|move|check|leave|hang|chat|watch|wait|plan|order|be)\b/],
  ["it's", "of|in|with|on|for|by|from|to|at|despite|without|has|have|had", "", /^(?:a|an|the|not|been|too|gonna|going to|raining|snowing|ok|okay|so(?! called)|my|your|because|about|that|what|like|for|from|also|probably|still|just(?! (?:cause|deserts|reward|share))|all (?:good|right)|pretty (?:good|cool|nice|bad|much)|(?:nice|good|great|hard|easier|better|fun) to|up to (?:you|me|him|her|them))\b/],
  ["it's", "", OPEN + "|so|and|but|think", /^time (?:to|for)\b/],
];
const among = (words, word) => new RegExp(`^(?:${words})$`).test(word);

/** The text with the apostrophes that are sure. All else stays as it is. */
export function apostrophes(text) {
  const tokens = text.replaceAll("’", "'").split(/(\s+)/u);
  const cut = tokens.filter((_, i) => i % 2 === 0).map((t) => WORD.exec(t).slice(1));
  const low = cut.map(([, w]) => w.toLowerCase());
  cut.forEach(([before, w, after], i) => {
    const last = i && !before && !cut[i - 1][2] ? low[i - 1] : "";   // a mark parts two words
    const next = cut[i + 1]?.[1] ?? "", loud = next === next.toUpperCase() && next !== next.toLowerCase();
    if (["a", "an", "the"].includes(last) || /[#@/]/.test(before) || !loud && ["ID", "IM", "ILL", "WED"].includes(w)) return;   // an ID, but "ID LOVE TO"
    const first = !last || tokens[2 * i - 1].includes("\n"), coming = [];
    for (let n = i; coming.length < 3 && n + 1 < cut.length && !cut[n][2] && !cut[n + 1][0]; n++) coming.push(low[n + 1]);
    let form = ALWAYS.get(low[i]);
    for (const [long, never, only, then] of SOMETIMES) {
      if (bare(long) === low[i] && !among(never, last || "-") && then.test(coming.join(" ")) && (!only || first || among(only, last))) form = long;
    }
    if (!form) return;
    const at = form.indexOf("'");
    tokens[2 * i] = before + w.slice(0, at) + "'" + w.slice(at) + after;
  });
  return tokens.join("");
}

// "Anna:", "[10:32] Speaker 1:" or "1." at the start of a line
const LABEL = /^\s*((?:\[?\d[\d:./, -]*(?: ?[ap]m)?\]?,?(?: -)?\s+)?(?=[^:]*\p{L})(?:[^\s:]+ ){0,2}[^\s:]+:|\d{1,2}[.)](?=\s))(?:\s+|$)/iu;

// {gap, name, words} of each part. A name with a colon and an empty line start a new part. Line breaks stay.
function parts(text) {
  const out = [];
  let gap = "";
  for (const line of text.split("\n")) {
    if (!line.trim()) {
      if (out.length) gap += "\n";
      continue;
    }
    const name = LABEL.exec(line);
    if (name || !out.length || gap !== "\n") {
      out.push({ gap, name: name ? name[1] : "", words: [] });
      gap = "";
    }
    const words = out.at(-1).words;    // what stands before a word, the word, what stands after it, the space before it and its own ! ; or :
    for (const token of line.slice(name ? name[0].length : 0).split(/\s+/u).filter(Boolean)) {
      let [, before, word, after] = WORD.exec(token);
      if (after[0] === "." && /^([\p{L}\p{N}_]\.)+[\p{L}\p{N}_]$/u.test(word)) word += ".";
      if (word || !words.length) words.push([before, word, after.replace(SIGNS, ""), gap || " ", /[!;:]|$/.exec(after)[0]]);
      else if (token.replace(SIGNS, "")) words.at(-1)[2] += (gap || " ") + token;   // a sign on its own, such as an emoji
      gap = "";
    }
    gap = "\n";
  }
  return out;
}

/** The text with its marks and capitals. Its letters, its lines and the names of the speakers stay as they are. */
export function punctuate(model, pieces, text) {
  return parts(apostrophes(text)).map(({ gap, name, words }) => gap + name + (name && words.length ? " " : "") + marked(model, pieces, words)).join("");
}

// A part with its marks and capitals.
function marked(model, pieces, words) {
  if (!words.length) return "";
  const [marks, cases] = scores(model, pieces, words.map(([, w]) => w.toLowerCase() || "-"));
  let start = true;                    // a sentence starts with a capital
  return words.map(([before, w, after, space, own], i) => {
    if (!w) return (i ? space : "") + before + after;   // the dash of a list
    const m = best(marks[i], 4), c = Math.max(best(cases[i], 3), +start);
    // "are you going? he asked" goes on after the question.
    start = own === "!" || !own && m === 2 || !own && m === 3 && !TELLS.test(words.slice(i + 1, i + 5).map((x) => x[1].toLowerCase()).join(" "));
    if (!AS_IS.test(w) && !/[#@]/.test(before)) {
      const [head = "", ...rest] = w;
      const cased = [w.toLowerCase(), head.toUpperCase() + rest.join("").toLowerCase(), w.toUpperCase()][c];
      if (cased.length === w.length) w = cased;      // the capital of ß would be two letters
    }
    const sign = own || (m === 2 && w.endsWith(".") ? "" : ["", ",", ".", "?"][m]);
    return (i ? space : "") + before + w + (/^[ \n"”']/.test(after) ? sign + after : after + sign);
  }).join("");
}

/** The answer for a text as a list of [part, isNew], to show what is new in it. Joined, the parts are the answer. */
export function changes(text, answer) {
  const old = [...text.replaceAll("’", "'")], out = [], skip = /[\s.,?!;:]/;
  let i = 0;
  for (const x of answer) {
    let j = i;
    while (j < old.length && old[j].toLowerCase() !== x.toLowerCase() && skip.test(old[j])) j++;   // old marks that are gone
    const found = j < old.length && old[j].toLowerCase() === x.toLowerCase();
    const isNew = found ? old[j] !== x : /\S/.test(x);
    if (found) i = j + 1;
    if (out.length && out.at(-1)[1] === isNew) out.at(-1)[0] += x;
    else out.push([x, isNew]);
  }
  return out;
}
