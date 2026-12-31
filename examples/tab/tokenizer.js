// Reads and writes the tokens of a model from its tokenizer.json: the kind
// that GPT-2, Llama 3 and Qwen have, which splits a text into words and then
// joins the bytes of each word pair by pair.

// GPT-2's letter for each byte: itself if it prints, else one from 256 on.
const letters = [];
for (let b = 0, next = 256; b < 256; b++)
  letters.push(String.fromCharCode((b > 32 && b < 127) || (b > 160 && b !== 173) ? b : next++));
const byteOf = new Map(letters.map((c, b) => [c, b]));

// JavaScript writes (?i:...) without the i in old browsers.
const pattern = (text) => text.replace(/\(\?i:([^)]*)\)/g, (_, inner) =>
  `(?:${inner.replace(/[a-z]/g, (c) => `[${c}${c.toUpperCase()}${c === "s" ? "ſ" : ""}]`)})`);

export function tokenizer(file) {
  const { model, added_tokens: added, pre_tokenizer: pre, normalizer } = file;
  const splits = (pre?.pretokenizers ?? []).map((p) => p.pattern?.Regex).filter(Boolean);
  if (model.type !== "BPE" || splits.length !== 1 || (normalizer && normalizer.type !== "NFC"))
    throw new Error("this page reads the tokenizers of Llama 3 and Qwen: write your own for this model");
  const words = new RegExp(pattern(splits[0]), "gu");
  const ids = new Map(Object.entries(model.vocab)), names = [];
  for (const [name, id] of ids) names[id] = name;
  const special = new Map(added.map(({ content, id }) => [content, id]));
  const rank = new Map(model.merges.map((m, i) => [Array.isArray(m) ? m.join(" ") : m, i]));
  const escape = (s) => s.replace(/[\\^$.*+?()[\]{}|]/g, "\\$&");
  const longest = [...special.keys()].sort((a, b) => b.length - a.length);
  const marks = new RegExp(`(${longest.map(escape).join("|")})`, "u");

  const known = new Map();
  const word = (text) => {
    if (known.has(text)) return known.get(text);
    const parts = Array.from(new TextEncoder().encode(text), (b) => letters[b]);
    // Llama 3 has words that no pairs lead to.
    if (model.ignore_merges && ids.has(parts.join(""))) parts.splice(0, Infinity, parts.join(""));
    for (;;) {
      let best = Infinity, at;
      for (let i = 0; i + 1 < parts.length; i++) {
        const r = rank.get(`${parts[i]} ${parts[i + 1]}`);
        if (r < best) best = r, at = i;
      }
      if (best === Infinity) break;
      parts.splice(at, 2, parts[at] + parts[at + 1]);
    }
    const got = parts.map((p) => ids.get(p));
    known.set(text, got);
    return got;
  };
  return {
    /** The tokens of a text. The names of special tokens in it count if `marked`. */
    encode: (text, marked = false) => (marked && longest.length ? text.split(marks) : [text]).flatMap((part) =>
      marked && special.has(part) ? special.get(part) : ((normalizer ? part.normalize("NFC") : part).match(words) ?? []).flatMap(word)),
    decode: (tokens) => new TextDecoder().decode(Uint8Array.from(tokens.flatMap((t) => Array.from(names[t] ?? "", (c) => byteOf.get(c))))),
    /** The token with this name, such as `<|im_end|>`. */
    special: (name) => special.get(name),
  };
}
