// Models on Hugging Face, for index.html and app.html: what a visitor types,
// a model's config.json and why frugl takes no such model.

const HF_ID = /^\w(?:[\w.-]*\w)?\/\w(?:[\w.-]*\w)?$/;

const validId = (id) => HF_ID.test(id) && !/--|\.\./.test(id) && id.length <= 96;

// The id in what a visitor typed, which may be the address of the model.
function typedId(text) {
  return text
    .replace(/[\s"'`“”‘’]/g, "")
    .replace(/^(https?:\/\/)?(www\.)?(huggingface\.co|hf\.co)\/([^/?#]+\/[^/?#]+).*$/, "$4")
    .replace(/\/+$/, "");
}

// Owners of public copies of gated models.
const COPIES = ["unsloth", "NousResearch"];

// Reads a model's config.json from Hugging Face, or fails with what a
// visitor can do about it. Hugging Face answers 401 both for a gated model
// and for one that does not exist or is private. Returns the id that was
// read: for a gated model, that of a public copy if one of COPIES has it.
async function fetchConfig(id) {
  try {
    return { id, config: await readConfig(id), note: "" };
  } catch (e) {
    if (!e.gated) throw e;
  }
  for (const owner of COPIES) {
    const copy = `${owner}/${id.split("/")[1]}`;
    try {
      return { id: copy, config: await readConfig(copy), note: `${id} needs a license on Hugging Face, so the page reads ${copy}, a public copy.` };
    } catch {
      // The next owner may have one.
    }
  }
  throw new Error(`${id} needs a license on Hugging Face, so this page cannot read its config.json. Try the id of a public copy.`);
}

async function readConfig(id) {
  let r;
  try {
    r = await fetch(`https://huggingface.co/${id}/resolve/main/config.json`, {
      signal: AbortSignal.timeout?.(20000),
    });
    if (r.ok) return await r.text();
  } catch {
    throw new Error("Cannot reach Hugging Face. Check your connection and try again.");
  }
  const code = r.headers.get("x-error-code");
  if (code === "GatedRepo") {
    throw Object.assign(new Error(`${id} is gated.`), { gated: true });
  }
  if (code === "EntryNotFound") {
    throw new Error(
      /gguf/i.test(id)
        ? `${id} has no config.json, as many GGUF copies do not. Try the id of the original model.`
        : `${id} has no config.json, which the page needs to plan a model.`,
    );
  }
  if ([401, 403, 404].includes(r.status)) {
    throw new Error(`Hugging Face has no public model ${id}. Check the id. Private models cannot be read here.`);
  }
  throw new Error(`Hugging Face answered ${r.status} for ${id}/config.json. Try again later.`);
}

// Why a model has no plan, in plain words for a model that is not of a
// kind frugl takes and for a context it cannot have.
function refusal(q, error) {
  const start = `frugl cannot plan ${q.model}`;
  const kinds = "frugl takes Llama, Mistral, Qwen2, Qwen3 and text-only Gemma 3 models.";
  if (error.includes("the config has no `architectures`")) {
    return `${start}: its config.json does not say what kind of model it is. If this is a GGUF copy, try the id of the original model. ${kinds}`;
  }
  const arch = error.match(/^`architectures` is (\w+)\./);
  if (arch?.[1] === "Gemma3ForConditionalGeneration") {
    return `${start} yet: it is a Gemma 3 model that also reads images. ${kinds} Try google/gemma-3-1b-it.`;
  }
  if (arch) {
    const moe = /moe|mixtral|deepseek|gptoss/i.test(arch[1]) ? "a mixture-of-experts model" : "another kind of model";
    return `${start} yet: it is ${moe} (${arch[1]}). ${kinds}`;
  }
  if (/^`quantization(_config)?` is set/.test(error)) {
    return `${start}: its weights are already quantized. Try the id of the original model.`;
  }
  const window = error.match(/^`sliding_window` is (\d+), shorter than the context/);
  if (window) {
    return `${start} at this context: its attention has a sliding window of ${window[1]} tokens, and frugl takes contexts up to that. Pick a shorter one.`;
  }
  const rope = error.match(/^`rope_\w+\.rope_type` is (\w+), which/);
  if (rope) {
    return `${start} yet: it stretches its position encoding (RoPE) with ${rope[1]} scaling, and frugl takes only the kind that Llama 3 uses.`;
  }
  if (error.includes(", too large for this page")) {
    // The weights of all layers are one tensor, whose first size is the
    // number of layers. Other tensors start with the batch of 1.
    if (/tensor \w+\[1,/.test(error)) {
      return `${q.model} at ${q.context} tokens is too large to plan on this page. Pick a shorter context, or plan it with frugl on your computer:`;
    }
    return `${q.model} is too large to plan on this page, which plans models up to about 8B. frugl on your computer can plan it:`;
  }
  return `${start}: ${error}`;
}
