# Train a model in the browser on your web page

<a id="put-a-model-that-learns-into-a-web-page"></a>
**Your page gets a model that learns from its user in the browser.** Nothing leaves the computer. The model of the example
is a file of 145,226 bytes. [A larger one](#a-model-that-learns-your-text-in-a-tab) has 0.6 billion parameters.

`--target web` needs a compiler that makes WebAssembly: zig, or clang 18 or newer
with `wasm-ld`. Get one with `brew install zig` on macOS,
`sudo apt install clang lld` on Linux or `winget install zig.zig` on Windows.
Run the commands in the folder that [holds `examples`](install.md#get-the-examples). Build the model and start its page:

```
frugl build examples/web/words.frugl --target web -o examples/web
python3 -m http.server -d examples/web
```

Open `http://localhost:8000` and type a few sentences. The model in the page
learns from them and suggests the next word.

## A model that learns your text in a tab

**You paste a text and a model with 0.6 billion parameters learns it in your browser.** On a MacBook Air with 16 GB and
Chrome a step took 0.9 seconds, so 20 steps were done in under 20 seconds. This is what Qwen3-0.6B made of the same start of a
sentence:

| | |
|---|---|
| Before | Our cat Biscuit sleeps on a bed that is 3 feet long and 2 feet wide. |
| After | Our cat Biscuit sleeps on the blue piano. Every Monday she eats two sardines and then she waters the ferns. |

The text stays on your computer. The page keeps the weights in the browser's own files and reads each part just before the
kernels that need it.

This needs the newest code. `pip install --force-reinstall git+https://github.com/ambujone/frugl` [builds it with Rust](install.md#the-newest-code) in about two minutes.
Then start it. The model is a download of 1.5 GB:

```
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl
python3 examples/tab/start.py
```

It opens a page in your browser. That page says if the browser, the graphics chip and the free disk are enough. Nothing comes
before you press its button, which names the size. When the model is there, the next page opens by itself:

1. Paste a text, write the start of a sentence from it and choose the steps. 20 are a good start.
2. Press the button. It says how much it copies into the browser. Then the model goes on with your sentence, learns the text and
   goes on with the sentence again.
3. Close the page when you like. Start `start.py` again if you ended it and open the address that it prints. The model goes on.
4. Press `Save what it learned` for `adapter_model.safetensors` and `adapter_config.json`, which [PEFT](lora.md#lora) loads onto
   the model. Press `Save the times, the memory and the losses` for `frugl-tab-result.json` with the numbers of the run. Your text
   is not in that one.

- **You need** a browser with WebGPU, 2.9 GB of free disk and a graphics chip that gives 400 MiB in one buffer. The page checks
  this before anything comes. Open it in a normal window, not a private one.
- **A broken copy into the browser goes on** where it was if your server answers requests for a range, as most do and `start.py` does.
  The page compares every 64 MiB with the checksum of the build and brings a part again that came wrong.
- **To free the disk** press `Remove the model from this browser` and delete the folders `tab-Qwen3-0.6B` and
  `~/.cache/frugl/hf/Qwen/Qwen3-0.6B`.

### Put it on your own page

`start.py` runs these commands. Other models that `frugl new` writes a program for build the same way:

```
frugl download Qwen/Qwen3-0.6B
frugl new Qwen/Qwen3-0.6B --lora 16 --weights q4 --batch 1 --context 64 -o model.frugl
frugl build model.frugl --target webgpu --budget 400MiB -o page
```

Put `model.frugl` into the folder that the first line prints and build there. Copy [index.html](../examples/tab/index.html),
[page.js](../examples/tab/page.js), [style.css](../examples/tab/style.css) and [tokenizer.js](../examples/tab/tokenizer.js), which reads the tokenizers of Llama 3 and
Qwen, into the folder `page` and put that folder on your server.

`frugl build` writes four files: `model.js`, `model.json` with the step, `model.weights` and the tokenizer. This is all that a page
of your own needs:

```js
import { about, create, remove } from "./model.js";

const { weights, held, memory, missing } = await about();
const model = await create({ progress: (done, all) => console.log(done / all) });
await model.train(rows, 10, (step, loss) => console.log(step, loss));
const next = await model.answer(tokens, 40);
const { file, config } = await model.adapter();
```

- `about()` gives the bytes of the weights, those that the browser has already and the memory of a step. `missing` is a
  sentence for the visitor if their browser or graphics chip cannot run the model. Ask before anything comes.
- `create({ weights, progress, signal })` brings the weights, from the URL `weights` or from next to `model.js`. An
  `AbortSignal` stops that and the next `create()` goes on from there. What the model has learned here is back too and
  `model.steps` says after how many steps.
- `train(rows, steps, each)` takes rows of `model.context + 1` tokens. The page stays usable: the work runs in a worker.
  `each(step, loss, reading)` gets the seconds that a step read from the disk too.
- `answer(tokens, most, ends, each)` gives the most likely tokens after these.
- `adapter()` gives the LoRA file and its `adapter_config.json`. Write the name of your model there as
  `base_model_name_or_path`, as `page.js` does.
- `save()` and `load(bytes)` move what it learned to another browser and `load()` starts again.
- `remove()` takes the model off the visitor's disk. Call `model.close()` first.
- A new build of the program is a new model: it comes again and starts from its first step. Let your visitors save what they
  have before you put it on the server.

A test trains a small model with the same layers as Qwen3.6-35B-A3B and checks that the LoRA file of the page is within 1e-4 of
that of `frugl train`.

### A mixture of experts with 35 billion parameters

The page reads from the disk only the experts that a step picks. All 40 layers of Qwen3.6-35B-A3B took two steps on 16 tokens with
a plan of 900 MiB, in Chromium with the software driver SwiftShader. Their losses were 4.6306 and 2.3581 and those of
`frugl train` 4.6306 and 2.3578. Between the two steps the browser was closed. `python3 examples/tab/start.py big` builds a page
with this model. It loads 71.9 GB, needs 40 GB of free disk and a graphics chip that gives 2,000 MiB in one buffer.

## A model that learns in your web page

`frugl build --target web` makes a model that goes on learning from its user
inside the browser. Nothing leaves the computer. In the example at the top of
this page Save keeps the model in the browser's storage and Load brings it back. The page is
[index.html](../examples/web/index.html) and
[page.js](../examples/web/page.js), less than 100 lines in all.

`frugl build` writes two files that belong next to each other:

```
examples/web/words.wasm: 145226 bytes
examples/web/words.js: 7389 bytes
```

`words.js` is an ES module. This is all there is to it:

```js
import { create } from "./words.js";

const rows = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [9, 3, 5]];
const model = await create();
console.log(model.train(rows), model.train(rows, 50));
const scores = model.predict([1, 2, 3]);
console.log(scores.indexOf(Math.max(...scores)));

const later = await create();
later.load(model.save());
console.log(later.train(rows, 50) === model.train(rows, 50));
```

Saved as `examples/web/learn.mjs`, `node examples/web/learn.mjs` prints:

```
6.931471347808838 0.07876191288232803
4
true
```

- `create(seed)` loads the model. The same seed gives the same numbers. The
  default is 0.
- `train(rows, steps)` runs that many steps, or 1, and gives the loss of the
  last one. A row is an array of `T + 1` tokens and a token is a whole number
  below `model.vocab`. What a token stands for is up to your page. If the loss
  of the program reads `batch.mask`, as that of the example does, a row can be
  shorter and then has at least 2 tokens. Each step reads the next `B` rows and
  after the last row comes the first again.
- `predict(tokens)` gives a score for each token that can come next, from the
  last `T` tokens. `T` is `model.context`. The highest score is the most likely
  token. A softmax turns the scores into probabilities.
- `save()` gives a `Uint8Array` with the params that learn, the state of the
  optimizer, the seed and the number of steps. Keep it in IndexedDB or in a file.
- `load(bytes)` goes on from there as if the model had never stopped, bit for bit
  on the same computer and browser. It refuses a file of another program and
  one that is cut. A change of the model, of `B` or of `T` makes another program.
  A new learning rate or a comment does not. A newer frugl may lower your program
  to another graph, so check that it loads an old file before you update a page.

`train` and `predict` run until they are done. For a model that takes long, call
them in a Web Worker so that the page does not freeze. `words.js` works there as
it is. It loads `words.wasm` from its own folder and asks no other server for
anything.

A page with a Content Security Policy needs `'wasm-unsafe-eval'` in its
`script-src`. A browser extension with Manifest V3 needs this line in its
manifest:

```json
"content_security_policy": {"extension_pages": "script-src 'self' 'wasm-unsafe-eval'; object-src 'self'"}
```

The example ran in Chromium as a page with such a policy, in a Web Worker and in
a page and the service worker of an extension. Other browsers were not tried.

**Start from a trained model.** With `model NAME from "file";` the page
fine-tunes a model that you trained before. `freeze` keeps some params as they
are, so only the others learn in the browser. Train a model first:

```
frugl train examples/tiny/tiny.frugl --save examples/tiny/tiny.ck
```

Copy `tiny.frugl` to `examples/tiny/tune.frugl` and change its `model` line to
these two:

```rust
  model     GPT2 from "tiny.ck";
  freeze    wte, wpe, ln*, qkv_*;
```

Then build it:

```
frugl build examples/tiny/tune.frugl --target web -o build/tune
```

The params of the file go into the `.wasm`, so the page needs nothing else. It
has 254,037 bytes here. The frozen params are stored in bf16 or as
`store q8 for frozen;` says. `save()` leaves them out, since the `.wasm` has them,
so with [LoRA](lora.md#lora) a saved model is small. `load` refuses a file that was saved
over other frozen values. A param that the file does not have starts from its
initializer, as in `frugl train`, and the command names it. `create(seed)` draws
it. The file can be a frugl checkpoint, a safetensors file or an llm.c model.

The page has to use the tokens that the model was trained with. For a model
trained on `.txt` files, token 0 is the first character of the sorted set of
characters in all the files of its `data` clause.

**Let it name a whole row.** A model can give one answer for all tokens of a row,
such as the word for a drawing or the kind of a message. Return `[B, V]` scores
and let the loss read the last target only:
`mean(cross_entropy(forward(model, batch.idx), batch.tgt[:, T - 1]))`. A row of
`train` is then the `T` tokens and their answer, and `predict` takes all `T`
tokens and gives a score for each answer. The tokens of a row have to be numbers
below `V` too.

**Predict from columns.** A model of [your own columns](train-on-numbers.md#your-own-columns) answers
in a page too. The one that grades wines takes about 30 KB. On Ubuntu and Debian [prepare `pip`](train-on-numbers.md#your-own-columns) once. Then
train it:

```
pip install numpy safetensors
python3 examples/wine/wine.py
frugl train examples/wine/wine.frugl --save examples/wine/wine.ck
```

Change its `model` line to `model MLP from "wine.ck";` and then:

```
frugl build examples/wine/wine.frugl --target web -o build/wine
```

The module has one typed array for each column that the model reads and `predict`
gives what `frugl predict` writes as `predicted`:

```js
import { create } from "./wine.js";

const model = await create();
model.batch.x.set(numbers);          // 64 rows of 12 numbers, row after row
const grades = model.predict();      // a Float32Array with 64 grades
```

The arrays keep their numbers between calls, so a page writes only what changed.
`predict` gives the memory of the model: copy it with `slice()` if you need it
after the next call. The comment at the top of `wine.js` lists the columns with
their shapes.

**Change a number of the model.** `model.params` has a typed array for each param
that is stored in f32 and not frozen. Write into it and the next `predict` answers with it:

```js
model.params.out_b[0] += 1;          // every grade is now one higher
```

**What it cannot do yet.** A model that learns in the page takes no `accumulate`,
`lines` data, `reward` or pictures and gets an error.

**The same bits as the native step.** One build in the file gives the bits of the
C step of `frugl build` with the portable GEMM: after 5 steps of `examples/tiny`
0 of its numbers differ. The tests in `crates/frugl-cli/tests/web.rs` check that
for three programs. The other build in the file uses relaxed SIMD and `create`
picks it where the browser runs it. It may round a multiply and an add once
instead of twice, so its last bits depend on the processor.

`node scripts/web-speed.mjs build/tune/tune.js` prints how long the first step
and each later step take in Node. With `--chromium` it runs them in headless
Chromium.

The sizes of the `.wasm` for some programs, with both builds in it:

| Program | Params | Bytes |
| --- | --- | --- |
| `docs/teach/count.frugl` | 20,512 | 51,068 |
| `examples/web/words.frugl` | 78,176 | 145,226 |
| `examples/names/names.frugl` | 108,864 | 148,314 |
| `examples/tiny/tiny.frugl` | 27,008 | 154,837 |

They are from clang 18. The size follows the number of layers and params tables,
not how large they are. A server that compresses files sends about a third.

## A web page that trains on the graphics chip

A GPT with 3.2 million params trains on the graphics chip of whoever opens your
page, from a file of 323 KB and with nothing to install. The page needs a browser
with WebGPU. Build a model for it from the program you have. The second command
needs the repo, from `git clone --depth 1 https://github.com/ambujone/frugl && cd frugl`:

```
frugl build examples/shakespeare/shakespeare.frugl --target webgpu -o build/web
node scripts/webgpu-page.mjs build/web/shakespeare.js > speed.html
```

Open `speed.html`. It trains the model on the processor and on the graphics chip,
side by side, and shows the steps per second of both.

`--target webgpu` writes the two files of
[`--target web`](#a-model-that-learns-in-your-web-page) and all of that section
holds for them. The model has one more function:

```js
import { create } from "./shakespeare.js";

const model = await create();
const loss = await model.trainOnGpu(rows, 100);
```

- `trainOnGpu(rows, steps)` does what `train` does and gives a promise of the last
  loss. The page stays usable while it runs. Ask for many steps in one call,
  since the model moves to the graphics chip and back once per call.
- Then `predict`, `save` and `load` work as always, and `train` goes on from there on
  the processor. A model saved by either loads in the other.
- Until the promise is done, `predict` gives the scores from before the call, and
  `train`, `save`, `load` and a second `trainOnGpu` fail with an error that says so.
- If the browser has no WebGPU, or its memory is too small, the promise fails and
  the model is as it was. So a page for everybody turns its button off, trains on
  the graphics chip or else on the processor and turns it on again. If the loss
  breaks, the error is called `LossError` and the processor would break it too:

```js
button.onclick = async () => {
  button.disabled = true;
  try {
    const loss = await model.trainOnGpu(rows, 100).catch((error) => {
      if (error.name === "LossError") throw error;
      return model.train(rows, 100);
    });
    button.textContent = `Train more, the loss is ${loss.toFixed(3)}`;
  } finally {
    button.disabled = false;
  }
};
```

The losses of both are close. Over 50 steps of `examples/shakespeare` they were within
1.1e-6 of those of the C step with the portable GEMM, relative to them, in
Chromium with the software driver SwiftShader. Two runs gave the same bits. The
kernels use no extension of WebGPU. If a program needs something that they
lack, `frugl build` names the line and what to write instead.
