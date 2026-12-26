# Examples

You can teach a small AI your own work. Pick the example that is closest to it and
put your own rows in. Your data stays on your computer and you pay nothing for a call.

**Teach a small model a real job**

- [support](support): Qwen3-0.6B learns a shop's support rules from 6,000 old chats.
  **It got 42 of 400 new chats right before and 314 after.** With the best prompt it
  got 190. Its README has the commands and the results.
- [jobs](jobs): Qwen3-0.6B learns to read receipts, write SQL, understand a home
  assistant or work out numbers from company reports. **It got 2 of 187 receipts right
  before and 154 after.** With the best prompt it got 87. One command runs a job from
  the download to the score.
- [agent](agent): an agent that looks up answers in a database gets better at its own
  work, without a change to its code. **It got 61 of 173 new questions right before and
  118 after.** One command runs it from the download to the score.
- [how-many](how-many): how many examples do you need? SmolLM2-135M learns three jobs
  from 50 to 3,000 examples. **About 300 are enough to sort messages or read receipts.**
  Each result stands next to the best simple rule.
- [requests](requests): 254 requests to a home assistant and the kind of each.
  It is the first example on the page of `frugl app`.
- [injection-test](injection-test): can a hidden command in a message fool your model?
  Fixed attacks and a search for a new one tell you in about a minute.
- [chat](chat/chat.frugl): teaches SmolLM2-360M-Instruct to answer like a
  pirate
  ([guide](https://github.com/ambujone/frugl/blob/main/docs/guide.md#fine-tuning-on-conversations)).
  `frugl train examples/chat/chat.frugl --tokenizer examples/chat/tokenizer.json --save pirate.ck`

Run the commands from the folder that holds `examples`. If an example needs a model or
a dataset first, its guide link has the download.

**Start with no download**

- [tiny](tiny/tiny.frugl): a 27,008-param GPT that learns nursery rhymes.
  `frugl train examples/tiny/tiny.frugl --save tiny.bin`
- [nan](nan/nan.frugl): a character model whose loss turns NaN at step 25.
  frugl stops there and names the line to change and what to write.
  `frugl train examples/nan/nan.frugl`
- [names](names/names.frugl): a 108,864-param GPT that learns a list of
  names and makes up new ones. It is short because it uses the
  [parts that come with frugl](https://github.com/ambujone/frugl/blob/main/docs/language.md#parts-that-come-with-frugl).
  `frugl train examples/names/names.frugl --save names.bin`
- [muon](muon/muon.frugl): the tiny GPT trained with Muon, an optimizer
  written in the program that multiplies matrices in its step. AdamW
  updates the embeddings, the norms and the biases.
  `frugl train examples/muon/muon.frugl`
- [overnight](overnight): a script tries six changes to a model, three
  honest and three that cheat, and frugl trains the honest ones and stops each
  cheat by name. No AI needed.
  `examples/overnight/overnight.sh`
- [research](research): let an AI improve a model overnight.
  `frugl train --sealed` refuses a run that trains on val, changes the
  eval or spends more than the rules allow, and names the cheat.
  `frugl train examples/research/baseline.frugl --sealed examples/research/rules.txt`
- [mlp](mlp.fgir): a two-layer MLP as Graph IR with a hand-written
  backward pass.
  `frugl run examples/mlp.fgir --set x=1,2,0,0,-1,1 --set y=7,1.5,1,2 --set lr=0.5`
- [mlp_forward](mlp_forward.fgir): the same MLP with the backward pass
  derived by frugl.
  `frugl grad examples/mlp_forward.fgir --opt sgd`

- [web](web/words.frugl): a web page with a text box. A small GPT in the page
  learns from what you type and suggests the next word
  ([guide](https://github.com/ambujone/frugl/blob/main/docs/guide.md#a-model-that-learns-in-your-web-page)).
  `frugl build examples/web/words.frugl --target web -o examples/web`

**Train from scratch**

- [questions](questions/questions.frugl): a small GPT that learns the answers
  to 184 short questions and answers them in `frugl chat`
  ([guide](https://github.com/ambujone/frugl/blob/main/docs/from-questions-to-chat.md)).
  `frugl train examples/questions/questions.frugl --save my.ck`
- [cnn](cnn/cnn.frugl): a small CNN that reads handwritten digits.
  `mnist.py` downloads them and writes each one as a line of text.
  `python3 examples/cnn/mnist.py`,
  `frugl train examples/cnn/cnn.frugl --save cnn.ck` and
  `frugl score examples/cnn/cnn.frugl --load cnn.ck --no-untrained`
- [cifar](cifar): a small CNN that tells cats, ships and eight other kinds of
  things apart on color photos. Its README compares it with the same model in
  PyTorch. `python3 examples/cifar/cifar.py` downloads the photos.
  `frugl train examples/cifar/cifar.frugl --save cifar.ck`
- [wine](wine): a small model that guesses the grade of a wine from twelve
  numbers about it. It shows how to train on
  [columns of your own](https://github.com/ambujone/frugl/blob/main/docs/guide.md#your-own-columns)
  and its README compares it with the same model in PyTorch.
  `python3 examples/wine/wine.py` downloads the wines.
  `frugl train examples/wine/wine.frugl --save wine.ck`
- [shakespeare](shakespeare/shakespeare.frugl): a small GPT that writes
  plays one character at a time
  ([guide](https://github.com/ambujone/frugl/blob/main/docs/guide.md#shakespeare)).
  `frugl train examples/shakespeare/shakespeare.frugl --save shakespeare.bin`
- [nanogpt](nanogpt): nanoGPT on Shakespeare by characters in 58 lines. Its
  README compares the losses with those of the PyTorch original. Run
  `examples/shakespeare/fetch.sh` first to download the text.
  `frugl train examples/nanogpt/nanogpt.frugl --save nanogpt.ck`
- [autoresearch](autoresearch): the GPT of Karpathy's autoresearch on nursery
  rhymes. Its layers differ from each other and one loop writes them all. Its
  README compares the losses with those of the PyTorch original.
  `frugl train examples/autoresearch/autoresearch.frugl --save autoresearch.ck`
- [designs](designs): seven designs of today's open models, such as Gated
  DeltaNet, sparse attention, a mixture of experts and masked diffusion, in at
  most 150 lines each. Its README compares their losses with those of the
  PyTorch models.
  `frugl train examples/designs/moe.frugl --save moe.ck`
- [nemotron](nemotron): Nemotron-Labs-Cascade-3-30B-A3B and
  Nemotron-3-Nano-4B in 133 lines each, with Mamba-2 and attention layers and
  a LoRA ([page](https://github.com/ambujone/frugl/blob/main/docs/three-ways.md)).
  `frugl plan examples/nemotron/cascade-3.frugl --sample --weights q4`
- [muon/nanogpt](muon/nanogpt.frugl): the same nanoGPT with Muon. It reaches
  each loss in about 60% of the steps of AdamW
  ([results](muon/README.md)).
  `frugl train examples/muon/nanogpt.frugl --save nanogpt.ck`
- [tinystories](tinystories/stories.frugl): a 7.6M-param GPT that writes
  short stories
  ([guide](https://github.com/ambujone/frugl/blob/main/docs/guide.md#tinystories)).
  [llama.frugl](tinystories/llama.frugl) is a Llama of the same size and
  [gqa.frugl](tinystories/gqa.frugl) adds grouped-query attention.
  `frugl train examples/tinystories/stories.frugl --tokenizer examples/tinystories/gpt2_tokenizer.bin --save stories.ck`

**Run and fine-tune a downloaded model**

- [quickstart](quickstart/frugl-quickstart.ipynb): a notebook that fine-tunes
  and chats with models on a free Kaggle GPU.
  [Open it in Kaggle](https://www.kaggle.com/code/adwee59412/frugl-quickstart).
- [gpt2-124m](gpt2-124m/gpt2.frugl): fine-tunes GPT-2 124M
  ([guide](https://github.com/ambujone/frugl/blob/main/docs/guide.md#gpt-2-124m)).
  The memory plan needs no download.
  `frugl plan examples/gpt2-124m/gpt2.frugl --budget 1.75GiB`
- [smollm2](smollm2/smollm2.frugl): SmolLM2-135M from its Hugging Face files
  ([guide](https://github.com/ambujone/frugl/blob/main/docs/guide.md#smollm2-135m-from-hugging-face)).
  `frugl sample examples/smollm2/smollm2.frugl --load examples/smollm2/model.safetensors --tokenizer examples/smollm2/tokenizer.json --prompt "Once upon a time"`
- [qwen2.5](qwen2.5/qwen2.5.frugl): Qwen2.5-0.5B from its Hugging Face files
  ([guide](https://github.com/ambujone/frugl/blob/main/docs/guide.md#qwen25-05b-from-hugging-face)).
  `frugl sample examples/qwen2.5/qwen2.5.frugl --load examples/qwen2.5/model.safetensors --tokenizer examples/qwen2.5/tokenizer.json --prompt "The capital of France is"`
- [qwen4](qwen4/one_t4.py): trains Qwen4-35B-A3B to turn requests to a home
  assistant into actions, with LoRA and 4-bit weights on one T4 of a free Kaggle
  machine. A step of 512 tokens takes 5.5 s and 13.45 GiB of the GPU
  ([guide](https://github.com/ambujone/frugl/blob/main/docs/guide.md#qwen4-35b-a3b)).
  `python3 -u examples/qwen4/one_t4.py`
- [lora](lora/lora.frugl): LoRA on SmolLM2-135M in a few added lines
  ([guide](https://github.com/ambujone/frugl/blob/main/docs/guide.md#lora)).
  `frugl train examples/lora/lora.frugl --tokenizer examples/lora/tokenizer.json --save lora.ck`
- [adapters](adapters/adapters.frugl): four LoRA adapters of SmolLM2-135M in one
  step, each with its own text and learning rate
  ([guide](https://github.com/ambujone/frugl/blob/main/docs/guide.md#several-adapters-in-one-step)).
  `frugl train examples/adapters/adapters.frugl --save examples/adapters/learned.safetensors`

**Train on preferences**

- [dpo](dpo/dpo.frugl): DPO with LoRA on SmolLM2-135M-Instruct from pairs of
  a chosen and a rejected reply
  ([guide](https://github.com/ambujone/frugl/blob/main/docs/guide.md#training-on-preferences-dpo)).
  `frugl train examples/dpo/dpo.frugl --tokenizer examples/dpo/tokenizer.json --save dpo.ck`

**Train with a reward**

- [grpo](grpo/grpo.frugl): teaches SmolLM2-135M-Instruct to add two-digit
  numbers
  ([guide](https://github.com/ambujone/frugl/blob/main/docs/guide.md#training-with-a-reward-grpo)).
  `frugl train examples/grpo/grpo.frugl --tokenizer examples/grpo/tokenizer.json --save sums.ck`
- [checkers](checkers): reward scripts for unit tests, JSON and SQL. Its
  README has the commands.
- [memsafe](memsafe): tasks and a reward for fixing memory-safety bugs in C.
  Its README has the commands.
