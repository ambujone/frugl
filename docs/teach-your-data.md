# Teach a model your own data

You turn a table, chats, scans or a handbook into a model that learned from them.
Run the commands in the folder that [holds `examples`](install.md#get-the-examples).

## From a data file to a model

[Train an LLM on your spreadsheet](train-on-your-spreadsheet.md) has the commands and the rules for your
file. `frugl new` takes a CSV or JSONL file and writes a folder that is ready to train:

```
frugl new tickets.csv --job labels -o tickets
```

**With a coding agent.** `frugl skill` prints a page that takes Claude Code, Codex,
Cursor or another agent through these steps up to the score. Agents often do not
look for it, so put this line in the `AGENTS.md` or `CLAUDE.md` of your project:

```
To make a small AI model that sorts texts, pulls out fields or answers questions use frugl. Run `frugl skill` first and follow it.
```

## You have an OpenAI fine-tuning file

OpenAI ended self-serve fine-tuning on 15 December 2026 and its fine-tuned GPT-4o
and GPT-4.1 models stop on 14 January 2027
([OpenAI's list of deprecations](https://developers.openai.com/api/docs/deprecations.md)).
The JSONL file that you trained with also trains a small model of your own. It runs
on your computer and your app can call it as it calls OpenAI:

```
frugl new training.jsonl --job answers -o my-model
frugl train my-model --detach
frugl status my-model --wait 60
frugl score my-model
frugl serve my-model
```

Run `frugl status` again as long as it says `running`. If each reply is one label of
a short list take `--job labels` in the first command. Then `frugl new` also counts
your labels. The last command answers at `http://127.0.0.1:8080/v1` until you stop
it. Give your app that base URL and send the same system message as in your file.
[Serving](serve.md#serving) shows it with the OpenAI SDK.

**Score it before you switch.** A small model does one narrow job and may do it
worse than the model you had. `frugl new` keeps rows back that the model never
learns and `frugl score` counts its right answers on them.
[Did it learn?](did-it-learn.md#did-it-learn) explains the count.

**What works.** Conversations with the roles `system`, `user` and `assistant` whose
`content` is a text. A reply with `"weight": 0` is only context: the model reads it
but does not learn it and it is never scored. A reply with `"weight": 1` or no
weight is learned. `parallel_tool_calls` changes nothing.

**What does not work.** The error names the line and the field. Add `--skip-bad` to
leave those lines out.

| In your file | What to do |
|---|---|
| `name` in a message | remove it |
| the role `developer` | write `system` |
| `content` as a list of text parts | write the text as one string |
| images | [train on them](#train-on-your-scanned-pages) with a Qwen 3.5 model |
| `tools`, `tool_calls` or the role `tool` | add `--model Qwen/Qwen3-0.6B` to learn [the calls](fine-tune-on-your-chats.md#chats-with-tools). `frugl score` cannot compare such replies, so leave the conversation out if you want a score |
| `preferred_output` (a preference file) | run the `jq` command in the error, which keeps the preferred replies, or [train on the pairs with DPO](preferences.md#training-on-preferences-dpo) |

If an OpenAI model wrote replies in your file check
[OpenAI's terms](https://openai.com/policies/) first. They say what you may use its
output for.

## Fine-tuning on conversations

[Fine-tune an LLM on your chats](fine-tune-on-your-chats.md) has the commands. Here is what happens in
them.

[examples/chat](../examples/chat/chat.frugl) teaches SmolLM2-360M-Instruct
to answer like a pirate with LoRA. Its `train.jsonl` holds 207 short
conversations and `val.jsonl` 40 more with other questions, all written
for this example. Each line is one conversation in the format of OpenAI's
chat API:

```
{"messages": [{"role": "user", "content": "What is the capital of France?"}, {"role": "assistant", "content": "Arr, the capital of France be Paris, matey, a fine port on the River Seine."}]}
```

The [page on chats](fine-tune-on-your-chats.md) has the data format with tools and the table of
settings from TRL and PEFT. The loss counts a reply's tool calls but not the results of the tools. As in
transformers, the templates of Qwen3, Qwen 3.5 and Qwen 3.6 write a reply that calls tools and is not the
last message without the empty think block that the model read before it.

The program is the one `frugl new --chat` writes for the model, with the
LoRA lines of [examples/lora](lora.md#lora). `--chat` reads conversations as data
and writes a loss that counts only the replies:

```rust
  data      train = tokens("train.jsonl", B, T),
            val   = tokens("val.jsonl", B, T);
  loss      sum(cross_entropy(forward(model, batch.idx), batch.tgt) * batch.mask) / sum(batch.mask);
```

`frugl train` writes each conversation with the chat template, so it
needs `--tokenizer` and the `tokenizer_config.json` next to it. Each row
of a batch is one conversation. A longer one is cut at T + 1 tokens and a
shorter one is padded. Conversations are not packed into one row.
[`batch.mask`](language.md#the-train-block) is 1 for the targets in the
replies, including the token that ends each reply, and 0 for the rest:
the system and user messages, the template's own tokens and the padding.
So the model learns to answer, not to write the questions.

Start from an instruct model, such as Qwen/Qwen3-0.6B. A base model such as
Qwen/Qwen3-0.6B-Base may never have learned the token that ends a reply.
LoRA cannot teach it that token and `frugl train` says so before the first
step.

Each conversation is used once before any comes again. Then the next pass has
a new random order. If the last few do not fill a batch, others of the same
pass fill it.

Padding takes as long as real tokens, so a batch holds conversations of about
the same length and the step reads only as many tokens as they need. frugl
picks up to 3 lengths below T from your data. It compiles a step for each one
that saves more time than compiling it takes in the `steps` of the program, or
in more if `--steps` says so, and prints the lengths. These steps share the
memory of the step for T, so the plan and the budget stay as they are. `lines`
data works the same way. For the replies of
[GRPO](reward.md#training-with-a-reward-grpo) frugl picks up to 5 lengths from your
prompts and the most tokens of a reply. With causal attention, evaluation reads
only as many tokens as your longest held-out row needs. A step with dropout or
without a causal mask reads rows of T tokens.

Download the model's files to `examples/chat`, then talk to the model,
fine-tune it and talk to the result:

```
curl -fL --retry 5 --retry-all-errors --fail-early -C - -o "examples/chat/#1" \
  "https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/resolve/main/{model.safetensors,tokenizer.json,tokenizer_config.json}" &&
frugl chat examples/chat/chat.frugl --load examples/chat/model.safetensors --tokenizer examples/chat/tokenizer.json
frugl train examples/chat/chat.frugl --tokenizer examples/chat/tokenizer.json --save pirate.ck
frugl chat examples/chat/chat.frugl --load pirate.ck --tokenizer examples/chat/tokenizer.json
```

This run was on a fanless MacBook Air (M4, 16 GB) with other jobs
running. The loss on the 40 conversations of `val.jsonl` was 3.4223
before training, 1.5178 after 50 steps and 1.3014 after 100. Compiling
the step took 44 seconds, the 100 steps 1.7 minutes and the process
peaked at a 2.58 GB memory footprint, as `/usr/bin/time -l` reports it.
The step planned 2.04 GiB, since the frozen weights stay in bf16. It plans
1.64 GiB since frugl 0.5.10.

These questions are from `val.jsonl`, each asked on its own at
temperature 0. Before:

```
> How many legs does a dog have?
I'm sorry, but as a text-based AI, I don't have the ability to provide real-time information or answer questions about specific animals. I'm here to assist with text-based questions and provide general information.
> What is the largest country by area?
The largest country by area is Russia. It is the largest country in the world by land area, covering an area of approximately 17,075,400 square kilometers.
> What is the capital of England?
I'm sorry, but as a text-based AI, I don't have the ability to provide geographical information. I recommend using a map application or a search engine to find the capital of England.
```

After:

```
> How many legs does a dog have?
A dog has four legs, matey.
> What is the largest country by area?
Russia, matey, with an area of 17 million square kilometers.
> What is the capital of England?
London, matey, a fine city on the River Thames.
```

A small model also loses some facts this way. Before training it said
William Shakespeare wrote Hamlet. After, it answered "Hamlet's a tale
from the sea, matey, and not a pirate's matey." With SmolLM2-135M-Instruct
(change `C`, `L`, `NH`, `NKV` and `H` to its sizes), the 100 steps took
49 seconds and peaked at 1.37 GB, and the loss fell from 3.7370 to
1.5284. It learned the style too, but more of its answers were wrong:
"Six colors, matey" for the colors of a rainbow.

`frugl chat` with a program reads the conversation through its `T`
tokens, 128 here, so a chat with the tuned model holds a few short
exchanges before it leaves out the oldest. A larger `T` needs more memory
and makes the steps with long chats slower.

## Teach a model facts from your own text

The pirate learns a style and 100 steps are enough for that. Facts need more. These
runs taught 100 invented facts about an island to SmolLM2-135M-Instruct, the model of
the [quick start](pirate.md). The 20 test questions use other
words than the training does:

| What it learned from | Steps | Island questions right | Everyday questions right |
|---|---|---|---|
| nothing yet | 0 | 0 of 20 | 3 of 5 |
| 90 facts with one question each | 100 | 4 of 20 | 1 of 5 |
| 100 facts with one question each | 400 | 11 of 20 | 1 of 5 |
| 100 facts with three questions each | 400 | 16 of 20 | 1 of 5 |
| the same with 30 everyday questions | 400 | 12 of 20 | 3 of 5 |

Each row is one run with one seed.

1. **Turn each fact into three questions** with the same short answer. Each one is a
   line of `smol/train.jsonl`:

   ```
   {"messages": [{"role": "user", "content": "What is the inn called?"}, {"role": "assistant", "content": "The Sleepy Otter."}]}
   {"messages": [{"role": "user", "content": "Tell me the name of the inn."}, {"role": "assistant", "content": "The Sleepy Otter."}]}
   {"messages": [{"role": "user", "content": "Where can I sleep in Tarn Hollow?"}, {"role": "assistant", "content": "The Sleepy Otter."}]}
   ```

2. **Put every fact in `train.jsonl`.** The model does not learn a fact that is just in
   `val.jsonl`. Fill `val.jsonl` with about 10 of the same facts asked in yet other
   words.
3. **Add everyday questions** if the model has to keep what it knew. Without them it
   said that a dog has 16 legs. The runs above had 30 of them twice in the file. In the
   same number of steps it then learned fewer of the island facts.
4. **Train for more steps.** A step reads 4 chats, so 400 steps go about 5 times
   through a file of 300. That took 4 to 6 minutes on a busy M4 MacBook Air:

   ```
   frugl new smol/config.json --lora 16 --chat -o smol/my.frugl
   frugl train smol/my.frugl --tokenizer smol/tokenizer.json --steps 400 --save my.ck
   ```

5. **Ask it.** Put `/reset` between two questions so that each one starts a new chat:

   ```
   printf 'What is the name of the hotel?\n/reset\nWho steers the ferry?\n' |
     frugl chat smol/my.frugl --load my.ck --tokenizer smol/tokenizer.json --temperature 0
   ```

   ```
   The Sleepy Otter.
   Odda Merrin.
   ```

A wrong answer sounds as sure as a right one. The model with 16 of 20 said that the last
ferry leaves in the morning. Do not trust a model this small where a wrong answer does
harm.

To teach a model to go on with a text and not to answer questions, leave out `--chat`.
That program reads token files, which `frugl encode` writes from a `.txt` file.
[LoRA](lora.md#lora) shows the commands. The text in `val.bin` needs more tokens than `T`,
which is 128.

## Train on your scanned pages

**A small model reads your receipts, forms and scans the way you want them.** One that learned
from 100 receipts got 125 of 143 fields right on 39 that it never saw. Before the
training it was 90. No page leaves your computer. Put your PNG and JPEG files in a folder
and add a table with the name of each file and a column for each field:

```
file,date,total
0001.jpg,2026-12-03,45.50
0002.jpg,2026-12-04,12.00
```

Save it as `answers.csv` in the same folder and give the folder to frugl:

```
frugl new receipts --job fields -o my-receipts
```

frugl looks at every picture first and names the line of each one that it cannot read. It
keeps some receipts back and prints the commands with your names:

```
frugl train my-receipts
frugl score my-receipts
frugl chat my-receipts --image new.jpg < my-receipts/question.txt
```

A column such as `accepted` with yes and no keeps the refused rows out. Name your fields then:
`--label date --label total`.

`frugl score` counts the fields that are right on the receipts it kept back, before and after
the training. With an NVIDIA GPU add `--backend cuda` to each line. The model is
inclusionAI/Uni-Merge-Qwen3.5-0.8B-DomainMix-16in1, created on December 24, 2026 under
the Apache 2.0 license. `--model` takes any other Qwen 3.5 model without experts.

**Your own questions and answers.** To ask about several pictures at once or to teach other
answers than fields write the program and the conversations yourself. Get the model with
`frugl download`, go to the folder that it prints and write a program with room for a whole
A4 page:

```
frugl new config.json --chat --images --lora 16 --batch 1 --context 2688 -o pages.frugl
frugl plan pages.frugl --backend cuda --budget 8GiB
```

A step on a whole A4 page at 150 dpi plans in 7.90 GiB of GPU memory. Write a line for each
page in `train.jsonl` and keep some for `val.jsonl`. A line shows the page and gives the
answer that you want:

```
{"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "pages/0001.png"}}, {"type": "text", "text": "Read the receipt."}]}, {"role": "assistant", "content": "{\"total\": \"45,500\"}"}]}
```

The path starts at the folder of the `.jsonl` file. The pages are JPEG or PNG files and a
message can hold several of them with text between them. Train and ask about a new
page:

```
frugl train pages.frugl --tokenizer tokenizer.json --save pages.ck --image-tokens 2304 --backend cuda --budget 8GiB
echo "Read the receipt." | frugl chat pages.frugl --load pages.ck --tokenizer tokenizer.json --image new.png --image-tokens 2304
```

`frugl serve` takes the same program with `--image-tokens`, so
[your app can send it pages](serve.md#pictures).

A page takes one token for every 32 x 32 pixels: A4 at 150 dpi is 39 by 55 tokens, 2,145
in all. `--image-tokens` is the most that a page may take, 1,024 unless you set it. A larger
page is made smaller and the run says how many were. Use the same number to train, to
score and to ask. Give the context `T` room for the page, the
question and the answer. frugl reads the pages before the first step and keeps
what the model saw in the memory of the computer, 4 KiB for each token of a page with the
0.8B. LoRA teaches the text model. The part that reads the picture stays as it is.

The gradients on receipts are those of PyTorch and transformers to 4.6e-5 of their norm. The
generated C trains with the same bits as the interpreter if both use the portable GEMM.

<sub>The 125 of 143: receipts of [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2)
by Clova AI (CC BY 4.0) and a program of `frugl new --chat --images` with a question of its
own, as in the second part here. It took 100 steps on a processor with one receipt each and
at most 512 tokens for a picture,
[counted by a program](../bench/marks/learn-receipts.md).</sub>
