# Train an LLM on preferences (DPO)

<a id="train-on-preferences"></a>
**You show pairs of replies and your model learns to write the better kind.** The example trains SmolLM2-135M-Instruct on
100 pairs. The loss on 20 held-out pairs falls from 0.6931 to 0.0005 in 50 steps. Run the commands in the folder that [holds `examples`](install.md#get-the-examples).
Download the model, train it and talk to it:

```
curl -fL -o "examples/dpo/#1" "https://huggingface.co/HuggingFaceTB/SmolLM2-135M-Instruct/resolve/main/{model.safetensors,tokenizer.json,tokenizer_config.json}"
frugl train examples/dpo/dpo.frugl --tokenizer examples/dpo/tokenizer.json --save dpo.ck
frugl chat examples/dpo/dpo.frugl --load dpo.ck --tokenizer examples/dpo/tokenizer.json
```

The pairs of the example prefer a short answer to the same answer with talk around it.

## Training on preferences (DPO)

DPO teaches a model which of two replies people prefer. frugl trains it
with LoRA from pairs of a chosen and a rejected reply, and the losses and
weights match those of TRL's `DPOTrainer` ([compared below](#compared-with-trl)).
[Write your own loss function](write-your-own-loss.md) shows how to start with any loss.

[examples/dpo](../examples/dpo/dpo.frugl) trains SmolLM2-135M-Instruct with DPO
on 100 pairs that prefer a short answer to the same answer with talk
around it. The commands [at the top](#train-on-preferences) download the
model's files to `examples/dpo`, train and start a chat with the result.

The loss on 20 held-out pairs falls from 0.6931 to 0.0005 in 50 steps, as
[compare_trl.py](../examples/dpo/compare_trl.py) prints it.

<a id="preference-data"></a>
### The format of a DPO dataset

Each line of a DPO dataset holds a prompt, a chosen reply and a rejected reply.
frugl reads OpenAI's preference files and TRL's:

```
{"input": {"messages": [{"role": "user", "content": "2+2?"}]}, "preferred_output": [{"role": "assistant", "content": "4"}], "non_preferred_output": [{"role": "assistant", "content": "22"}]}
{"chosen": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4"}], "rejected": [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "22"}]}
{"prompt": [{"role": "user", "content": "2+2?"}], "chosen": [{"role": "assistant", "content": "4"}], "rejected": [{"role": "assistant", "content": "22"}]}
{"prompt": "2+2?", "chosen": "4", "rejected": "22"}
```

In TRL's form `chosen` and `rejected` are whole conversations, or only the
replies when a `prompt` comes first. A `prompt` string is the user's
message, and the replies after it can be plain strings too. Name the file
in `tokens` as you would a file of conversations. Each pair takes two rows
of a batch: row `2i` is the conversation with the chosen reply and row
`2i + 1` the one with the rejected reply. A batch holds whole pairs, so `B`
is even, and the val file holds pairs too. `batch.mask` marks the tokens of
each reply.

### A DPO program for your model

Start from a LoRA program and add the reference model, the model as it was
before training. With LoRA that is the same forward pass without the LoRA
updates, which this line copies into a function `reference`:

```
frugl new HuggingFaceTB/SmolLM2-135M-Instruct --chat --lora 16 -o dpo.frugl
sed -e '/^fn forward/,/^}/!d' -e 's/fn forward/fn reference/' -e 's/ + lora([^)]*)//g' dpo.frugl > reference.frugl
cat reference.frugl >> dpo.frugl
```

Then add the loss and use it in the `train` block in place of the one that
`frugl new` wrote:

```
const BETA = 0.1;

// log(1 + exp(x)). Its slope at 0, where training starts, is 0.5.
fn softplus[..S](x: f32[..S]) -> f32[..S] {
  return 0.5 * (x + abs(x)) + log(1.0 + exp(-abs(x)));
}

// The log-probability of the reply of each row, as [pairs, chosen or rejected].
fn replies(logits: f32[B, T, V], tgt: i32[B, T], mask: f32[B, T]) -> f32[B / 2, 2] {
  return (-sum(cross_entropy(logits, tgt) * mask, 1)).reshape(B / 2, 2);
}

fn dpo(m: Llama, idx: i32[B, T], tgt: i32[B, T], mask: f32[B, T]) -> f32 {
  let d = replies(forward(m, idx), tgt, mask) - replies(reference(m, idx), tgt, mask);
  return mean(softplus(BETA * (d[:, 1] - d[:, 0])));   // -log sigmoid of the margin
}
```

```
  loss      dpo(model, batch.idx, batch.tgt, batch.mask);
```

Write the model's name from the program in place of `Llama`.
[examples/dpo](../examples/dpo/dpo.frugl) is this program with 50 steps and
a learning rate of 1e-4.

Before the first step LoRA adds nothing, so every margin is 0 and the loss is
ln 2, 0.6931. It falls as the model gives the chosen replies more of its
probability than the reference does. `eval` reports the same loss on the val
pairs. `frugl chat`, `frugl serve` and
[`frugl export --merge-lora`](lora.md#lora) then run and write the
trained model as after any LoRA fine-tune, and PEFT reads its
[LoRA params](lora.md#save-only-what-trained). For a model file that other tools
read:

```
frugl export dpo.frugl --load dpo.ck --merge-lora -o tuned.safetensors
```

The loss is frugl source like the rest of the program, so other preference
losses take a few lines too. SimPO needs no reference: divide each
log-probability by the length of its reply,
`sum(mask, 1).reshape(B / 2, 2)`. ORPO needs no reference either: it adds
the masked cross-entropy of the chosen rows to a margin of their log-odds.
On a tiny model the loss above falls from ln 2 to below 0.5, and the C step
gives the interpreter's losses bit for bit.

### Compared with TRL

[compare_trl.py](../examples/dpo/compare_trl.py) trains examples/dpo with
frugl and with TRL's `DPOTrainer`, both in f32 on the CPU from the same
weights and with the same batches. It passes if every loss of the 50 steps
is within 1e-4 and the LoRA params are within 1e-3 of how far training moved
them. With TRL 1.20 it prints:

| weights | largest difference of a loss | largest difference of a LoRA param |
| --- | --- | --- |
| SmolLM2-135M-Instruct | 2.0e-6 | 4.9e-4 of its change |
| SmolLM2-135M | 3.5e-6 | 1.7e-4 of its change |
