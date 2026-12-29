# Fewer steps

**Train a small GPT to the same loss with 35% fewer tokens.** AI agents changed
its program on a CPU and frugl checked every change before it trained. Run the
end test, on three seeds that no agent saw:

```sh
examples/fewer-steps/endtest.sh
```

```
seed  baseline          agents            agents' tokens
10    1.690627          1.623976          35% fewer, under the baseline
11    1.687427          1.636703          35% fewer, under the baseline
12    1.677389          1.633844          35% fewer, under the baseline
3 of 3 seeds reach the baseline's loss with at least 15% fewer tokens
```

Each number is the loss on the held-out text after the last step of a
[sealed run](../../docs/sealed.md): the baseline after 1000 steps of 2048
characters and the agents' recipe after 650. The numbers come from frugl at
commit 00cfa333. The script downloads
[tiny Shakespeare](https://github.com/karpathy/char-rnn) the first time.

## What changed

[baseline.frugl](baseline.frugl) is a GPT of 3.2M params that learns
Shakespeare one character at a time: 4 layers of 256 channels, a context of
128 and AdamW with a warmup and a cosine decay. Its rate of 2e-3 is the best of
a sweep from 1e-3 to 8e-3.

[agents.frugl](agents.frugl) is the recipe. `diff baseline.frugl agents.frugl`
shows all of it:

- a convolution over the last 3 characters of each channel before attention
  and before the MLP, as the Canon layers of
  [Physics of Language Models, part 4.1](https://arxiv.org/abs/2512.17351).
  It moved the loss more than any other change
- RMSNorm without biases, rotary positions, a norm of the queries and the
  keys, ReLU squared, value embeddings, output projections that start at zero
- Cautious AdamW, a higher rate for the embeddings, the rate flat and then a
  1 - sqrt cooldown to 0

Its step plans 220 MiB in place of 256 MiB. On the last 5% of the text, which
no run read before the end, it scores 1.745, 1.730 and 1.730 where the baseline
scores 1.782, 1.763 and 1.773.

## Let your agent try

[rules.txt](rules.txt) fixes the text, the batch, the score, the seed and the
most steps, params and FLOPs. Your agent may change everything else:

```sh
cd examples/fewer-steps && ./fetch.sh
frugl train agents.frugl --sealed rules.txt
```

- `frugl plan` gives the memory of a change before it trains.
- Before the first step `frugl train` compares a small copy of the program,
  its gradients included, with the interpreter.
- A sealed run proves that no guess reads the character it has to guess. A
  convolution that looked ahead would be refused with its line.
- The same program and seed give the same bits on any number of threads, so
  two runs differ only by the change.
