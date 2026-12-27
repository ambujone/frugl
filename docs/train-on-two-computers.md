# Train one LLM on two computers

**Train one model 1.78 times as fast with a second computer. Both end with the same file.** We measured that on two
machines with 4 CPU cores each in one data centre. The longer a step takes, the closer you get to twice the speed.
`--host` comes with frugl 0.5.15. Until then install frugl [from source](guide.md#from-source) on both.
Add it to your command on the first computer:

```
frugl train my-ai/job.frugl --tokenizer my-ai/tokenizer.json --save my-ai/learned.ck --host
```

It prints the command for the other computer. Copy the folder `my-ai` there and run the printed line,
which ends like this:

```
--join 192.168.1.5:50123/0f3a5c...
```

`my-ai` is the folder from [Fine-tune an LLM on your chats](fine-tune-on-your-chats.md). To see it work
before you have data, take the example that comes with frugl:

```
frugl train examples/tiny/tiny.frugl --save tiny.ck --host
```

Use two computers of the same kind, such as two Macs with the same chip or two PCs with the same NVIDIA
card, in the same network.

## What frugl does for you

- **The faster computer takes more.** frugl times both before the first step and shares the batches of a
  step by their speed.
- **You can close one of them.** The other one goes on alone from the same step and ends with the model
  that both would have made.
- **You see at once if the files differ.** frugl compares the program, the data and the weights on both
  before the first step and names the one that is different.
- **Only your two computers take part.** The port opens when you write `--host`, takes one computer that
  has the code and closes. All that they send is encrypted.

## Get the same model with one computer

The run prints how it shared the batches, such as `--parts 2,2`. One computer of the same kind with that
option writes the same file, bit for bit:

```
frugl train my-ai/job.frugl --tokenizer my-ai/tokenizer.json --save my-ai/again.ck --parts 2,2
```

How the computers share a step is in [Two computers](guide.md#two-computers).

<sub>The 1.78 times: 12.5 seconds a step in place of 22.2 with `--parts 2,2` on one machine. LoRA of rank 16 on
[CulTURLU-Gemma3-1B](https://huggingface.co/ytu-ce-cosmos/CulTURLU-Gemma3-1B) (15 December 2026), 4 rows of 256 tokens a
step and 1.0 Gbit/s between the machines
([the test](https://github.com/ambujone/frugl/blob/main/bench/two-computers.md)).</sub>
