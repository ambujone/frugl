# Train one LLM on two computers

**Train one model 1.78 times as fast with a second computer. Both end with the same file.** We measured that on two
machines with 4 CPU cores each in one data centre. The longer a step takes, the closer you get to twice the speed.
Both need frugl 0.5.15 or newer. Add `--host` to your command on the first computer:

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

<sub>The 1.78 times: 12.5 seconds a step in place of 22.2 with `--parts 2,2` on one machine. LoRA of rank 16 on
[CulTURLU-Gemma3-1B](https://huggingface.co/ytu-ce-cosmos/CulTURLU-Gemma3-1B) (15 December 2026), 4 rows of 256 tokens a
step and 1.0 Gbit/s between the machines
([the test](https://github.com/ambujone/frugl/blob/main/bench/two-computers.md)).</sub>

## How the computers share a step

You need nothing below to train. It says what the two computers send each other and when the bits stay the same.

- **The start.** The computer with `--host` waits and prints the command for the other one, with `--join`, its address
  and a code. Both need the same version of frugl and the same program, data and weights.
- **One step.** `accumulate N;` in the train block gives a step N batches. They are cut in two parts. Each computer sums
  the gradients of its part and sends them to the other in bf16. Both add the second part to the first and make the same
  update. A program without `accumulate` takes two batches a step.
- **How many each takes.** frugl times one batch on both and cuts the N batches by their speed. A larger N lets it cut
  closer. `--parts 3,1` sets the cut yourself: 3 for the computer with `--host`.
- **When one leaves.** The other one computes both parts from that step on. Nothing is lost and the file is the one that
  both would have written.

**When you get the same bits.** The weights depend on the cut and not on which computer took which part. So one computer
with `--parts 3,1` writes the same file as two, if all have the same kind of processor or GPU and the same backend. These
round in other places:

- a run without `--parts`, which sums the whole step in one go
- a Mac and an NVIDIA card
- two kinds of CPU

frugl compares the weights at every step and after the last one. If they part, the computer with `--host` goes on alone
and the other one stops.

**Who can take part.** The port opens with `--host` only and closes when the other computer is there. The code has 128
random bits and works for one run. Each side proves that it knows the code without sending it. Every message is encrypted
and signed with keys made from the code, with the SHA-256 that is part of frugl. Keep the code to yourself: whoever has it
and a recording of the network can read the gradients.

**Through ssh.** You can use a link that you already trust. Start the first computer with `--host`. Open the way on the
second one with `ssh -N -L 50123:127.0.0.1:50123 you@first`, with the port that the first one printed. Then write `--join
127.0.0.1:50123/CODE` there.
