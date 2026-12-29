# The page that you show your boss

**One command gives you one page: your AI got 100 of 100 new sample invoices right, what it can do
alone, every mistake and what a million cases cost.** Your boss needs no account and no terminal.
The page is one small file that opens on a phone. It loads nothing and sends nothing.

Add `--page report.html` when you score an AI that you made with `frugl new --job`:

```sh
frugl score tickets --page report.html
```

## Try it with three jobs

```sh
git clone --depth 1 https://github.com/ambujone/frugl && cd frugl
cargo install --path crates/frugl-cli    # until a release after 0.5.15 is out
examples/score-page/run.sh tickets    # or orders, invoices or nothing for all three
```

You need Python 3, [Rust](https://rustup.rs) and no GPU. With a release after 0.5.15 you
[install frugl](../../docs/guide.md#install) without Rust. The page is `score-page/tickets.html`.

| Job | New cases right | Counting words | A list of rules | Before the training |
|---|---|---|---|---|
| Support tickets into 10 queues | 160 of 176 | 159 | 101 | 0 |
| Orders into 4 fields | 52 of 52 | | 51 | 0 |
| Invoices into 5 fields | 100 of 100 | | | 0 |

One run for each job with seed 0. The model is
[SLM4ALL-v1](https://huggingface.co/slm4all/SLM4ALL-v1) of 2026-12-10 with 135 million params.

The page tells you when you need no AI. For these tickets counting words is as good and the page
says so.

## What the page answers

- **How good is it?** The right answers on the cases that were kept back from the training and the
  range to expect on many more.
- **Is it better than today?** Next to it stand counting words, always the same answer, the AI
  before the training and any tool that you use now. Save the answers of that tool to a table with
  the columns `question` and `answer` and add `--other today.csv`.
- **What can it do alone?** You accept 1, 2, 5 or 10 wrong ones in 100 answers and see how many
  cases go out alone and how many go to a person. `--wrong 3` adds a limit of your own.
- **Where is it wrong?** Every wrong answer stands next to the right one.
- **What does it save?** Type what an hour of the computer and a case done by a person cost.
- **Can somebody else repeat it?** The command, the date and the SHA-256 of each file are there.

With `-o answers.jsonl` the last line has all numbers of the page. Each line before has a case with
how `sure` the model is of its answer. A case goes out alone if that is above the `sure_above` of
the line that you chose. `frugl serve` gives the same number if you ask for `logprobs`: add up those
of the answer and take the exponential.

## The data

- Tickets: [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets) by PolyAI, CC BY 4.0,
  its 10 largest queues.
- Orders: [Electronics orders](https://huggingface.co/datasets/May-Ma/electronics_order_extraction_en_v1)
  by May-Ma, CC BY 4.0.
- Invoices: [Halo invoices](https://huggingface.co/datasets/HIMANSHUKUMARJHA/halo-ft-hf-invoice-extraction),
  CC0, the first 1,000. They are made up.

[The marks](MARKS.md) were written down before the first training.
