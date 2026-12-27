# Sort medical papers with a private AI model

This is a job where a private AI model is essential. A paper that is not published yet should not
leave your computer.

**473 of 500 new papers right and 221 before the training.** Claude Opus also got 473. Ask it
yourself:

```
echo "Title: Evening walks and blood pressure in older adults. Abstract: We assigned 240 adults over 65 by chance to a 30 minute walk each evening or to their usual routine. After 12 weeks systolic blood pressure had fallen by 6 mmHg in the walking group and by 1 mmHg in the control group." |
  frugl chat ambuj1/medical-paper-sorter-0.6b-frugl --temperature 0 --system "Sort the medical paper by kind of study. Answer with one of: randomized trial, systematic review, case report, observational study, review."
```

```
randomized trial
```

On Ubuntu run `sudo apt install libopenblas-dev` first for an answer in 7.3 seconds on 4
processor cores.

<sub>It downloads 1.2 GB. Qwen3-0.6B learned from 5,051 papers with PubMed's labels in 3
hours and 11 minutes on one Kaggle T4. On the GPU of a MacBook Air a paper took 0.27 seconds.
[The test](https://huggingface.co/ambuj1/medical-paper-sorter-0.6b-frugl).</sub>

**Try it first.** [Paste a paper in your browser](https://huggingface.co/spaces/ambuj1/medical-paper-sorter)
and an LLM says what kind of study it is. It loads about 350 MB once.

**Together with Claude Opus the bill fell by 79%.** Hard papers still went to Claude Opus and [480 of
500 were right against 473](https://github.com/ambujone/promptjit/blob/main/docs/research-lab.md) for
Claude Opus alone, at list price.
