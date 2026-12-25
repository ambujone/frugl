---
title: Sort medical papers in your browser
emoji: 📄
colorFrom: blue
colorTo: yellow
sdk: static
app_file: index.html
header: mini
license: mit
short_description: An AI that you own sorts medical papers in this tab
models:
  - ambuj1/medical-paper-sorter-0.6b-frugl
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

# Sort medical papers in your browser

**Paste a paper and an AI says what kind of study it is.** It runs in this tab.
There is no account and no server, and what you type never leaves the page.

## Now build one that you own

Put your texts and their labels in a CSV file with the columns `text` and `label`:

```
brew install ambujone/tap/frugl
frugl new papers.csv --job labels -o my-sorter
```

It checks your file and prints the commands to train, score and ask your own AI.

**[Get frugl on GitHub, free and open source](https://github.com/ambujone/frugl)**

<sub>[The model](https://huggingface.co/ambuj1/medical-paper-sorter-0.6b-frugl) is Qwen3-0.6B
that learned with frugl. [wllama](https://github.com/ngxson/wllama) runs it here with
[llama.cpp](https://github.com/ggml-org/llama.cpp), both under the MIT license.</sub>
