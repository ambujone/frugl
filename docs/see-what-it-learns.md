# See which tokens your LLM trains on before you fine-tune

<a id="see-what-your-model-will-learn-before-you-train-it"></a>
**Paste one chat and see every word your model learns from and every word it skips.** With 9 of 20
popular chat models of December 2026 it finds a place where training with TRL or Unsloth is not what the
model reads when it answers. You see it in seconds and not after a night of training:

```
frugl check Nanbeige/Nanbeige4.3-3B --chat chats.jsonl --page learns.html
```

The page `learns.html` shows your chat with the learned words marked and the others grey.

You need [frugl](install.md#install), which is free and open source. The model
([Nanbeige 4.3](https://huggingface.co/Nanbeige/Nanbeige4.3-3B) of 8 December 2026 here) can be any id on
Hugging Face, a folder with a `tokenizer.json` and a chat template or your `.frugl` program. Only the
tokenizer and the template download and never the weights. You need no GPU and no Python. The
command needs frugl 0.5.16 or newer.

<a id="what-you-see"></a>
## Which tokens does Unsloth train on? An example

With Unsloth Nanbeige 4.3 learns from 13 of the 42 tokens of this chat and `frugl check` shows which:

```
$ frugl check Nanbeige/Nanbeige4.3-3B --chat chats.jsonl --tool unsloth
With Unsloth the model learns from 13 of 42 tokens:

 reads | <|im_start|>system
       | You help with invoices.<|im_end|>
       | <|im_start|>user
       | When is invoice 2041 due?<|im_end|>
       | <|im_start|>assistant↵
learns | <think>
       | 
       | </think>
       | 
       | On 14 January.<|im_end|>
 reads | ↵

warning: Unsloth also learns `<think>\n` at the start of the reply. In chat the model gets it and never writes it.
  Fix: give train_on_responses_only `instruction_part = "<|im_start|>user\n", response_part = "<|im_start|>assistant\n<think>\n"`.
```

`learns` marks what the model is trained to write and `reads` what it sees and does not learn. Each warning names a
place where training is not what the model gets in chat and says what to change. Here the model would
learn to open its thoughts again although the prompt has done that already. The line after `Fix:` holds
the options to paste into your training script. You also see what a template adds on its own, such as a system
message that you never wrote.

`--page learns.html` writes the same as a page with the learned words marked and the others grey. It is
one file without a script, so it opens anywhere and you can send it to a colleague or put it into an
issue.

## Your chat

The file is the one you train on. frugl shows the first chat of a JSONL file:

```
{"messages": [{"role": "system", "content": "You help with invoices."}, {"role": "user", "content": "When is invoice 2041 due?"}, {"role": "assistant", "content": "On 14 January."}]}
```

A list of messages works too, also with `tools`, `tool_calls` and `reasoning_content`. To paste a chat
write `--chat -`.

## One chat, four tools

| `--tool` | Learns from |
|---|---|
| `frugl` | the replies with the token that ends them, as `frugl train` does |
| `trl` | what the template marks with `{% generation %}`, as with `assistant_only_loss=True` |
| `unsloth` | what follows the start of a reply, as `train_on_responses_only` does |
| `mlx-lm` | the last message, as with `--mask-prompt` |

The rules of TRL and Unsloth were compared with the tools themselves. Those of mlx-lm and axolotl come
from reading their code.

## What it finds

| Warning | What happens without the change |
|---|---|
| The tool also learns `<think>` | the model learns to write a tag that the prompt holds already |
| Before the last reply the model reads something else in chat | it answers from a start that it never saw |
| Earlier replies come without `<think>` in training | those replies teach a start that chat never has |
| The template leaves out the reasoning or a message | the model never sees that text |
| Nothing ends the last reply | the model does not learn there to stop |
| Unsloth starts each chat with a token that chat lacks | the first token of an answer is a surprise |
| A reply is empty | axolotl does not learn the token that ends it |

You answer with an option, such as thinking off? Say so and frugl compares with that:

```
frugl check Nanbeige/Nanbeige4.3-3B --chat chats.jsonl --answer-with enable_thinking=false
```

We put 18 unusual chats with tools, empty replies and several replies in a row through 39 models of
December 2026 and compared the learned words with those of Unsloth itself. The
[results](https://github.com/ambujone/frugl/blob/main/bench/chat-check/RESULTS.md) name each model with its date.
All looks right? Then [train it on your chats](fine-tune-on-your-chats.md).
