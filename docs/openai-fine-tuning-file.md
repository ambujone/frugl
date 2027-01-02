# Use your OpenAI fine-tuning file to train a model that you own

**The JSONL file that you made for OpenAI also trains a small model of your own.** OpenAI ended self-serve
fine-tuning on 15 December 2026 and frugl is an alternative: the model runs on your computer and your app calls it as
it calls OpenAI. [Install frugl](install.md#install), which is free and open source. Then run:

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
[Serve a model](serve.md) shows it with the OpenAI SDK.

The fine-tuned GPT-4o and GPT-4.1 text models of OpenAI stop in its standard API on 14 January 2027 at the latest
([OpenAI's list](https://developers.openai.com/api/docs/deprecations.md)).

## Score it before you switch

`frugl new` keeps rows back that the model never
learns and `frugl score` counts its right answers on them.
[Did it learn?](did-it-learn.md#did-it-learn) explains the count.

<a id="what-works"></a>
## Which parts of the OpenAI format work

frugl learns from conversations with the roles `system`, `user` and `assistant` whose
`content` is a text. A reply with `"weight": 0` is only context: the model reads it
but does not learn it and it is never scored. A reply with `"weight": 1` or no
weight is learned. `parallel_tool_calls` changes nothing.

## What to change in your file

If frugl cannot use a line the error names the line and the field. Add `--skip-bad` to
leave those lines out.

| In your file | What to do |
|---|---|
| `name` in a message | remove it |
| the role `developer` | write `system` |
| `content` as a list of text parts | write the text as one string |
| images | [train on them](teach-your-data.md#train-on-your-scanned-pages) with a Qwen 3.5 model |
| `tools`, `tool_calls` or the role `tool` | add `--model Qwen/Qwen3-0.6B` to learn [the calls](fine-tune-on-your-chats.md#chats-with-tools). `frugl score my-tool-ai` counts a call as right when it has the same tool and the same arguments. This needs [the newest code](install.md#the-newest-code) |
| `preferred_output` (a preference file) | run the `jq` command in the error, which keeps the preferred replies, or [train on the pairs with DPO](preferences.md#training-on-preferences-dpo) |

If an OpenAI model wrote replies in your file check
[OpenAI's terms](https://openai.com/policies/) first. They say what you may use its
output for.
