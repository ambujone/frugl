# LLM server settings, JSON schema rules and memory

<a id="the-server-in-detail"></a>
**The second question about a prompt of 7,359 tokens starts after 0.12 s in place of 2.85 s.** That was Qwen3.5-0.8B on a
Tesla T4 and `frugl serve` does it by itself. You need nothing here to use it. Look here for how it counts memory, which
settings a request can have and what a schema may hold. To start go to [Serve a model to your apps](serve.md).
This server prints its memory plan before the weights load:

```
frugl serve HuggingFaceTB/SmolLM2-135M-Instruct
```

## How the memory is counted

The server prints a plan before the weights load. The number before `in all` is the whole process on the CPU: weights, KV
cache, working memory, kept conversations and the server with its tokenizer, connections and requests. SLM4ALL-v1, created
on 10 December 2026, takes 1.70 GiB in all with `--memory 2GB`. Requests that come when all of that is taken wait their turn.

| | The limit without `--memory` |
|---|---|
| the processor | 3/4 of the computer's memory, or of what a container on Linux may use |
| `--backend metal` | the same and at most the largest buffer that the GPU takes |
| `--backend cuda` | what the GPU has free less a tenth of it or 2 GiB, whichever is less |

With `--backend cuda` `--memory` is what the model takes on the GPU. The KV cache is in f16 there, which takes half the
memory of f32. On the CPU it is in f32.

**The context.** A model given by its id or folder gets as many tokens as fit, up to what the model takes and at most 8192.
It is 1024 if `config.json` does not say how many tokens the model takes, or with `--memory none`.

**Pictures.** With `--image-tokens` the plan also counts what reading a picture takes. The context is picked so that all of
it fits. `--budget` limits the model alone and the whole process takes more, with or without pictures. With Qwen3.5-0.8B on
Linux it peaked at 2.23 GiB for a plan of 2.13 GiB, and at 1.76 GiB for a plan of 1.68 GiB with pictures off. So set
`--budget` a little lower if the limit is a hard one.

**A model larger than your card.** A mixture of experts can be larger than an NVIDIA GPU. With `--backend cuda` its experts
then wait in the computer's memory. The GPU holds as many of them as fit in the limit. Qwen4-35B-A3B, created on 3 December
2026, plans 13.00 GiB on the GPU [that way](run-qwen.md#qwen4-35b-a3b), also with your LoRA.

## Why the second start is faster

`frugl serve` keeps the weights as it rounded them and the next starts read those in place of the original files. For Qwen4-35B-A3B-FP8, created on 3
December 2026, in q4 that is 20 GB in place of 38 GB. frugl does this by itself for weights from 4 GiB on. Rounding has to
make them at least a third smaller and the disk needs room for them twice. It says where the file is.

It keeps the two models used last in `~/.cache/frugl` and notices when a model changes. To see what they take or to free the
disk:

```sh
ls -lh ~/.cache/frugl/weights-*
rm ~/.cache/frugl/weights-*
```

## What a request can set

`POST /v1/chat/completions` reads these:

| Member | What it does | For all requests |
|---|---|---|
| `messages`, `max_tokens`, `stop`, `seed` | as in OpenAI's API | |
| `stream`, `stream_options.include_usage` | as in OpenAI's API | |
| `temperature` | as in OpenAI's API | `--temperature` |
| `top_p` | as in OpenAI's API | `--top-p` |
| `top_k`, `min_p` | OpenAI's API does not have them | `--top-k`, `--min-p` |
| `logprobs`, `top_logprobs` | [the probability of each token](#the-probability-of-each-token) | |
| `response_format` | [JSON of your schema](serve.md#get-json-of-your-schema) | |
| `tools`, `tool_choice`, `parallel_tool_calls` | [your functions](serve.md#let-the-model-call-your-functions) | |

The options of `frugl serve` hold for requests that give none. Qwen3 recommends temperature 0.7, top-p 0.8 and top-k 20.

- **Ignored.** `model`, `user`, `reasoning_effort` and other members that frugl does not use. The server prints the name of
  any other member that it does not read, once.
- **Refused.** A `frequency_penalty`, `presence_penalty`, `repetition_penalty` or `logit_bias` that would change the reply
  gets a 400 error that says what to send. So do audio and `web_search_options`.
- **Thinking.** Replies are written with thinking off.
- **Roles.** A message with the role `developer` is read as one with the role `system`.
- **`/v1/models`** answers at once, also while the model writes replies.

<a id="which-schema-rules-work"></a>
## Which JSON schema rules work

`frugl serve` keeps a reply to these rules of a JSON schema:

| Type | Rules |
|---|---|
| `object` | `properties` and `required` |
| `array` | `items`, `minItems`, `maxItems` |
| `string` | a `pattern` or a `minLength` and a `maxLength` |
| `number`, `integer` | `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum` |
| `boolean`, `null` | |
| any | `enum`, `const`, `anyOf` and `$ref` to its `$defs` |

Nest them as you like, as zod and Pydantic write them. Members come in the order of the schema. Lengths, numbers of items and
the counts in a `pattern` go up to 4096. A request with another rule, such as `format`, gets a 400 error that names it.

**A `pattern`** can have ASCII characters, `.`, sets such as `[a-z]`, `\d`, `\w`, `\s`, groups, `|`, the repeats `*`, `+`,
`?` and `{2,5}`, a `^` at its start and a `$` at its end. To limit the length too, write it in the `pattern`, as in
`^[a-z]{1,9}$`.

## Tool calls

- **The arguments** match the `parameters` of the tool in the same way as a `response_format`, also `minLength`,
  `maxLength`, `pattern`, `minItems` and `maxItems`.
- **A rule outside the list above.** A tool may have one and its calls keep to the rest of its `parameters`. Set `"strict":
  true` in the tool to get an error that names such a rule.
- **Text before the calls** comes as `content`, which is null when the model wrote nothing. Text after a call is left out,
  because the model wrote it before it saw what the tool returned.
- **A stream** sends the calls in one chunk once the reply ends.
- **No room.** A call that the reply has no room to finish is left out, so your app never runs half a call. The calls before
  it come as usual. If it was the only call and `max_tokens` ended it, `finish_reason` is `"length"`. If the context is full,
  the client gets an error with the code `context_length_exceeded` and can make the conversation shorter.
- **`"none"`** leaves the tools out of the prompt.

<a id="the-probability-of-each-token"></a>
## Get the logprobs of each token

`"logprobs": true` adds the log probability of each token of the content to a reply, in the shape of OpenAI's API, also in a
stream. `top_logprobs`, from 0 to 20, also lists the most likely tokens at each position. It needs `logprobs`. Start a server
and ask:

```
frugl serve HuggingFaceTB/SmolLM2-135M-Instruct
```

```
curl http://127.0.0.1:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Is the sky blue? Answer yes or no."}], "temperature": 0, "logprobs": true, "top_logprobs": 2}'
```

The values are the natural log of the model's own probabilities: the softmax of its logits before `temperature`, `top_k`,
`top_p` and `min_p`. They do not change with those settings and vLLM gives the same by default.

A character such as an emoji can take several tokens. `token` then shows its parts as U+FFFD and their `bytes` join to the
character. In a stream a chunk has the tokens whose text starts in it. Tokens of tool calls and of a `stop` string are not
content and are left out. So is the token that ends the reply.

## Who can ask your model

The server listens on 127.0.0.1, your own computer.

- **Web pages** get a 403 error, so a site that you visit cannot question your model.
- **Another `Host`** gets one too. The header has to name `127.0.0.1`, `localhost`, `[::1]` or `host.docker.internal`, the
  name that Docker Desktop gives your computer in a container.
- **From another computer** forward the port, as in `ssh -L 9000:127.0.0.1:8080 MACHINE`.
- **A proxy** in front of `frugl serve` must send `Host: 127.0.0.1`.

**Text from a stranger** cannot end its message and start a system message. The name of a special token in a system message, a
user message, the result of a tool or a tool's description is read as text: `<|im_end|>` becomes `< |im_end|>`. `frugl chat`
and the files of chats and prompts to train on do the same. A reply in such a file may hold special tokens. A stranger's text
can still ask the model to do something else in plain words and a model may follow that.

## How rows share the model

All rows share the weights and each has a KV cache of its own. As many run as fit in the memory limit.

- **Joining.** A request that comes while others run joins them between two of their tokens and leaves as soon as its reply
  ends. On the CPU it also joins a request that runs alone. The other replies wait while the model reads a new prompt and go
  on before it reads the next one.
- **Alone.** A request that comes when no other runs has the whole model for itself, as with `--rows 1`.
- **The same reply.** With `--portable-gemm` and a `seed` each reply has the same tokens as when its request is the only one.
- **More than 8 rows.** An NVIDIA GPU then computes the replies in 16 bits, which is faster and can change a word here and
  there.

## Why the next question starts faster

An agent sends the whole conversation with every request. A request that goes on starts with the same tokens as the one
before. frugl keeps the conversation of the last request in the KV cache and reads only the tokens after those.
`usage.prompt_tokens_details.cached_tokens` says how many it kept. The server prints a line for each request with these counts
and times.

On a fanless M4 MacBook Air with SmolLM2-135M on Metal the second turn of a conversation had 465 tokens with 448 in the
cache. It gave its first token after 68 ms. The same prompt sent fresh took 137 ms.

**Rows.** With `--rows` each row keeps its last conversation. A request that joins others takes the free row whose
conversation starts most like its own.

**Several agents that take turns.** On the CPU frugl copies the KV cache of the conversation that a request pushes out. It
puts the copy back when that conversation goes on. Each agent then reads only its new tokens and its cache holds the bytes
that it held at its last turn. The plan holds memory for four full conversations, or for as much of them as the limit leaves.
Many more fit when they are short. The copies used longest ago go first.

A request belongs to another conversation when its messages differ from those of the last request and at least 64 tokens of
the cache go. This works for conversations of text, also with models that keep a running state, such as Qwen 3.5, Dory 2.0,
Nemotron 3 and LFM3. With `--rows N` each row keeps its last conversation in place of these copies.

**A sliding window.** A layer with one keeps only its last keys and values. Without `--rows` a request may change such a chat
far before its end. frugl then reads it from the start once and saves the state at the change. The next requests that share
that start read only what follows it.

**The same instructions and a new question each time.** A Qwen 3.5, Qwen 4, Dory 2.0 or Nemotron 3 model keeps a running
state that cannot go back to an earlier token. So frugl saves a copy of the state where a prompt leaves the one before it, if
they share a long start. The first two requests are read whole and the ones after them only from where the questions start.
frugl also saves the state at the end of each prompt. A prompt that you send again or that goes on after the reply is then
read only from there.

With Qwen3.5-0.8B on a Tesla T4 the first token after a prompt of 7,359 tokens took 0.12 s that way against 2.85 s for the
whole prompt. The second request, which makes the copy, took 3% longer than without it, and 24% longer with a prompt of 940
tokens.

## How a long prompt is read

`frugl serve` reads a prompt in chunks of 256 tokens, or fewer if the context is shorter. A long new part, such as a pasted file, is read
in these chunks too, which is faster than reading it a token at a time. Two cases get larger chunks, up to 2048 tokens, if
enough memory is left:

- a context of 32768 or more
- any context of a model whose experts wait in the computer's memory, since each chunk copies and unpacks an expert only once

**The first long prompt.** Qwen4 looks up each token in an n-gram table of 20 GB in its files. On Linux and
with [the newest code](install.md#the-newest-code) a long prompt asks the disk for all its rows at once, and they come while the model
computes.

**On an NVIDIA card** one kernel per layer reads the attention of the prompt on the tensor cores and keeps the scores in the
GPU's registers. It needs 272 MiB beside the weights and the cache in place of 551 MiB. It rounds the queries and the output
of the softmax to f16. With a Qwen3 0.6B model in q4 on a Tesla T4 the answer starts like this:

| The text | Now | Up to frugl 0.5.14 |
|---|---|---|
| 4,000 tokens | 0.76 s | 1.88 s |
| 16,000 tokens | 5.5 s | 24.7 s |
