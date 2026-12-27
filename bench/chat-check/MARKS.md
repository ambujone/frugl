# See what your model will learn: marks

Written on 2026-12-27, before the first chat was rendered.

The claim: paste one chat and see every word your model learns from and
every word it skips. This holds for a frugl program and for any model
folder with a chat template.

## 1. Kill test

Python with transformers and tokenizers, no frugl code.

**Models.** The 20 most downloaded models on Hugging Face that were created
in December 2026, have the tag `conversational`, are open without a login
and have a `tokenizer.json` and a chat template. One model for each
different chat template, by its sha256, so that copies of one model count
once. Medical models and models whose safeguards were taken out are left out
(added before the first chat was rendered). The date of creation stands next to each name.

**Chats.** One chat of an office with a system message, two questions and
two replies, once with plain replies and once with `reasoning_content` in
the replies. A template that refuses the system message gets the chat
without it.

**Training** is what a tool gives its model with its defaults:

- TRL: `apply_chat_template` of the whole chat to tokens, with the mask of
  `assistant_only_loss`.
- Unsloth: `apply_chat_template` to text and the tokenizer over that text,
  with the mask of `train_on_responses_only`.
- frugl: its own tokens and mask, if it knows the template.

**Answering** is `apply_chat_template` to tokens of the messages before the
last reply with `add_generation_prompt=True` and no other option, as a
server does for a request without options. frugl answers with thinking off,
so its training is compared with its own prompt.

**A difference that matters**, looked at only for the last reply:

- a. The prompt is no prefix of the training tokens, so the model reads
  other tokens before its reply than it read in training. A doubled or
  missing first token counts.
- b. The loss counts a token that the prompt already holds.
- c. The loss skips the token that ends the reply.
- d. Text of a message with a `content` or `reasoning_content` is not in
  the training tokens at all, although it is in the last reply.

A different date and white space after the end of the reply do not count.
A model counts if TRL or Unsloth has a, b, c or d with the plain chat. The
chat with reasoning is reported apart and does not count.

**Mark:** at least 3 of 20 models differ. Fewer is STOP for the claim.

## 2. The checker

- **Known faults.** It names the fault of the linked issues that need no
  GPU: TRL 8182, mlx-lm 2118, axolotl 4318 and Unsloth 23522. The author of
  mlx-lm 2062 took the report back: training was right and the prompt was
  made with thinking off. For it the checker has to show that difference
  when it is told the option. Mark: 5 of 5, each with the template that the
  issue names.
- **No false alarm.** On the five most downloaded models of the kill test
  without a difference it prints no warning for the plain chat. If fewer
  than five of the 20 have none, the next models of the list follow.
- **The same tokens.** For all 20 models and both chats its training
  tokens and its prompt are those of transformers. Mark: all.
- **Time.** Under 5 seconds for a chat of 20 messages, the slowest of the
  20 models, from start to the written page. Measured on the CPU of this
  machine, so it is a limit and no speed of frugl.

A missed mark ends the claim. There is no second try with other settings.
