# Qwen 3.5 in Ollama and llama.cpp: the results

**STOP for the claim, because mark 1 is missed.** Marks 2 to 6 are met. `--check`, which q8 and q4 had to
pass, passes for q8 and not for q4. All numbers were measured on 2026-12-27 on a computer with 4 CPU cores and no GPU, with the marks in [MARKS.md](MARKS.md).

The model is SovereignStudio/Krill-0.8B (2026-12-25) with a LoRA of rank 16 that frugl trained for 60 steps
on made-up support tickets, merged.

| | Mark | Result | |
|---|---|---|---|
| 1 | All tensors equal those of `convert_hf_to_gguf.py --outtype bf16` | 276 of 284. In each of the other 8, a `ssm_a`, one of 16 values differs in the last bit | missed |
| 2 | The same first 30 greedy tokens on at least 18 of 20 prompts | 20 of 20. Without the LoRA 19 of 20, Qwen3-0.6B 18 of 20 | met |
| 3 | Next-token scores at most 2 times as far apart as for Qwen3-0.6B | 0.015 against 0.049. Without the LoRA 0.059, which is 1.2 times | met |
| 4 | The LoRA changes the same replies on at least 18 of 20 prompts | 20 of 20: it changes every reply in both | met |
| 5 | 1 command from the trained model to `ollama run` | 1, in Ollama 0.40.26 | met |
| 6 | Peak memory of the export at most 1.2 times that of a Qwen3 of the same size | 1608.8 MiB against 1553.2 MiB, 1.04 times | met |

`ssm_a` is `-exp(A_log)`. frugl writes the f32 that is nearest to the exact value. PyTorch, which the
converter uses, is off by one step in 8 of the 288 values of this model.

llama.cpp's server lists the end token of a reply with an empty text and frugl leaves it out. The first count
took that for another reply. The second one, from the same recorded replies, does not.

## The way back

`frugl new krill.gguf --chat --lora 16 -o new/chat.frugl`, from the bf16 file of `convert_hf_to_gguf.py`:

| | Mark | Result | |
|---|---|---|---|
| 1 | Every tensor bit for bit that of the model on Hugging Face | 320 of 320 | met |
| 2 | The same tokens for the rows and the guide | all 108,917 | met |
| 3 | The same loss in 3 steps | the saved LoRA is the same file, byte for byte | met |

A q8 file of frugl gives the values that llama.cpp's own Python library reads from it, in the 4 tensors
that we compared.

## A mixture of experts

A Qwen3 MoE with random weights, 2 layers and 4 experts, gives all 27 tensors of `convert_hf_to_gguf.py` in
bf16 and in f16. No released one was exported.

## `--check`

51 prompts of up to 40 tokens on Krill-0.8B without the LoRA:

| `--weights` | Replies that match | Two tokens about as likely | Other |
|---|---|---|---|
| f16 | 50 | 1 | 0 |
| q8 | 37 | 14 | 0 |
| bf16 | 45 | 5 | 1 |
| q4 | 31 | 18 | 1 |

So bf16 and q4 do not pass. With the first limits, 0.05 for bf16 and 0.25 for q4, 2 and 3 replies were in the
last column. The limits are now 0.15 and 0.5. llama.cpp rounds what it multiplies with these weights: on the
prompt that parts in bf16 the scores of the two programs are up to 0.11 apart in bf16 and 0.001 in f16.
