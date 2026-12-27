# Does the GGUF still have the training: the results

Measured on 2026-12-27 on a CPU with 4 cores, by the [marks](MARKS.md) that were written before. All models are
from December 2026. **0 of 20 public files lost their training in a way that a user would notice, so the claim
stops here.** The check stays as a tool.

## The kill test

20 public adapters of 20 authors, each with the GGUF file of the merged model. The bases have 270M to 3B params.
The files are in Q4_K_M, or else in Q8_0 or f16.

| `D(file)` next to `D(base)` | Files |
|---|---|
| under a tenth | 12 |
| a tenth to a quarter | 4 |
| a quarter to a half | 3 |
| more than a half | 1 |

- The largest `D(file)` is 0.049 nats, half of the 0.1 that a user would notice.
- In the one file above a half the adapter itself changes little, `D(base)` 0.039, and the rounding to 4 bits is
  about as large. The check says `partly lost` for it and `kept` for the other 19.
- Every file has the strength of the whole update, 99% to 100% at the median. The 19 for chats write the
  prompt of the adapter. The other one completes code.
- Two 4-bit files have matrices with 80% to 90% of the strength. The merge was in bf16, which drops the smallest
  changes of the largest weights. The check allows for that since these two files.

## The check

| | Mark | Result |
|---|---|---|
| 1 | 20 of 20 planted faults found, each with its kind | **missed**: 18 of 20 |
| 2 | no alarm in 10 of 10 right exports | **missed**: no alarm in 10, but `D` says that 7 were right exports and 2 were not. One was not measured |
| 3 | memory under the larger model file plus 1 GB | 92 MB at most, with model files of 1.5 to 3.4 GB |
| 4 | no other program | none |

By kind: scale 3 of 4, missing module 4 of 4, tie of the output layer 4 of 4, chat template 3 of 4, quantized too
far 4 of 4.

- The missed scale: the check gave an error, but named each module with 34% to 44% of its strength and not the
  scale. The update is so small that the merge in bf16 took a part of it too.
- The missed template: the file had one that frugl does not run, and the check gave only a note.
- The two files that were no right exports are in 4 bits and had 1.5 and 0.53 times `D(base)`. The check said
  `kept`, which is wrong for both.

After the marks the check learned to name the scale in the first case, to call templates that share no token a
fault, and to add a note if the rounding is at least 0.7 times what the adapter learned. Both missed plants are
found now. A review then found a false alarm for a tied output layer that the adapter saved together with the
embedding, and a wrong order of rows that was not seen. Both are fixed. That does not change the result above.
