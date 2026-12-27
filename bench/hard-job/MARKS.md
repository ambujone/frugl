# Marks for a hard job that Qwen4-35B-A3B learns

Written on 2026-12-27 before the first count. They do not move after a result.

The sentence to prove: a 35B AI learned a hard office or code job on a graphics
card that is too small for it, N of 100 right and 0 before.

## Which job

At least five jobs are compared on paper and at least three are counted. A job
passes if all of these hold:

| | Mark |
|---|---|
| License of the data | free, with a text that says so |
| Rows to learn from | at least 5,000 |
| Sealed test rows | at least 300, no copy of one in the rows to learn from |
| Best simple method | under 15% right |
| Small untrained model, created in December 2026 | under 15% right |
| Published gain of training over the same or a larger untrained model | at least 25 points |
| Rows under 1,024 tokens of Qwen4, prompt and answer | at least 95% |

How it is counted:

- An answer is right if a program says so: the same result, passed tests or the
  same record. A part that is right does not count.
- A copy is a row with the same question after the case of letters, the marks
  and the spaces are taken out, or one that shares 80% of its different words.
  Copies leave the rows to learn from. The test rows stay as they are drawn.
- The simple methods read all rows to learn from: the most frequent answer, the
  answer of the nearest question by TF-IDF of words and of letters, the same
  with the names and numbers of the new question put into it and rules for the
  job. The best one counts, on at least 300 rows.
- The small model gets the task in words with 4 finished examples, no thinking
  and temperature 0, on at least 100 rows. Its answer may differ in spaces and
  in a code fence around it.
- The rows are drawn with seed 0. The sealed rows are drawn once and no choice
  of a rule or a prompt reads them. Choices use other rows.

If no job passes, the answer is STOP with the table.
