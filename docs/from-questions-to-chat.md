# From a file of questions to a chat with your own AI

You write questions and answers in a text file. A minute later a tiny AI on
your computer answers them. It starts from nothing and needs no download. Your
file stays on your computer.

**1. Get the example.** You need [frugl](install.md), a [C
compiler](install.md#train-faster-with-a-c-compiler) and the [folder
`examples`](install.md#get-the-examples). Copy one example out of it:

```
cp -R examples/questions my-questions
cd my-questions
```

**2. Look at the questions.** `questions.txt` has 184 lines with ` > ` between
a question and its answer:

```
opposite of slow? > fast
7 plus 8? > 15
what is the capital of japan? > tokyo
```

**3. Train your AI.** The loss says how wrong its answers still are. Near 0 it
knows your file.

```
frugl train questions.frugl --save my.ck

step  loss
   1  4.1589
 250  0.9732
...
5000  0.0000
```

**4. Talk to it:**

```
frugl chat questions.frugl --load my.ck

> Capital of Peru?
lima

> who are you?
note: this AI never saw the word "who" or "are" or "you", so its answer is a guess
o
```

**5. Teach it your own answers.** Write your lines in `questions.txt` and run
the same two commands again. If a line does not fit, frugl gives you its number
and says what to change. If the loss does not get near 0, make `STEPS` at the
top of `questions.frugl` larger.

**Start from any text.** `frugl new book.txt --job tiny -o book` prints the commands to train a tiny
model on your book and let it write.

## What to expect

- It knows what you taught it and no more. It learned `5 plus 3?` and answers
  `8`. Ask `what is 5 plus 3?` or forget the `?` and you may get nonsense. So
  write each question in all the ways that you want to ask it.
- It answers each message on its own and does not remember the one before.
- Training on these 184 lines takes less than a minute on an M4 MacBook Air.
