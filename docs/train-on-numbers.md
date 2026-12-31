# Train a model on a CSV table of numbers

<a id="train-on-columns-of-numbers"></a>
**You train a model that guesses a number or a class from a table.** This example guesses the grade
that tasters gave a wine from twelve numbers about it. Run it in the folder that [holds `examples`](install.md#get-the-examples).
On Ubuntu and Debian [prepare `pip`](#your-own-columns) once before:

```
pip install numpy safetensors
python3 examples/wine/wine.py
frugl train examples/wine/wine.frugl --save wine.ck
frugl export examples/wine/wine.frugl --load wine.ck -o wine.safetensors
```

You see the loss on the test wines and get the trained params in `wine.safetensors`.

## Your own columns

A model can train on numbers of any shape. The wine example above reads twelve numbers for each wine.

On Ubuntu and Debian run this once before `pip`. The last line is for each new
terminal:

```
sudo apt install python3-venv
python3 -m venv ~/.frugl-py
. ~/.frugl-py/bin/activate
```

`wine.py` downloads the wines and writes two arrays to a file, `x` and `y`. The
program names them in its `batch` clause:

```frugl
  data      train = columns("train.safetensors"), test = columns("test.safetensors");
  batch     x: f32[B, F], y: f32[B];
  loss      mean((forward(model, batch.x) - batch.y) ** 2);
```

`val` in what `frugl train` prints is the loss on the test wines. `frugl export`
writes the trained params by name for PyTorch or NumPy.

`frugl predict` gives the grade of each wine in a file. The file needs only `x`:

```
frugl predict examples/wine/wine.frugl --load wine.ck examples/wine/test.safetensors -o grades.safetensors
```

In Python `load_file("grades.safetensors")["predicted"]` is then an array with a grade
for each row. [Data in columns](language.md#data-in-columns) says what counts as the
prediction.

Other tasks need other columns and another loss. `B` is the batch, `T` the tokens
of a text, `F` the features, `K` the classes, `W` the steps of the past and `H`
those to guess. `z` is what your model gives for the batch, such as
`forward(model, batch.x)`:

| Task | `batch` | `loss` |
|---|---|---|
| Sort texts into classes | `text: i32[B, T], label: i32[B]` | `mean(cross_entropy(z, batch.label))` |
| Guess a number from a table | `x: f32[B, F], y: f32[B]` | `mean((z - batch.y) ** 2)` |
| Classes with a weight for each row | `x: f32[B, F], label: i32[B], weight: f32[B]` | `sum(cross_entropy(z, batch.label) * batch.weight) / max(sum(batch.weight), 1e-6)` |
| Several labels for each row | `text: i32[B, T], tags: f32[B, K]` | `mean(max(z, 0.0) - z * batch.tags + log(1.0 + exp(-abs(z))))` |
| How alike two texts are | `left: i32[B, T], right: i32[B, T], score: f32[B]` | `mean((z - batch.score) ** 2)` with `z` the product of two unit vectors |
| Find the text that fits a question | `query: i32[B, T], doc: i32[B, T]` | `mean(cross_entropy(q @ d.T * 20.0, arange(B) as i32))` with unit vectors `q` and `d` |
| Reward model | `chosen: i32[B, T], rejected: i32[B, T]` | `mean(log(1.0 + exp(bad - good)))` with a number for each reply |
| Learn from the logits of a larger model | `x: f32[B, F], teacher: f32[B, K]` | `mean(sum(p * (log(p + 1e-9) - log(softmax(z) + 1e-9)), 1))` with `p = softmax(batch.teacher)` |
| Time series | `past: f32[B, W], next: f32[B, H]` | `mean((z - batch.next) ** 2)` |
| Ratings of users for items | `user: i32[B], item: i32[B], rating: f32[B]` | `mean((z - batch.rating) ** 2)` with `z` from two tables, `m.users[user]` and `m.items[item]` |

Texts go in as token ids of one length. Fill short ones up with an id that no
text uses, such as 0, and leave those places out with `where` or a mask column.
[Data in columns](language.md#data-in-columns) has all the rules.

### From a CSV table to a model

Say `customers.csv` has a customer in each row and you want to know who leaves:

```
customer_id,plan,region,months,tickets,monthly_fee,churned
C10000,basic,South,51,2,16.56,yes
C10001,pro,West,9,0,,no
```

A short Python script turns the table into columns of numbers. Later it asks the
trained model about new customers with `frugl predict`. Save it as `churn.py` next to the table:

```python
import csv, subprocess, sys
import numpy as np
from safetensors.numpy import load_file, save_file

NUMBERS = ["months", "tickets", "monthly_fee"]
WORDS = ["plan", "region"]
TEST = 256  # rows kept back for the score

def read(name):
    return list(csv.DictReader(open(name, newline="", encoding="utf-8-sig")))

rows = read("customers.csv")
np.random.RandomState(0).shuffle(rows)
words = [(c, w) for c in WORDS for w in sorted({r[c] for r in rows})]

def table(rows):  # a column for each number and a column of 0 and 1 for each word
    numbers = [[float(r[c] or "nan") for c in NUMBERS] for r in rows]
    return np.c_[numbers, [[r[c] == w for c, w in words] for r in rows]]

x = table(rows)
mean, spread = np.nanmean(x[TEST:], 0), np.nanstd(x[TEST:], 0) + 1e-9

def scale(x):  # an empty cell becomes the mean
    return np.nan_to_num((x - mean) / spread)

def answers(file):  # the class of each row that the trained model finds most likely
    subprocess.run(["frugl", "predict", "churn.frugl", "--load", "churn.safetensors",
                    file, "-o", "answers.safetensors"], check=True)
    return load_file("answers.safetensors")["predicted"].argmax(1)

label = np.array([r["churned"] == "yes" for r in rows]).astype("int32")
if len(sys.argv) == 1:
    save_file({"x": scale(x[TEST:]), "label": label[TEST:].copy()}, "train.safetensors")
    save_file({"x": scale(x[:TEST]), "label": label[:TEST].copy()}, "test.safetensors")
    print(f"const F = {x.shape[1]};")
else:
    right = (answers("test.safetensors") == label[:TEST]).sum()
    print(f"{right} of {TEST} right, the most common answer gets {np.bincount(label[:TEST]).max()}")
    new = read(sys.argv[1])
    save_file({"x": scale(table(new))}, "new.safetensors")
    for r, k in zip(new, answers("new.safetensors")):
        print(r["customer_id"], ["no", "yes"][k])
```

This is the model, `churn.frugl`:

```frugl
const B = 64;   // rows in a batch
const F = 10;   // numbers in a row
const H = 16;
const K = 2;    // classes: no and yes

model MLP {
  param in_w:  f32[H, F] = normal(sqrt(2.0 / F));
  param in_b:  f32[H]    = zeros;
  param out_w: f32[K, H] = zeros;
  param out_b: f32[K]    = zeros;
}

fn forward(m: MLP, x: f32[B, F]) -> f32[B, K] {
  let h = max(linear(x, m.in_w) + m.in_b, 0.0);
  return linear(h, m.out_w) + m.out_b;
}

train churn {
  model     MLP;
  data      train = columns("train.safetensors"), test = columns("test.safetensors");
  batch     x: f32[B, F], label: i32[B];
  loss      mean(cross_entropy(forward(model, batch.x), batch.label));
  optimizer AdamW(lr = 1e-3, wd = 0.1);
  steps     1000;
  eval      every 100 on test batches 4;   // 4 * B = all 256 test rows
}
```

Write the line that `churn.py` prints, such as `const F = 10;`, into the program
and train. `new.csv` has the customers to ask about, with the same names in its
first line. It needs no `churned`. On Ubuntu and Debian [prepare `pip`](#your-own-columns) once:

```
pip install numpy safetensors
python3 churn.py
frugl train churn.frugl --save churn.safetensors
python3 churn.py new.csv
```

For your own table change the names in the script:

- Leave out a column that only names the row, such as `customer_id`, and every
  column that you know only after the answer.
- `K` is the number of classes and a label is a whole number from 0 to `K - 1`.
- To guess a number use `y: f32[B]` and the loss `mean((z - batch.y) ** 2)`. The
  model ends with `out_w: f32[1, H]`, `out_b: f32[1]` and
  `reshape(linear(h, m.out_w) + m.out_b, B)` and `forward` returns `f32[B]`. Scale `y` like `x`. Leave out
  `.argmax(1)` in the script, since `predicted` then has the numbers, and undo the scale on them.
