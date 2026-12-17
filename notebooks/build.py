"""Writes the notebooks in this folder. Run with: python3 build.py

Edit this file and not the .ipynb files. The notebooks take the scripts of
each job from examples/ at the commit in EXAMPLES, so a later change there
cannot break them.
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
EXAMPLES = "16faa49d4ed934c804654dc352c6619b032de970"

SETUP = '''
#@title Run this cell. There is nothing to change in it.
import csv, json, os, random, shutil, subprocess, sys, time, urllib.request

START = time.time()
FRUGL = "frugl-v0.5.7-x86_64-unknown-linux-gnu"
WORK = "/content/frugl"


def sh(command):
    """Runs a shell command, shows its output and stops the notebook if it fails."""
    p = subprocess.Popen(["bash", "-eo", "pipefail", "-c", command], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"this command failed: {command}")


if not shutil.which("nvidia-smi"):
    raise RuntimeError("This machine has no GPU. Open Runtime > Change runtime type, pick T4 GPU and click Runtime > Run all again.")
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)
os.environ["PATH"] = f"{WORK}/{FRUGL}:/usr/local/cuda/bin:" + os.environ["PATH"]
sh(f"""
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
ldconfig -p | grep libopenblas > /dev/null || (apt-get -qq update && apt-get -qq install -y libopenblas-dev) > /dev/null 2>&1
curl -fsSLO --retry 5 https://github.com/ambujone/frugl/releases/download/v0.5.7/{FRUGL}.tar.gz
curl -fsSLO --retry 5 https://github.com/ambujone/frugl/releases/download/v0.5.7/SHA256SUMS
sha256sum -c --ignore-missing --quiet SHA256SUMS
tar -xzf {FRUGL}.tar.gz
curl -fsSL --retry 5 https://github.com/ambujone/frugl/archive/@EXAMPLES@.tar.gz | tar -xz --strip-components 1 --wildcards '*/examples/*'
frugl --version
""")
sys.path.insert(0, f"{WORK}/examples/jobs")
from run import PORT, serve

os.chdir(f"{WORK}/examples/@FOLDER@")
running = None


def stop():
    """Stops the model so that the GPU is free again."""
    global running
    if running:
        running.__exit__(None, None, None)
        running = None


def start(model):
    """Runs the model in the background until stop()."""
    global running
    stop()
    model = serve(model, 4096, "serve.log")
    model.__enter__()
    running = model


def ask(messages):
    """The reply of the running model."""
    body = {"messages": messages, "temperature": 0, "max_tokens": 200}
    request = urllib.request.Request(f"http://127.0.0.1:{PORT}/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as reply:
        return json.load(reply)["choices"][0]["message"]["content"]
'''

MODEL = '''
QWEN = "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/c1899de289a04d12100db370d81485cdf75e47ca"
sh(f"""
curl -fsSL --retry 5 --create-dirs -o "base/#1" "{QWEN}/{{config.json,generation_config.json,model.safetensors,tokenizer.json,tokenizer_config.json}}"
ls -lh base/model.safetensors
""")
'''

TEACH = '''
def teach(folder, steps):
    """Trains a fresh copy of the model on train.jsonl of the folder and writes it to tuned/."""
    stop()
    shutil.copy(f"{folder}/train.jsonl", "base/train.jsonl")
    shutil.copy(f"{folder}/val.jsonl", "base/val.jsonl")
    sh(f"""
frugl new base/config.json --lora 16 --chat --batch @BATCH@ --context @CONTEXT@ -o base/new.frugl > new.log
sed -e 's/lr = 1e-3/lr = 2e-4/' -e 's/every 50 on val batches 10/every 200 on val batches 20/' base/new.frugl > base/job.frugl
frugl train base/job.frugl --backend cuda @BUDGET@--tokenizer base/tokenizer.json --steps {steps} --seed 0 --save job.ck
mkdir -p tuned
frugl export base/job.frugl --load job.ck --merge-lora -o tuned/model.safetensors > export.log
rm job.ck
""")


teach("data", STEPS)
'''

OWN = '''
MY_FILE = ""  # the line to change, for example "/content/my-chats.csv"
MY_STEPS = 200


def own(path):
    """Keeps some rows of the file for the test, trains on the rest and shows test answers."""
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or not {"question", "answer"} <= set(rows[0]):
        raise ValueError("The first line of the file must be: question,answer")
    rows = [r for r in rows if r["question"] and r["answer"]]
    if len(rows) < 20:
        raise ValueError(f"The file has {len(rows)} full rows. Use at least 20.")
    random.Random(0).shuffle(rows)
    kept = min(40, len(rows) // 5)
    os.makedirs("own", exist_ok=True)
    for name, part in (("val", rows[:kept]), ("train", rows[kept:])):
        with open(f"own/{name}.jsonl", "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps({"messages": [{"role": "user", "content": r["question"]},
                                                 {"role": "assistant", "content": r["answer"]}]}) + "\\n")
    print(f"{len(rows) - kept} rows to learn from and {kept} kept for the test")
    teach("own", MY_STEPS)
    start("tuned")
    for r in rows[:min(5, kept)]:
        print(f"\\nQUESTION:    {r['question']}\\nYOUR ANSWER: {r['answer']}\\nMODEL:       {ask([{'role': 'user', 'content': r['question']}])}")


if MY_FILE:
    own(MY_FILE)
else:
    print("No file yet. The text above shows how to make one.")
'''

OWN_TEXT = """
## 7. Use your own data

1. Make a spreadsheet with two columns named `question` and `answer`. Save it as a `.csv` file. The file then looks like this:

```
question,answer
How do I reset my password?,"Open Settings, then Account, and choose Reset password."
Do you ship to Canada?,Yes. It takes 5 to 8 days.
```

2. Click the folder icon on the left and drop the file there. It goes to a Google server. Leave private data out.
3. Put its path in `MY_FILE` below.
4. Run only this cell with its play button.

It needs at least 20 rows and more are better. In our support test 250 examples already helped a lot: 282 of 400 right after 1,500 steps against 42 before. It keeps up to 40 rows out of the training and shows 5 of them with your answer and the model's answer.
This takes about 10 minutes. Check the answers: in our test with 60 pirate chats it learned the style and still got simple facts wrong.
A row with more than about @WORDS@ words is cut. With more than @ROWS@ rows raise `MY_STEPS`. Each step reads @BATCH@ rows and 200 steps read @READ@.
"""

KEEP_TEXT = """
## 8. Keep the model

Colab deletes everything when the session ends. This cell packs your last model into one file of 2.3 GB.
Click the folder icon on the left, open `frugl` and download `my-model.tar`.
"""

KEEP = '''
sh(f"tar -cf {WORK}/my-model.tar tuned && ls -lh {WORK}/my-model.tar")
'''

KEEP_USE = """
On a Mac with Apple silicon or on Linux [install frugl](https://github.com/ambujone/frugl#try-it-in-5-minutes) and chat with it:

```
tar -xf my-model.tar
frugl chat tuned
```

## Next

- [frugl on GitHub](https://github.com/ambujone/frugl). A star helps other people find it.
- [More notebooks](https://github.com/ambujone/frugl/tree/main/notebooks)
- [Show what you built](https://github.com/ambujone/frugl/issues/new?template=show_what_you_built.yml)
"""


def fill(text, values):
    for name, value in {"EXAMPLES": EXAMPLES, **values}.items():
        text = text.replace(f"@{name}@", str(value))
    return text


def md(text, **values):
    return {"cell_type": "markdown", "metadata": {}, "source": fill(text, values).strip("\n").splitlines(True)}


def code(text, hidden=False, **values):
    text = fill(text, values)
    return {"cell_type": "code", "metadata": {"cellView": "form"} if hidden else {}, "execution_count": None,
            "outputs": [], "source": text.strip("\n").splitlines(True)}


def write(name, cells):
    for i, cell in enumerate(cells):
        cell["id"] = f"{name}-{i}"
    book = {"cells": cells, "metadata": {
        "accelerator": "GPU", "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"}, "language_info": {"name": "python"}},
        "nbformat": 4, "nbformat_minor": 5}
    with open(os.path.join(HERE, f"{name}.ipynb"), "w", encoding="utf-8") as f:
        json.dump(book, f, indent=1, ensure_ascii=False)
        f.write("\n")


def own_limits(batch, context):
    """What section 7 says about the size of the rows. An English word is about 1.4 tokens."""
    return {"BATCH": batch, "READ": f"{200 * batch:,}", "ROWS": f"{100 * batch:,}", "WORDS": round(context / 1.4 / 50) * 50}


def support():
    write("support", [
        md("""
# Teach a small AI the rules of a support desk

The model learns to read a support chat and write the next step for the agent, such as `Verify Identity: Jane Doe, AB12CD34EF`.

**To start:** click **Runtime > Run all** and keep this tab open. You need a Google account and nothing else. If Colab says that there is no GPU, open **Runtime > Change runtime type** and pick **T4 GPU**.

It trains Qwen3-0.6B on a free GPU with [frugl](https://github.com/ambujone/frugl), a small programming language and compiler for AI models.
In our own run on free Colab it took 24 minutes. The model got every detail right in 42 of 400 test chats before training and in 274 after.

The shop is made up. The chats are from [ABCD](https://github.com/asappresearch/abcd), a public dataset by ASAPP Research under the MIT licence.
"""),
        md("## 1. Get frugl"),
        code(SETUP, hidden=True, FOLDER="support"),
        md("""
## 2. Get the chats and the model

There are 6,000 chats to learn from. Another 400 are only for the test and the model never trains on them.
"""),
        code('sh("python3 prepare.py")'),
        code(MODEL),
        md("""
## 3. Ask it before training

The model gets the 400 test chats. For each one it writes the next step. This takes a few minutes.
"""),
        code('''
start("base")
sh(f"python3 ask.py before --port {PORT}")
stop()
'''),
        md("Here is one of the 400. Change the number to see another one."),
        code('''
CHAT = 3  # 1 to 400

with open("data/test.jsonl") as f:
    test = [json.loads(line) for line in f]


def show(number):
    """Prints a test chat, the right step and what the model wrote."""
    chat = test[number - 1]
    for m in chat["messages"][1:]:
        print(m["content"] if m["role"] == "user" else f"   [step taken: {m['content']}]")
    print(f"\\nRIGHT:  {chat['right']}")
    with open("replies.json") as f:
        for when, replies in json.load(f).items():
            print(f"{when.upper() + ':':7} {replies[number - 1]}")


show(CHAT)
'''),
        md("""
## 4. Train it

This is the long part. It takes about 17 minutes. `val` is the error on 80 chats that it does not train on. Lower is better.
"""),
        code('STEPS = 400  # each step reads 4 chats\n' + TEACH, BATCH=4, CONTEXT=512, BUDGET=""),
        md("""
## 5. Ask it again

First the same chat as before:
"""),
        code('''
start("tuned")
sh(f"python3 ask.py after --port {PORT}")
show(CHAT)
'''),
        md("""
Then the score on all 400. `right step` means that it picked the right step. `whole line` means that every detail is right too.
The counting rule uses no AI. It always picks the step that most often comes next.
"""),
        code('''
sh("python3 score.py")
print(f"\\nThis notebook has run for {(time.time() - START) / 60:.0f} minutes.")
'''),
        md("""
It still gets some chats wrong and it can make up a number. A person should check each step.

## 6. Talk to it

Change the chat and run this cell as often as you like.
"""),
        code('''
chat = """Customer: Hi, the jacket I bought arrived with a stain.
Agent: I am sorry to hear that. Can I have your full name?
Customer: Jane Doe"""

print(ask([test[0]["messages"][0], {"role": "user", "content": chat}]))
'''),
        md(OWN_TEXT, **own_limits(4, 512)),
        code(OWN),
        md(KEEP_TEXT),
        code(KEEP),
        md(KEEP_USE),
    ])


START_TEXT = """
**To start:** click **Runtime > Run all** and keep this tab open. You need a Google account and nothing else. If Colab says that there is no GPU, open **Runtime > Change runtime type** and pick **T4 GPU**.

It trains Qwen3-0.6B on a free GPU with [frugl](https://github.com/ambujone/frugl), a small programming language and compiler for AI models.
"""

PIP = '''
sh(f"{sys.executable} -m pip install -q duckdb==1.4.2")
'''

BEFORE = '''
import run

sys.path.insert(0, os.getcwd())
from check import right

with open("data/test.jsonl", encoding="utf-8") as f:
    test = [json.loads(line) for line in f]
with open("data/prompts.json", encoding="utf-8") as f:
    prompts = json.load(f)
replies = {}


def ask_all(when, style):
    """Asks the running model every test question and keeps the replies."""
    replies[when] = run.ask(test, prompts, style, @ANSWER@)
    with open("replies.json", "w", encoding="utf-8") as f:
        json.dump(replies, f, indent=1, ensure_ascii=False)


start("base")
ask_all("before", "instructions")
stop()
'''

SHOW = '''
CASE = @CASE@  # 1 to @TESTS@


def show(number):
    """Prints a test question, the right answer and what the model wrote."""
    case = test[number - 1]
    print(f"{case['input']}\\n\\nRIGHT:\\n{case['right']}")
    for when, texts in replies.items():
        print(f"\\n{when.upper()} ({'right' if right(texts[number - 1], case) else 'wrong'}):\\n{texts[number - 1]}")


show(CASE)
'''

AFTER = '''
start("tuned")
ask_all("after", "taught")
show(CASE)
'''

SCORE = '''
for when, texts in replies.items():
    good = sum(right(text, case) for text, case in zip(texts, test))
    print(f"{when:6} {good} of {len(test)} right ({good / len(test):.1%})")
print(f"\\nThis notebook has run for {(time.time() - START) / 60:.0f} minutes.")
'''

TALK = '''
question = """@QUESTION@"""

print(ask([{"role": "system", "content": prompts["taught_system"]}, {"role": "user", "content": question}]))
'''


def job(name, title, learns, data, noun, counts, right, limits, talk, question, steps, minutes, result, case=1):
    """A notebook for a job of examples/jobs. Its settings are the ones in jobs.json but with fewer steps."""
    with open(os.path.join(HERE, "..", "examples", "jobs", "jobs.json")) as f:
        set_ = json.load(f)[name]
    batch, context = set_["batch"], set_["context"]
    train, tests = counts
    write(name, [
        md(f"# {title}\n\n{learns}\n{START_TEXT}{result}\n\n{data}"),
        md("## 1. Get frugl"),
        code(SETUP, hidden=True, FOLDER=f"jobs/{name}"),
        md(f"""
## 2. Get the {noun} and the model

There are {train:,} {noun} with answers to learn from. Another {tests} are only for the test and the model never trains on them.
"""),
        code(PIP * (name == "receipt") + 'sh(f"{sys.executable} prepare.py")'),
        code(MODEL),
        md(f"""
## 3. Ask it before training

The model gets the {tests} test {noun} and a prompt that explains the task in words. This takes a few minutes.
"""),
        code(BEFORE, ANSWER=set_["answer_tokens"]),
        md(f"Here is one of the {tests}. Change the number to see another one."),
        code(SHOW, CASE=case, TESTS=tests),
        md(f"""
## 4. Train it

This is the long part. It takes about {minutes} minutes. `val` is the error on a few {noun} that it does not train on. Lower is better.
"""),
        code(f"STEPS = {steps}  # each step reads {batch} {noun}\n" + TEACH, BATCH=batch, CONTEXT=context, BUDGET="--budget 13GiB "),
        md("""
## 5. Ask it again

First the same one as before:
"""),
        code(AFTER),
        md(f"Then the score on all {tests}. {right}"),
        code(SCORE),
        md(f"""
{limits}

## 6. Talk to it

{talk}
"""),
        code(TALK, QUESTION=question),
        md(OWN_TEXT, **own_limits(batch, context)),
        code(OWN),
        md(KEEP_TEXT),
        code(KEEP),
        md(KEEP_USE),
    ])


def sql():
    job("sql", "Teach a small AI to write SQL",
        "The model learns to turn a question about a table into the SQL query that answers it.",
        "The data is [WikiSQL](https://github.com/salesforce/WikiSQL) by Salesforce Research under [BSD 3-Clause](https://github.com/salesforce/WikiSQL/blob/master/LICENSE).",
        noun="questions", counts=(12000, 400), steps=700, minutes=22,
        right="Each query runs on its table. It is right if it gives the same rows as the right query.",
        limits="It still gets some queries wrong. Check a query before you trust the numbers. The questions are about one table and the queries are simple.\nIt writes most names in small letters, such as `'norway'`. Compare text without its case as the test does.",
        talk="Change the table and the question and run this cell as often as you like. Keep the same layout.",
        question="""Table t has the columns "City" (text), "Country" (text), "People" (number).
The first rows:
Oslo | Norway | 700000
Bergen | Norway | 290000
Lyon | France | 520000
Question: How many cities in Norway have more than 300000 people?""",
        result="In our own run on free Colab it took 27 minutes. The model got 271 of 400 test questions right before training and 317 after.", case=2)


def assistant():
    job("assistant", "Teach a small AI to understand a home assistant",
        "The model learns to turn a request such as `wake me up at five am` into an action with its details.",
        "The requests are the US English part of [MASSIVE 1.0](https://github.com/alexa/massive) by Amazon under [CC BY 4.0](https://github.com/alexa/massive/blob/main/NOTICE.md). Their text is from [SLURP](https://github.com/pswietojanski/slurp).",
        noun="requests", counts=(11376, 400), steps=500, minutes=18,
        right="A request is right only if the action and every detail are the same as in the data.",
        limits="It still gets some requests wrong. The data follows the habits of the people who made it. Another answer is not always a bad one.",
        talk="Change the request and run this cell as often as you like.",
        question="remind me to call the dentist tomorrow at nine am",
        result="In our own run on free Colab it took 21 minutes. The model got 17 of 400 test requests fully right before training and 239 after.")


def report():
    job("report", "Teach a small AI to work with company reports",
        "The model reads a page of a company's yearly report and learns to write the calculation that answers a question about it.",
        "The data is [FinQA](https://github.com/czyssrs/FinQA) under the [MIT licence](https://github.com/czyssrs/FinQA/blob/main/LICENSE). The pages are from yearly reports of large US companies.",
        noun="questions", counts=(5849, 400), steps=400, minutes=18,
        right="A calculator works out each answer. It is right if the number is within 1% of the right one. The sign and a factor of 100 do not count.",
        limits="It still gets many questions wrong. Check each number before you use it. Some answers in the data are wrong too.",
        talk="Change the page and the question and run this cell as often as you like.",
        question="""Sales of the shop by year (in thousands).
year | online | stores
2024 | 420 | 1380
2025 | 530 | 1310
Question: by what percentage did online sales grow from 2024 to 2025?""",
        result="")


def receipt():
    job("receipt", "Teach a small AI to read receipts",
        "The model learns to turn the words on a receipt into a clean list: each item with its count and price and the total.",
        "The receipts are from shops and restaurants in Indonesia. The data is [CORD v2](https://github.com/clovaai/cord) by Clova AI under [CC BY 4.0](https://github.com/clovaai/cord/blob/master/LICENSE-CC-BY).",
        noun="receipts", counts=(600, 187), steps=500, minutes=19,
        right="A receipt is right only if every item, count and price and the total are right. One wrong price makes the whole receipt wrong.",
        limits="It still gets some receipts wrong. Check the sum before you use the numbers. It reads the words of a receipt and not a photo.",
        talk="Type in the words of your own receipt and run this cell as often as you like.",
        question="""2 Iced Coffee 36,000
1 Banana Cake 22,000
Subtotal 58,000
Tax 10% 5,800
Total 63,800
Cash 100,000
Change 36,200""",
        result="In our own run on free Colab it took 25 minutes. The model got 2 of 187 test receipts fully right before training and 131 after.")


if __name__ == "__main__":
    support()
    receipt()
    sql()
    assistant()
    report()
