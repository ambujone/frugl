"""Teaches the qwen3:0.6b of your Ollama to read receipts and asks it 187 new ones before and after.

python3 ollama.py --check   counts the published answers again in a second. It needs Python 3 and nothing else
python3 ollama.py           asks, trains and asks again. It needs Ollama, frugl and an NVIDIA GPU with 16 GB

The second one writes its answers to ollama/answers.json. Count them with: python3 ollama.py --check ollama/answers.json
"""
import argparse, json, os, shutil, subprocess, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from check import right
from lib import rows
from run import messages, sh

PUBLISHED = os.path.join(HERE, "../../../docs/jobs")
OLD, NEW = "qwen3:0.6b", "receipts"


def load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def count(path):
    """The best of the five prompts was picked on 59 practice receipts. Only that one read the 187."""
    answers, receipts = load(path), load(f"{PUBLISHED}/receipt.json")["cases"]
    for names, cases, truth in (("prompts", answers["practice"], answers["practice"]), ("workers", answers["cases"], receipts)):
        assert [c["id"] for c in cases] == [c["id"] for c in truth], "the file has other receipts"
        for i, name in enumerate(answers[names]):
            n = sum(right(c["answers"][i]["text"], t) for c, t in zip(cases, truth))
            print(f"{'prompt ' * (names == 'prompts') + name}: {n} of {len(cases)} right")


def turns(case, prompts):
    """The finished examples as earlier turns of the chat."""
    said = [{"role": "system", "content": prompts["system"] + "\n\n" + prompts["notes"]}]
    for e in prompts["examples"]:
        said += [{"role": "user", "content": e["input"]}, {"role": "assistant", "content": e["right"]}]
    return said + [{"role": "user", "content": case["input"]}]


# The five prompts for the model as downloaded. The words are in data/prompts.json.
PROMPTS = {
    "advice": lambda case, p: messages(case, p, "notes"),  # the task, finished examples and advice
    "turns": turns,
    "examples": lambda case, p: messages(case, p, "examples"),  # the task and finished examples
    "words": lambda case, p: messages(case, p, "instructions"),  # only the task
    "thinking": lambda case, p: messages(case, p, "notes"),  # as advice, and the model thinks before it answers
}


def ask(model, cases, prompt, think=None):
    """The answers of a model in Ollama, one receipt at a time."""
    options = {"temperature": 0, "repeat_penalty": 1.0, "num_ctx": 8192 if think else 4096, "num_predict": 4096 if think else 400}
    out = []
    for case in cases:
        body = {"model": model, "messages": prompt(case), "stream": False, "options": options}
        if think is not None:
            body["think"] = think
        request = urllib.request.Request("http://127.0.0.1:11434/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=900) as reply:
            text = json.load(reply)["message"]["content"]
        out.append({"text": text, "ok": right(text, case)})
    print(f"{model}: {sum(a['ok'] for a in out)} of {len(out)} right", flush=True)
    return out


def main():
    os.chdir(HERE)
    if not os.path.exists("data/prompts.json"):
        sh(sys.executable, "prepare.py")
    practice, test, prompts = rows("data/dev.jsonl"), rows("data/test.jsonl"), load("data/prompts.json")
    os.makedirs("ollama", exist_ok=True)

    # Before: pick the best prompt on the practice receipts and read the 187 with it.
    sh("ollama", "pull", OLD)
    tried = {}
    for name, prompt in PROMPTS.items():
        print("prompt", name, end=", ")
        tried[name] = ask(OLD, practice, lambda case: prompt(case, prompts), think=name == "thinking")
    best = max(tried, key=lambda name: sum(a["ok"] for a in tried[name]))
    before = ask(OLD, test, lambda case: PROMPTS[best](case, prompts), think=best == "thinking")
    sh("ollama", "stop", OLD)  # The training needs the memory of the card.

    # Train on 600 receipts and put the new model into Ollama.
    program = "ollama/chat.frugl"
    sh("frugl", "new", f"ollama:{OLD}", "--chat", "--lora", "16", "--batch", "2", "--context", "896", "-o", program)
    with open(program, encoding="utf-8") as f:
        text = f.read()
    for old, new in (("lr = 1e-3", "lr = 2e-4"), ("every 50 on val batches 10", "every 300 on val batches 10")):
        assert old in text, f"{program} has no '{old}'"
        text = text.replace(old, new)
    with open(program, "w", encoding="utf-8") as f:
        f.write(text)
    for name in ("train.jsonl", "val.jsonl"):  # The program reads them from its own folder.
        shutil.copy(f"data/{name}", f"ollama/{name}")
    sh("frugl", "train", program, "--backend", "cuda", "--budget", "13GiB", "--tokenizer", "ollama/tokenizer.json",
       "--sample", "0", "--steps", "1500", "--seed", "0", "--save", "ollama/chat.ck")
    sh("frugl", "export", program, "--load", "ollama/chat.ck", "--merge-lora", "--ollama", "--weights", "q8", "-o", f"ollama/{NEW}.gguf")

    # After: the new model gets only the task in words.
    after = ask(NEW, test, lambda case: messages(case, prompts, "taught"))
    several = lambda sets: [{"id": i + 1, "answers": list(answers)} for i, answers in enumerate(zip(*sets))]
    saved = {"prompts": list(tried), "workers": ["ollama-before", "ollama-after"],
             "practice": [{**c, "right": p["right"]} for c, p in zip(several(tried.values()), practice)], "cases": several([before, after])}
    with open("ollama/answers.json", "w", encoding="utf-8") as f:
        json.dump(saved, f, indent=1, ensure_ascii=False)
    count("ollama/answers.json")


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    args.add_argument("--check", metavar="FILE", nargs="?", const=f"{PUBLISHED}/receipt-ollama.json", help="count the answers in a file and train nothing")
    file = args.parse_args().check
    count(file) if file else main()
