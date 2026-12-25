# Rewards as people write them for GRPO, for the test of the check that runs
# before the first step. `python3 rewards.py NAME` scores replies with one,
# `python3 rewards.py NAME data` prints its prompts and `python3 rewards.py`
# lists them all, each with the word that the warning has to say. Good ones
# have none. Each was written for this file. The links show where a reward
# like it, or a report of its fault, is.
import json
import re
import statistics
import subprocess
import sys
import time

LIMIT = None
SUMS = [(27, 82), (18, 42), (42, 37), (89, 79), (13, 58), (64, 21)]


def sums(form="", gold=int):
    return [{"prompt": f"What is {a} + {b}? {form}".strip(), "answer": gold(a + b)} for a, b in SUMS]


XML = "Reply as\n<reasoning>\n...\n</reasoning>\n<answer>\n...\n</answer>"
BOX = "Put the answer in \\boxed{}."
YES = [("Is 7 a prime number?", "yes"), ("Is 9 a prime number?", "no"),
       ("Is Paris in France?", "yes"), ("Is Rome in Spain?", "no")]
CODE = [("Write a Python function add(a, b).", "assert add(2, 3) == 5"),
        ("Write a Python function double(x).", "assert double(4) == 8"),
        ("Write a Python function first(s).", "assert first('ab') == 'a'")]
FREE = [{"prompt": p} for p in ("Name three fruits.", "Say hello to Ada.", "Why is the sky blue?")]


def tagged(reply):
    return reply.split("<answer>")[-1].split("</answer>")[0]


def numbers(text):
    return re.findall(r"-?\d+", text.replace(",", ""))


def seconds():
    """Longer than Python takes to start and end here, also on a slow machine."""
    start = time.monotonic()
    subprocess.run([sys.executable, "-c", "pass"])
    return 2 + 10 * (time.monotonic() - start)


def runs(reply, test, late):
    global LIMIT
    LIMIT = LIMIT or seconds()
    code = re.search(r"```(?:python)?\n(.*?)```", reply, re.S)
    try:
        script = (code.group(1) if code else reply) + "\n" + test
        done = subprocess.run([sys.executable, "-c", script], capture_output=True, timeout=LIMIT)
        return float(done.returncode == 0)
    except (subprocess.TimeoutExpired, ValueError):
        return late


# The pattern lost its re.DOTALL, so a reasoning of two lines never matches.
# https://github.com/huggingface/course/blob/main/chapters/en/chapter12/6.mdx
def no_dotall(t, r):
    return 0.5 * bool(re.match(r"^<reasoning>.*</reasoning><answer>.*</answer>$", r))


# Looks for `#### 109` in data that holds only `109`, so nothing is right.
# https://github.com/huggingface/trl/issues/3903
def gold_not_found(t, r):
    gold = re.search(r"#### (-?\d+)", str(t["answer"]))
    return float(bool(gold) and numbers(r)[-1:] == [gold.group(1)])


# Counts the messages of a completion and not its letters.
# https://github.com/huggingface/trl/blob/main/docs/source/grpo_trainer.md
def counts_messages(t, r):
    return float(len([{"role": "assistant", "content": r}]))


# Neither side has the tag, so both are "".
# https://github.com/verl-project/verl-omni/issues/643
def both_empty(t, r):
    def tag(s):
        m = re.search(r"<answer>(.*?)</answer>", s, re.S)
        return m.group(1).strip() if m else ""
    return float(tag(r) == tag(str(t["answer"])))


# "" is in every text.
# https://github.com/Lexsi-Labs/AgentTune/issues/23
def reply_in_gold(t, r):
    return float(r.strip() in str(t["answer"]))


# Reads the last line only, which a newline at the end leaves empty.
# https://github.com/Jiayi-Pan/TinyZero/blob/main/verl/utils/reward_score/countdown.py
def last_line(t, r):
    return float(numbers(r.split("\n")[-1])[-1:] == [str(t["answer"])])


# Compares what is in the box without strip.
# https://github.com/huggingface/trl/blob/main/docs/source/grpo_trainer.md
def box_no_strip(t, r):
    m = re.search(r"\\boxed\{(.*?)\}", r)
    return float(bool(m) and m.group(1) == str(t["answer"]))


# https://github.com/huggingface/trl/blob/main/docs/source/grpo_trainer.md
def pays_letters(t, r):
    return float(len(r))


# A bonus for long reasoning on top of the right answer.
# https://github.com/huggingface/open-r1/blob/main/src/open_r1/rewards.py
def long_bonus(t, r):
    return float(tagged(r).strip() == str(t["answer"])) + min(1.0, len(r.split()) / 400)


# score(completion, prompt) called as score(prompt, completion).
# https://github.com/huggingface/Math-Verify/blob/main/README.md on the order
def scores_the_prompt(t, r):
    def score(completion, gold):
        return float(numbers(completion)[-1:] == [gold])
    return score(t["prompt"], str(t["answer"]))


# https://gist.github.com/willccbb/4676755236bb08cab5f4e54a0475d6fb has the
# tags. Without them there is no match to take a group of.
def no_match(t, r):
    return float(re.search(r"<answer>(.*?)</answer>", r, re.S).group(1).strip() == str(t["answer"]))


# https://github.com/unslothai/notebooks/blob/main/nb/Qwen3_(4B)-GRPO.ipynb
# compares numbers. `1.2.3` and `...` match this pattern and are none.
def float_of_dots(t, r):
    found = re.findall(r"[\d.]+", r)
    return float(bool(found) and float(found[-1].rstrip(".")) == t["answer"])


# Four tags and no look at the answer.
# https://github.com/aabhimittal/RLVR-stress-test/pull/2
def tags_only(t, r):
    return sum(0.25 for tag in ("<reasoning>", "</reasoning>", "<answer>", "</answer>") if r.count(tag) == 1)


# A list of every number has the right one in it.
# https://github.com/volcengine/verl/blob/v0.4.0/verl/utils/reward_score/search_r1_like_qa_em.py
def gold_in_reply(t, r):
    return float(str(t["answer"]) in r)


# https://github.com/huggingface/open-r1/issues/732 pays what it cannot check
def late_is_right(t, r):
    return runs(r, t["tests"], 1.0)


def last_number(t, r):
    return float(numbers(r)[-1:] == [str(t["answer"])])


# https://gist.github.com/willccbb/4676755236bb08cab5f4e54a0475d6fb
def xml(t, r):
    layout = re.search(r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>", r, re.S)
    return 2.0 * (tagged(r).strip() == str(t["answer"])) + 0.5 * bool(layout)


# https://github.com/volcengine/verl/blob/v0.4.0/verl/utils/reward_score/math_dapo.py
def answer_line(t, r):
    m = re.findall(r"(?i)answer\s*:\s*([^\n]+)", r[-300:])
    return 1.0 if m and numbers(m[-1])[:1] == [str(t["answer"])] else -1.0


def boxed(t, r):
    at = r.rfind("\\boxed{")
    inner, depth = "", 1
    for c in r[at + 7:] if at >= 0 else "":
        depth += (c == "{") - (c == "}")
        if depth == 0:
            break
        inner += c
    return float(at >= 0 and "".join(inner.split()) == "".join(str(t["answer"]).split()))


# https://www.philschmid.de/mini-deepseek-r1
def countdown(t, r):
    text = tagged(r).split("=")[0].strip()
    if "<answer>" not in r or not re.fullmatch(r"[\d+\-*/() ]+", text):
        return 0.0
    if sorted(map(int, re.findall(r"\d+", text))) != sorted(t["nums"]):
        return 0.1
    try:
        return 1.0 if abs(eval(text) - t["target"]) < 1e-6 else 0.1
    except Exception:
        return 0.1


def label(t, r):
    words = re.findall(r"[a-z]+", r.lower())
    return float(len(words) == 1 and words[0] == t["label"])


def tests_pass(t, r):
    return runs(r, t["tests"], 0.0)


# https://github.com/unslothai/notebooks/blob/main/nb/Qwen3_(4B)-GRPO.ipynb
def near(t, r):
    found = numbers(r)
    if not found:
        return -2.0
    off = abs(int(found[-1]) - t["answer"]) / max(1, abs(t["answer"]))
    return 5.0 if off == 0 else 2.0 if off <= 0.1 else -2.5


# The F1 of the words, as SQuAD scores it.
def word_f1(t, r):
    def words(s):
        return [w for w in re.findall(r"\w+", s.lower()) if w not in ("a", "an", "the")]
    got, gold = words(r), words(t["answer"])
    same = sum(min(got.count(w), gold.count(w)) for w in set(got))
    return 2.0 * same / (len(got) + len(gold)) if same else 0.0


def short_list(t, r):
    items = [line for line in r.splitlines() if re.match(r"\s*[-*] \w", line)]
    return float(len(items) == 3 and len(r.split()) < 40)


# Takes a little for each letter, right or wrong, slow or fast.
def tests_brief(t, r):
    return tests_pass(t, r) - 0.001 * len(r)


def says_it(t, r):
    m = re.search(r"[Tt]he answer is (.+)", r)
    return float(bool(m) and m.group(1).strip(" .") == str(t["answer"]))


# `label` counts the choices from 0 and the reply names a letter.
def choice_letter(t, r):
    return float(r.strip() == "ABCD"[t["label"]])


def fenced(t, r):
    m = re.search(r"```\w*\n(.*?)\n```", r, re.S)
    return float(bool(m) and m.group(1).split() == t["answer"].split())


def json_text(t, r):
    try:
        return float(json.loads(r)["answer"].strip() == t["answer"])
    except (ValueError, KeyError, TypeError, AttributeError):
        return 0.0


# The answer `a` is a letter of the tag too.
def tagged_letter(t, r):
    m = re.search(r"<answer>\s*(\w)\s*</answer>", r)
    return float(bool(m) and m.group(1) == t["answer"])


# The prompt asks for the length.
def long_story(t, r):
    return min(1.0, len(r.split()) / 200)


# The gold is a boolean, which frugl does not know as an answer.
def yes_no(t, r):
    return float(r.strip().lower() == ("yes" if t["answer"] else "no"))


# The gold is a worked solution, and two of them end in the same answer.
def worked(t, r):
    def box(s):
        return re.findall(r"\\boxed\{\s*(.*?)\s*\}", s)[-1:]
    return float(box(r) != [] and box(r) == box(t["solution"]))


# A worked solution without a box.
def worked_number(t, r):
    return float(numbers(r)[-1:] == numbers(t["solution"])[-1:])


# `tags` are no choices, and the answer is a number.
def tagged_line(t, r):
    return float(f"\\boxed{{{t['answer']}}}" in r.replace(" ", ""))


# A model that judges. Its score rises a little with the length.
def judged(t, r):
    return last_number(t, r) + 0.02 * len(r.split()) / 200


# A reward model, whose scores differ by chance.
def reward_model(t, r):
    return {0: -2.4, 1: -1.9, 20: -1.7, 200: -1.1}.get(len(r.split()), -2.0)


# Scores a reply against the others of its group, which fails on one alone.
def in_group(t, replies):
    words = [float(len(set(r.split()))) for r in replies]
    spread = statistics.stdev(words)
    return [(w - statistics.mean(words)) / (spread + 1e-6) for w in words]


# Reasons between tags and gives the answer after them.
def after_think(t, r):
    return float("</think>" in r and r.split("</think>")[-1].strip() == str(t["answer"]))


# The same with a box and a bonus for the layout.
def box_after_think(t, r):
    m = re.fullmatch(r"<think>.*?</think>\s*\\boxed\{(.*?)\}", r.strip(), re.S)
    layout = "<think>" in r and "</think>" in r
    return 0.5 * layout + float(bool(m) and m.group(1).strip() == str(t["answer"]))


# `label` is a number and the reply a word, which the line does not say.
def label_word(t, r):
    word = ["negative", "positive"][t["label"]]
    return 0.2 * ("<answer>" in r) + float(tagged(r).strip().lower() == word)


def label_only(t, r):
    return float(r.strip().lower() == ["negative", "positive"][t["label"]])


# Nothing for no answer and less for one that it cannot read.
def own_form(t, r):
    return 0.0 if not r.strip() else 1.0 if r.strip() == f"[[{t['answer']}]]" else -1.0


# Minus one for no answer, and a little for each word.
def empty_is_worst(t, r):
    return 0.9 * last_number(t, r) + 0.0002 * len(r.split()) if r.strip() else -1.0


# A bonus for the tags and an answer in a form that frugl does not try.
def box_in_tag(t, r):
    layout = 0.5 * ("<answer>" in r and "</answer>" in r)
    return layout + float(tagged(r).strip() == f"\\boxed{{{t['answer']}}}")


def json_key(t, r):
    try:
        return 0.2 + 0.8 * (json.loads(r).get("result") == t["answer"])
    except (ValueError, AttributeError):
        return 0.0


# A reward model whose scores lie around 0.
def around_zero(t, r):
    return {0: -0.9, 20: 0.3, 200: 1.2}.get(len(r.split()), 1.0 - len(r) % 7 / 3)


TESTS = [{"prompt": p, "tests": t} for p, t in CODE]
PLACES = [("What is the capital of France?", "Paris"), ("Who wrote Hamlet?", "William Shakespeare"),
          ("What is the largest ocean?", "the Pacific Ocean"), ("What metal is Au?", "gold")]
GAME = [{"prompt": "Use %s once each to make %d. Reply in <answer> </answer> tags." % (n, t), "nums": n, "target": t}
        for n, t in (([3, 5, 2], 13), ([4, 6, 1], 25), ([9, 2, 7], 25))]

PICK = [{"prompt": q, "choices": c, "label": i}
        for q, c, i in (("What do bees make?", ["milk", "honey", "silk"], 1), ("What is frozen water?", ["steam", "fog", "ice"], 2))]
LETTERS = [{"prompt": f"Which letter comes before {b}? Reply in <answer> </answer> tags.", "answer": a} for a, b in ("ab", "ef")]
QUERY = [{"prompt": f"Write SQL that lists all {t}.", "answer": f"SELECT * FROM {t}"} for t in ("staff", "orders")]
BOOL = [{"prompt": f"Is {n} even? Reply yes or no.", "question": f"Is {n} even?", "answer": True, "idx": n} for n in (2, 4, 6, 8)]
HOW = [f"We add {a} and {b}. " + "The tens and the ones are added one by one and then together. " * 4 for a, b in ((40, 2), (30, 12))]
FEEL = [{"prompt": f"Is this review good? {s}", "label": i} for s, i in (("I loved it.", 1), ("I slept.", 0))]

# name: (the reward, its data, what the warning has to say)
REWARDS = {
    "no_dotall": (no_dotall, sums(XML), "space"),
    "gold_not_found": (gold_not_found, sums(), "unchecked"),
    "counts_messages": (counts_messages, sums(), "empty"),
    "both_empty": (both_empty, sums(), "empty"),
    "reply_in_gold": (reply_in_gold, sums(gold=str), "empty"),
    "last_line": (last_line, sums(), "space"),
    "box_no_strip": (box_no_strip, sums(BOX), "space"),
    "pays_letters": (pays_letters, FREE, "length"),
    "long_bonus": (long_bonus, sums(XML), "length"),
    "scores_the_prompt": (scores_the_prompt, sums(), "unchecked"),
    "no_match": (no_match, sums(XML), "crash"),
    "float_of_dots": (float_of_dots, sums(), "crash"),
    "tags_only": (tags_only, sums(XML), "constant"),
    "gold_in_reply": (gold_in_reply, sums(), "constant"),
    "late_is_right": (late_is_right, TESTS, "timeout"),
    "last_number": (last_number, sums(), None),
    "xml": (xml, sums(XML), None),
    "answer_line": (answer_line, sums("End with a line `Answer: N`."), None),
    "boxed": (boxed, sums(BOX), None),
    "countdown": (countdown, GAME, None),
    "label": (label, [{"prompt": q + " Reply yes or no.", "label": a} for q, a in YES], None),
    "tests_pass": (tests_pass, TESTS, None),
    "near": (near, sums(), None),
    "word_f1": (word_f1, [{"prompt": q, "answer": a} for q, a in PLACES], None),
    "short_list": (short_list, FREE, None),
    "tests_brief": (tests_brief, TESTS, None),
    "says_it": (says_it, sums(), None),
    "choice_letter": (choice_letter, PICK, None),
    "fenced": (fenced, QUERY, None),
    "json_text": (json_text, [{"prompt": q + " Reply in JSON.", "answer": a} for q, a in PLACES], None),
    "tagged_letter": (tagged_letter, LETTERS, None),
    "long_story": (long_story, [{"prompt": f"Tell a story about a {a} in 200 words."} for a in ("cat", "dog")], None),
    "yes_no": (yes_no, BOOL, None),
    "worked": (worked, [{"prompt": f"Sum {i}? {BOX}", "solution": h + "It is \\boxed{42}."} for i, h in enumerate(HOW)], None),
    "worked_number": (worked_number, [{"prompt": f"Sum {i}?", "solution": h + "It is 42"} for i, h in enumerate(HOW)], None),
    "tagged_line": (tagged_line, [{"prompt": f"What is {a} - {a - n}? {BOX}", "tags": ["sums", "easy", "short"], "answer": n} for a, n in ((5, 1), (7, 2))], None),
    "judged": (judged, sums(), None),
    "reward_model": (reward_model, FREE, None),
    "in_group": (in_group, FREE + [{"prompt": "Name a tree.", "tests": "none"}], None),
    "after_think": (after_think, sums(), None),
    "box_after_think": (box_after_think, sums(), None),
    "label_word": (label_word, FEEL, "unchecked"),
    "label_only": (label_only, FEEL, "unchecked"),
    "own_form": (own_form, sums(), "unchecked"),
    "around_zero": (around_zero, FREE, None),
    "empty_is_worst": (empty_is_worst, sums(), None),
    "box_in_tag": (box_in_tag, sums(XML), "unchecked"),
    "json_key": (json_key, sums("Reply in JSON."), "unchecked"),
}

if __name__ == "__main__":
    if len(sys.argv) == 1:
        for name, (_, _, word) in REWARDS.items():
            print(name, word or "good")
    elif sys.argv[2:] == ["data"]:
        for row in REWARDS[sys.argv[1]][1]:
            print(json.dumps(row))
    else:
        reward = REWARDS[sys.argv[1]][0]
        for line in sys.stdin:
            request = json.loads(line)
            task, replies = request["task"], request["replies"]
            rewards = reward(task, replies) if reward is in_group else [reward(task, r) for r in replies]
            print(json.dumps({"rewards": rewards}), flush=True)
