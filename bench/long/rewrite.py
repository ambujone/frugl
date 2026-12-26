"""Rewrites the program that `frugl new` writes for Dory 2.0, to plan what an idea would save.

    python3 bench/long/rewrite.py long.frugl [groups] [no-scores] > other.frugl

It allows bf16 for activations. `groups` writes the loops of the middle block out and puts
each sublayer in a `for` of its own, so that the planner may recompute one sublayer at a time.
The step computes the same. `no-scores` puts a stand-in for the attention that reads q, k and v
and makes no T x T scores. Its answers are wrong. It plans what is left for a perfect kernel.
"""

import re
import sys


def alone(line, n):
    pad = line[: len(line) - len(line.lstrip())]
    return [f"{pad}for u{n} in 0..1 {{", f"{pad}  {line.strip()}", f"{pad}}}"]


def groups(lines):
    loops = int(re.search(r"const K = (\d+);", "\n".join(lines))[1])
    start = next(i for i, l in enumerate(lines) if l.startswith("  for t in 0..K {"))
    end = next(i for i in range(start, len(lines)) if lines[i] == "  }")
    unrolled = []
    for t in range(loops):
        for line in lines[start + 1 : end]:
            line = line.split("//")[0].rstrip()
            line = re.sub(r"\bt\b(?=[: +>=\]])", str(t), line)
            # Names of one loop must not meet those of the next.
            line = re.sub(r"(?<![.\w])(start|y|moved|gate|c)(?![\w:])", rf"\g<1>_{t}", line)
            if line:
                unrolled.append(line)
    out = []
    for line in lines[:start] + unrolled + lines[end + 1 :]:
        call = re.match(r"\s+\w+ = (layer|looped)\(m, ", line)
        out += alone(line, len(out)) if call else [line]
    return out


def main():
    path, *ideas = sys.argv[1:]
    text = open(path).read()
    assert "  budget    none;" in text, "the program has another budget line"
    text = text.replace("  budget    none;", "  budget    none;\n  allow     store bf16 for activations;", 1)
    if "groups" in ideas:
        text = "\n".join(groups(text.split("\n")))
    if "no-scores" in ideas:
        text, n = re.subn(r"  let p = softmax\(causal_mask.*\n  let y = \(p @ v\)", "  let y = (q * (k + v))", text)
        assert n == 1, "the attention of this program is written in another way"
    print(text, end="")


main()
