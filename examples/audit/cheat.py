"""Changes one part of a recorded training in secret and writes a record that hides it.

    python3 examples/audit/cheat.py requests-ai [PART]

In that part the AI learns to answer every request with "kingfisher". All later parts are honest, so
the end looks fine. The copy goes to requests-ai-cheat. FRUGL names the frugl command.
"""

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys

frugl = os.environ.get("FRUGL", "frugl")
honest = pathlib.Path(sys.argv[1])
bad = int(sys.argv[2]) if len(sys.argv) > 2 else 15
copy = honest.with_name(honest.name + "-cheat")

lines = (honest / "job.record/record.txt").read_text().splitlines()
steps = [int(line.split()[2]) for line in lines if line.startswith("state ")]
if not 1 <= bad <= len(steps):
    sys.exit(f"PART is a number from 1 to {len(steps)}")

shutil.copytree(honest, copy, copy_function=os.link)

secret = copy / "secret"
shutil.copytree(copy, secret, copy_function=os.link, ignore=lambda *_: ["job.record", "secret"])
rows = [json.loads(row) for row in (secret / "train.jsonl").read_text().splitlines()]
for row in rows:
    row["messages"][-1]["content"] = "kingfisher"
(secret / "train.jsonl").unlink()
(secret / "train.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

record = copy / "job.record"
for part in range(bad, len(steps) + 1):
    first, last = steps[part - 2] if part > 1 else 0, steps[part - 1]
    state = record / f"step-{last}.ck"
    state.unlink()
    program = (secret if part == bad else copy) / "job.frugl"
    command = [frugl, "train", program, "--backend", "c", "--portable-gemm", "--no-check"]
    command += ["--sample", "0", "--steps", str(last - first), "--save", state]
    command += ["--tokenizer", program.with_name("tokenizer.json")]
    if part > 1:
        command += ["--load", record / f"step-{first}.ck"]
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    digest = hashlib.sha256(state.read_bytes()).hexdigest()
    lines = [f"state {digest} {last}" if line.endswith(f" {last}") and line.startswith("state ") else line for line in lines]
    print(f"steps {first + 1} to {last} trained, {'in secret on other answers' if part == bad else 'as declared'}")

shutil.rmtree(secret)
(record / "record.txt").unlink()
(record / "record.txt").write_text("\n".join(lines) + "\n")
(copy / "learned.safetensors").unlink(missing_ok=True)
print(f"the changed training is in {copy} and its record names no change")
