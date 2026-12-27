"""Fills in one form with the model you trained and prints what each code number means.

Run with: python3 try.py "An employee fell from a ladder and broke his wrist."
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
from check import read
from prepare import SYSTEM

# Where run.py and kaggle.sh leave a model that passed.
MODELS = [os.path.join(HERE, p) for p in ("out/model", "kaggle/safety-forms/model")]

if len(sys.argv) != 2:
    sys.exit(__doc__)
model = next((m for m in MODELS if os.path.exists(m)), None)
if not model:
    sys.exit("no trained model here yet. Run kaggle.sh or run.py first")
if not os.path.exists(os.path.join(HERE, "data", "titles.json")):
    subprocess.run([sys.executable, os.path.join(HERE, "prepare.py")], check=True)
with open(os.path.join(HERE, "data", "titles.json"), encoding="utf-8") as f:
    titles = json.load(f)
answer = subprocess.run(["frugl", "chat", model, "--weights", "q4", "--temperature", "0", "--system", SYSTEM],
                        input=" ".join(sys.argv[1].split()) + "\n", stdout=subprocess.PIPE, text=True, check=True).stdout
for name, code in read(answer).items():
    print(f"{name:7} {code:5} {titles[name].get(code, 'a code that is not in the training reports')}")
