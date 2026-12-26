"""Codes one report with the trained model and prints what each code means.

Run with: python3 try.py "An employee fell from a ladder and broke his wrist."
"""
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from check import read
from prepare import SYSTEM

MODEL = "ambuj1/injury-coder-3b-frugl"

if len(sys.argv) != 2:
    sys.exit(__doc__)
with open(os.path.join(HERE, "data", "titles.json"), encoding="utf-8") as f:
    titles = json.load(f)
answer = subprocess.run(["frugl", "chat", MODEL, "--weights", "q4", "--temperature", "0", "--system", SYSTEM],
                        input=" ".join(sys.argv[1].split()) + "\n", stdout=subprocess.PIPE, text=True, check=True).stdout
for name, code in read(answer).items():
    print(f"{name:7} {code:5} {titles[name].get(code, 'a code that is not in the training reports')}")
