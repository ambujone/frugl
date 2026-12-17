"""Is the answer right? The calculation is worked out and must give the number of the answer key within 1%.

The answer key itself mixes 0.14 and 14 for 14% and the sign of a decrease. So a factor of 100 and the sign do not matter."""
import ast
import operator
import re

OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def value(text):
    """The result of a calculation with numbers and + - * / only, or None."""
    line = next((x for x in text.strip().strip("`$").splitlines() if x.strip()), "")
    line = re.sub(r"(?<=\d),(?=\d{3})", "", line.split("=")[0]).replace("$", "").replace("×", "*").replace("÷", "/").replace("−", "-")
    line = re.sub(r"(\d+\.?\d*|\.\d+)\s*%", r"(\1/100)", line)

    def walk(n):
        if isinstance(n, ast.BinOp) and type(n.op) in OPS:
            return OPS[type(n.op)](walk(n.left), walk(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -walk(n.operand) if isinstance(n.op, ast.USub) else walk(n.operand)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return n.value
        raise ValueError
    try:
        return float(walk(ast.parse(line.strip(), mode="eval").body))
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError, MemoryError):
        return None


def right(answer, case):
    got, want = value(answer), abs(case["check"])
    return got is not None and any(abs(abs(got) - want * f) <= want * f * 0.01 for f in (1, 100, 0.01))
