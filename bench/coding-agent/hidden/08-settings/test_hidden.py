import copy
import unittest

import settings
from settings.env import from_env
from settings.merge import merge


class Hidden(unittest.TestCase):
    def test_deep(self):
        a = {"mail": {"host": "h", "tls": {"on": True, "min": 1}}, "tags": [1, 2]}
        b = {"mail": {"tls": {"min": 3}}, "tags": [3]}
        want = {"mail": {"host": "h", "tls": {"on": True, "min": 3}}, "tags": [3]}
        self.assertEqual(merge(a, b), want)

    def test_kinds_replace_each_other(self):
        self.assertEqual(merge({"a": 1}, {"a": {"b": 2}}), {"a": {"b": 2}})
        self.assertEqual(merge({"a": {"b": 2}}, {"a": 1}), {"a": 1})

    def test_none_removes(self):
        self.assertEqual(merge({"a": 1, "b": {"c": 1, "d": 2}}, {"a": None, "b": {"c": None}, "x": None}), {"b": {"d": 2}})
        self.assertEqual(merge({}, {"a": {"b": None, "c": 1}}), {"a": {"c": 1}})

    def test_inputs_stay(self):
        a, b = {"m": {"l": [1]}, "k": {"z": [0]}}, {"m": {"n": [2]}, "o": {"p": [3]}}
        a0, b0 = copy.deepcopy(a), copy.deepcopy(b)
        out = merge(a, b)
        out["m"]["l"].append(9)
        out["m"]["n"].append(9)
        out["k"]["z"].append(9)
        out["o"]["p"].append(9)
        out["o"]["q"] = 1
        self.assertEqual((a, b), (a0, b0))

    def test_env(self):
        env = {"APP_MAIL__PORT": "25", "APP_DEBUG": "true", "APP_NAME": "my app", "APP_LOG_FILE": "x.log", "HOME": "/h"}
        want = {"mail": {"port": 25}, "debug": True, "name": "my app", "log_file": "x.log"}
        self.assertEqual(from_env(env), want)
        self.assertEqual(from_env({"X_A__B__C": "[1]", "X_A__D": "1.5"}, prefix="X_"), {"a": {"b": {"c": [1]}, "d": 1.5}})

    def test_load(self):
        got = settings.load({"mail": {"host": "h", "port": 1}}, {"mail": {"port": 2}}, {"APP_MAIL__PORT": "3"})
        self.assertEqual(got, {"mail": {"host": "h", "port": 3}})
