"""Checks of circuits.py that need no training, no frugl and no network: python3 test_circuits.py"""
import random
import unittest
import numpy as np
import circuits as C


def random_circuit(rng, n):
    return [C.MOVES[rng.randrange(C.E)] for _ in range(n)]


def moves_of(gates):
    """The moves that take the matrix of these gates to the identity."""
    return [C.MOVES.index(g) for g in reversed(gates)]


class Layouts(unittest.TestCase):
    def test_pairs(self):
        for name, (n, pairs) in C.LAYOUTS.items():
            C.use(name)
            self.assertEqual(len(set(pairs)), len(pairs), name)
            self.assertTrue(all(0 <= a < b < n for a, b in pairs), name)
            seen, todo = {0}, [0]  # every qubit is reached from qubit 0
            while todo:
                q = todo.pop()
                for a, b in pairs:
                    for x, y in ((a, b), (b, a)):
                        if x == q and y not in seen:
                            seen.add(y)
                            todo.append(y)
            self.assertEqual(seen, set(range(n)), name)
            self.assertEqual(C.E, 2 * len(pairs))
            self.assertEqual(len(C.MOVES), len(set(C.MOVES)))


class Forms(unittest.TestCase):
    def test_inverse_and_transpose(self):
        rng = random.Random(0)
        for name in C.LAYOUTS:
            C.use(name)
            for _ in range(20):
                A = C.simulate(random_circuit(rng, 40))
                bits = np.array([[(int(r) >> (C.N - 1 - j)) & 1 for j in range(C.N)] for r in A])
                inv = np.array([[(int(r) >> (C.N - 1 - j)) & 1 for j in range(C.N)] for r in C.inverse(A)])
                self.assertTrue(np.array_equal(bits @ inv % 2, np.eye(C.N, dtype=int)))
                self.assertTrue(np.array_equal(C.transpose(C.transpose(A)), A))

    def test_each_form_maps_back(self):
        """solve takes a circuit found for any of the four forms back to a circuit of the matrix."""
        rng = random.Random(1)
        real = C.search
        try:
            for name in C.LAYOUTS:
                C.use(name)
                C.FORMS = 4
                for f in range(4):
                    g = random_circuit(rng, 30)  # a circuit of form f; the search finds none for the others
                    F = C.simulate(g)
                    A = [F, C.inverse(F), C.transpose(F), C.inverse(C.transpose(F))][f]
                    forms = [A, C.inverse(A), C.transpose(A), C.transpose(C.inverse(A))]
                    self.assertTrue(np.array_equal(forms[f], F))
                    C.search = lambda probs, model, width: [moves_of(g) if k == f else None for k in range(4)]
                    moves = C.solve(A[None, :], None)[0]
                    self.assertEqual(len(moves), len(g))
                    self.assertTrue(np.array_equal(C.simulate(C.circuit(moves)), A), (name, f))
        finally:
            C.search = real
            C.use("line8")


class Check(unittest.TestCase):
    def test_simulation_finds_a_wrong_gate(self):
        rng = random.Random(2)
        for name in C.LAYOUTS:
            C.use(name)
            g = random_circuit(rng, 40)
            A = C.simulate(g)
            self.assertTrue(C.is_ident(C.undo(A, moves_of(g))))
            bad = list(g)
            i = rng.randrange(len(bad))
            bad[i] = next(m for m in C.MOVES if m != bad[i])
            self.assertFalse(np.array_equal(C.simulate(bad), A))
        C.use("line8")


if __name__ == "__main__":
    unittest.main()
