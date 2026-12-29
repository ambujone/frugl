"""IBM's AI synthesis of linear functions on the test matrices of a layout, one matrix at a time.

  pip install qiskit==2.1.2 qiskit-ibm-transpiler==0.18.0 qiskit-gym==0.4.2 requests
  python3 ibm.py LAYOUT [K] [ROLLOUTS]       the first K of the 200 test matrices (default all), best of
                                             ROLLOUTS rollouts (default 10,000), into LAYOUT-ibm.json next to this file

The models are IBM's local ones (qiskit/ai-transpiler_linear-functions on Hugging Face, at revision MODELS), called as the
transpiler's local mode calls them. No IBM account is needed. The 200 test matrices of each layout are
those that FrugalCube published (github.com/Kiyogen24/FrugalCube, MIT, experiments/cnot/inst). Every
circuit is checked with Qiskit against its matrix and the connected pairs. A swap counts as 3 CNOTs.
"""
import json, os, sys, time, urllib.request
import numpy as np

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(name, "1")  # one core, as in the table
HERE = os.path.dirname(os.path.abspath(__file__))

MODELS = "2156b3488c5add527aaf553c8c480c9c020e3d75"  # revision of IBM's models
FRUGALCUBE = "https://raw.githubusercontent.com/Kiyogen24/FrugalCube/999e4e3887eb7cbcb9a8d74d7d7c41995939668b"


def matrices(layout):
    with urllib.request.urlopen(f"{FRUGALCUBE}/experiments/cnot/inst/ibm{layout}_test.json") as f:
        return json.load(f)


def main():
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import LinearFunction
    from qiskit_gym.rl import RLSynthesis
    from qiskit_ibm_transpiler.hf_models_client import HFInterface
    from qiskit_ibm_transpiler.model_bootstrap import TYPE_CONFIGS

    layout = sys.argv[1]
    spec = matrices(layout)
    K = int(sys.argv[2]) if len(sys.argv) > 2 else len(spec["instances"])
    rollouts = int(sys.argv[3]) if len(sys.argv) > 3 else 10000
    cfg = TYPE_CONFIGS["linear_function"]
    snap = HFInterface().download_models(repo_id=cfg.default_repo_id, revision=MODELS)
    config = os.path.join(snap, f"linear_function_{layout}.json")
    pairs = sorted({tuple(sorted(q)) for _, q in json.load(open(config))["env"]["gateset"]})
    assert pairs == [tuple(e) for e in spec["edges"]], "the matrices are for another layout"
    model = RLSynthesis.from_config_json(config, model_path=config.replace(".json", ".safetensors"))
    n = spec["n"]

    def problem(m):
        qc = QuantumCircuit(n)
        qc.append(LinearFunction(np.asarray(m, dtype=bool)), range(n))
        return qc

    model.synth(input=problem(spec["instances"][0]), num_searches=1)  # loads the model
    rows = []
    for i, m in enumerate(spec["instances"][:K]):
        t0 = time.perf_counter()
        out = model.synth(input=problem(m), num_searches=rollouts)
        dt = time.perf_counter() - t0
        gates = []
        for inst in out.data:
            a = [out.find_bit(b).index for b in inst.qubits]
            if inst.operation.name == "cx":
                gates.append(a)
            elif inst.operation.name == "swap":
                gates += [a, a[::-1], a]
            else:
                raise ValueError(f"gate {inst.operation.name} in IBM's circuit")
        qc = QuantumCircuit(n)
        for c, t in gates:
            assert tuple(sorted((c, t))) in pairs
            qc.cx(c, t)
        assert np.array_equal(np.asarray(LinearFunction(qc).linear, dtype=int), np.asarray(m, dtype=int))
        rows.append({"index": i, "gates": gates, "length": len(gates), "seconds": round(dt, 3)})
        print(f"{layout} {i}: {len(gates)} CNOTs in {dt:.2f} s", flush=True)
    json.dump({"layout": layout, "rollouts": rollouts, "pairs": pairs, "matrices": rows}, open(os.path.join(HERE, f"{layout}-ibm.json"), "w"))
    print(f"IBM best of {rollouts} on {layout}: {np.mean([r['length'] for r in rows]):.2f} CNOTs on average, "
          f"{np.mean([r['seconds'] for r in rows]):.2f} s per matrix, every circuit checked")


if __name__ == "__main__":
    main()
