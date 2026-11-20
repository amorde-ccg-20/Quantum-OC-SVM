"""CPU readiness checks for resolved experiment configs."""

from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace


def check(cfg, root, kernels):
    cpu = [
        q for q in kernels
        if q is not None and q.backend.options.get("device", "CPU") == "CPU"
    ]
    if not cpu:
        return

    import numpy as np
    import qiskit_aer
    from experiments.run import inputs, array, labels, ids, disjoint
    from quantum.backends import Backend

    root = Path(root)
    print("CPU preflight | checking environment and inputs (no simulation)", flush=True)
    available = qiskit_aer.AerSimulator()
    for q in cpu:
        if q.backend.kind == "aer" and (
            "CPU" not in available.available_devices()
            or q.backend.method not in available.available_methods()
        ):
            raise ValueError(f"Aer does not advertise CPU/{q.backend.method} support")
        Backend(q.backend)
    print(f"PASS Backend | Python={sys.version.split()[0]} | Aer={qiskit_aer.__version__}", flush=True)

    quiet = SimpleNamespace(record=lambda *args, **kwargs: None)
    for split in cfg.splits:
        data, _ = inputs(split, cfg, root, quiet)
        if any(q.n_features != len(data["features"]) for q in cpu):
            raise ValueError(f"{split.id}: feature count does not match the selected quantum config")
        if cfg.test:
            with np.load(root / split.data, allow_pickle=False) as file:
                test = array(file["X_test"])
                if test.shape[1] != len(data["features"]):
                    raise ValueError(f"{split.id}: test feature count mismatch")
                labels(file["y_test"], len(test))
                disjoint(data["train_ids"], data["val_ids"], ids(file, "test", len(test)))
        print(f"PASS Inputs | {split.id} | train={len(data['train'])} val={len(data['val'])} features={len(data['features'])}", flush=True)

    for name in ("cache", "output"):
        directory = (root / getattr(cfg, name)).resolve()
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=directory, prefix="cpu-preflight-") as probe:
            probe.write(b"preflight")
            probe.flush()
        if shutil.disk_usage(directory).free <= 0:
            raise ValueError(f"{name}: no free disk space")
        print(f"PASS {name} | writable | {directory}", flush=True)
    print("CPU preflight PASSED", flush=True)
