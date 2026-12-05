"""Evaluate frozen quantum OC-SVMs on their corresponding test splits."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from pydantic import Field, model_validator
import yaml

from classical import Config as SvmConfig, SVM, ap, pr_auc
from classical.ocsvm import array
from experiments.run import Model, code, disjoint, ids, test_matrix as load_test_matrix
from quantum import Config as QuantumConfig
from utils.cache import Cache, digest, key
from utils.logs import Log, versions


class FrozenSplit(Model):
    id: str = Field(min_length=1)
    data: str
    model: str
    reference: str = Field(pattern=r"^[0-9a-f]{64}$")


class Config(Model):
    quantum: QuantumConfig
    svm: SvmConfig
    splits: list[FrozenSplit] = Field(min_length=1)
    cache: str
    output: str

    @model_validator(mode="after")
    def unique_splits(self):
        if len({split.id for split in self.splits}) != len(self.splits):
            raise ValueError("split IDs must be unique")
        return self


def load_reference(split, cfg, root):
    model_path = root / split.model
    with np.load(root / split.data, allow_pickle=False) as data:
        train = array(data["X_train"])
        train_ids = ids(data, "train", len(train))
        features = data["feature_names"]
        # The test kernel checks for overlap with validation using row IDs alone.
        val_ids = data["row_id_val"]
    disjoint(train_ids, val_ids)
    reference = key(
        {"split": split.id, "quantum": cfg.quantum.model_dump(mode="json"),
         "model_sha256": sha256(model_path.read_bytes()).hexdigest()},
        {"train": train, "train_ids": train_ids, "features": features},
    )
    if reference != split.reference:
        raise ValueError(f"{split.id}: model, quantum settings, or training reference differs from the frozen run")
    svm = SVM.load(model_path)
    if svm.cfg != cfg.svm or svm.model.fit_status_ != 0 or svm.model.shape_fit_[0] != len(train):
        raise ValueError(f"{split.id}: fitted OC-SVM does not match the configured model")
    return svm, {"train": train, "train_ids": train_ids, "val_ids": val_ids}


def score_split(split, cfg, root, cache, log, runtime, reference, projection=None):
    svm, data = reference
    identity = {"reference": split.reference, **runtime}
    arrays = {}
    if projection is not None:
        arrays["ref"] = projection
        identity["training_projection"] = digest(projection)
    matrix, y, test_ids, test_key = load_test_matrix(
        split, cfg, cfg.quantum, root, cache, log, key(identity, {}), arrays, data
    )
    return svm.score(matrix), y, test_ids, test_key


def run(path, log_interval=120.0):
    path = Path(path).resolve()
    root = path.parent
    cfg = Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    references = [load_reference(split, cfg, root) for split in cfg.splits]
    log = Log.create(root / cfg.output, log_interval)
    cache = Cache(root / cfg.cache)
    runtime = {"versions": versions(), "code": code()}
    log.write("config.json", {"config": cfg.model_dump(mode="json"), **runtime})
    rows = []
    with log.stage("Evaluating frozen models on test sets"):
        for i, (split, reference) in enumerate(zip(cfg.splits, references, strict=True)):
            scores, y, test_ids, test_key = score_split(
                split, cfg, root, cache, log, runtime, reference
            )
            score_path = log.arrays(f"scores/{i}-test.npz", ids=test_ids, labels=y, scores=scores)
            row = {
                "split": split.id, "n_test": len(y), "n_fraud": int(y.sum()),
                "test_ap": ap(y, scores), "test_pr_auc": pr_auc(y, scores),
                "test_kernel_key": test_key, "scores": str(score_path.relative_to(log.path)),
            }
            rows.append(row)
            log.table("results.csv", rows)
            log.record("test", row, f"[{split.id}] Test AP={row['test_ap']:.6f} PR-AUC={row['test_pr_auc']:.6f}")
        summary = {
            "splits": rows,
            "mean_test_ap": float(np.mean([row["test_ap"] for row in rows])),
            "mean_test_pr_auc": float(np.mean([row["test_pr_auc"] for row in rows])),
        }
        log.write("summary.json", summary)
    return log.path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--log-interval", type=float, default=120.0, metavar="SECONDS")
    args = parser.parse_args()
    print(run(args.config, args.log_interval))
