"""Build prevalence test arrays with the original frozen ULB preprocessing."""

import argparse
from hashlib import file_digest, sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "data" / "prevalence"
SPLITS = ("split_0", "split_1", "split_2")
CONDITIONS = {"T10": (90, 10), "T15": (85, 15), "T20": (80, 20), "union": (90, 20)}
FEATURES = ["Time", *(f"V{i}" for i in range(1, 29)), "Amount"]
RAW_MD5 = "dc31d6eb183be31c3ada5ab12115bdd2"
REPLACED = {"X_test", "X_test_angles", "row_id_test", "y_test"}


def checksum(path, algorithm="sha256"):
    with path.open("rb") as stream:
        return file_digest(stream, algorithm).hexdigest()


def read_manifests():
    manifests = {}
    for name, (legitimate, fraud) in CONDITIONS.items():
        path = ASSETS / "manifests" / f"{name}.csv"
        rows = pd.read_csv(path, dtype={"row_id": np.int64, "Class": np.int64})
        if list(rows) != ["row_id", "Class"] or not rows.row_id.is_unique:
            raise ValueError(f"{path}: expected a unique row_id and binary Class for each transaction")
        if not rows.row_id.between(0, 284806).all() or rows.Class.value_counts().to_dict() != {0: legitimate, 1: fraud}:
            raise ValueError(f"{path}: invalid row IDs or class counts")
        manifests[name] = rows
    ids = {
        label: {name: set(rows.loc[rows.Class == label, "row_id"]) for name, rows in manifests.items()}
        for label in (0, 1)
    }
    if not (ids[0]["T20"] < ids[0]["T15"] < ids[0]["T10"] == ids[0]["union"]
            and ids[1]["T10"] < ids[1]["T15"] < ids[1]["T20"] == ids[1]["union"]):
        raise ValueError("The test sets do not have the expected nested design and union")
    return manifests


def original_split(split):
    return ROOT / "data" / split / f"{split}.npz"


def prepare_split(raw, split, original, manifests):
    source = ASSETS / "preprocessing" / f"preproc_{split.replace('_', '')}_kall.json"
    frozen = json.loads(source.read_text(encoding="utf-8"))
    settings = frozen["config"]
    if (settings["feature_cols"] != FEATURES or list(original["feature_names"]) != FEATURES
            or not settings["log_amount"] or settings["drop_time"] or settings["n_components"] is not None):
        raise ValueError(f"{split}: incompatible feature order or preprocessing")
    mean = np.asarray(frozen["scaler_mean"], dtype=float)
    scale = np.asarray(frozen["scaler_scale"], dtype=float)
    if (mean.shape != (len(FEATURES),) or scale.shape != mean.shape
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or (scale <= 0).any()):
        raise ValueError(f"{split}: invalid frozen scaler")

    def standardize(row_ids):
        values = raw.iloc[row_ids][FEATURES].to_numpy(dtype=float, copy=True)
        values[:, -1] = np.log1p(values[:, -1])
        values = (values - mean) / scale
        if not np.isfinite(values).all():
            raise ValueError(f"{split}: nonfinite standardized features")
        return values

    minimum = original["X_train"].min(axis=0)
    span = original["X_train"].max(axis=0) - minimum
    span = np.where(span == 0, 1.0, span)

    def angles(values):
        return np.clip((values - minimum) / span * np.pi, 0, np.pi)

    for part in ("train", "val", "test"):
        row_ids = original[f"row_id_{part}"]
        observed = standardize(row_ids)
        if not np.array_equal(raw.iloc[row_ids].Class, original[f"y_{part}"]):
            raise ValueError(f"{split}/{part}: original labels differ from the raw source")
        for actual, key in ((observed, f"X_{part}"), (angles(observed), f"X_{part}_angles")):
            saved = original[key]
            if actual.shape != saved.shape or not np.allclose(actual, saved, rtol=1e-7, atol=1e-8):
                raise ValueError(f"{split}/{part}: raw row order or preprocessing does not reproduce {key}")

    union_ids = manifests["union"].row_id.to_numpy()
    union_values = standardize(union_ids)
    union_angles = angles(union_values)
    positions = pd.Index(union_ids)
    for condition, rows in manifests.items():
        indices = positions.get_indexer(rows.row_id)
        yield condition, {
            **original,
            "X_test": union_values[indices].astype(original["X_test"].dtype, copy=False),
            "X_test_angles": union_angles[indices].astype(original["X_test_angles"].dtype, copy=False),
            "row_id_test": rows.row_id.to_numpy(dtype=original["row_id_test"].dtype),
            "y_test": rows.Class.to_numpy(dtype=original["y_test"].dtype),
        }


def prepare(raw_path, out, allow_reencoded_source=False):
    if out.exists():
        raise FileExistsError(f"{out} already exists. Choose a new output directory.")
    raw_md5 = checksum(raw_path, "md5")
    if raw_md5 != RAW_MD5 and not allow_reencoded_source:
        raise ValueError("Raw CSV checksum differs from the original. Supply the original CSV or explicitly allow a verified re-encoding.")
    raw = pd.read_csv(raw_path)
    if list(raw) != [*FEATURES, "Class"] or len(raw) != 284807:
        raise ValueError("Unexpected ULB schema or row count")
    if raw.Class.value_counts().to_dict() != {0: 284315, 1: 492}:
        raise ValueError("Unexpected ULB labels or class counts")

    manifests = read_manifests()
    selected = manifests["union"]
    selected_ids = selected.row_id.to_numpy()
    if not np.array_equal(raw.iloc[selected_ids].Class, selected.Class):
        raise ValueError("Raw labels for candidate IDs differ from the manifest")

    prior_ids = set()
    batches = {}
    for split in SPLITS:
        with np.load(original_split(split), allow_pickle=False) as data:
            original = {key: data[key] for key in data.files}
        for part in ("train", "val", "test"):
            prior_ids.update(original[f"row_id_{part}"].tolist())
        batches[split] = dict(prepare_split(raw, split, original, manifests))
    if prior_ids.intersection(selected_ids):
        raise ValueError("The union overlaps the original training, validation, or test transactions")
    prior = pd.MultiIndex.from_frame(raw.iloc[sorted(prior_ids)])
    new = pd.MultiIndex.from_frame(raw.iloc[selected_ids])
    if not new.is_unique or new.isin(prior).any():
        raise ValueError("Candidate rows duplicate earlier or other candidate transaction contents")

    out.mkdir(parents=True)
    outputs = {}
    for split, conditions in batches.items():
        for condition, arrays in conditions.items():
            relative = f"{condition}/{split}/{split}.npz"
            path = out / relative
            path.parent.mkdir(parents=True)
            np.savez_compressed(path, **arrays)
            outputs[relative] = checksum(path)
    report = {
        "raw_md5": raw_md5,
        "original_raw_md5_matches": raw_md5 == RAW_MD5,
        "original_unique_ids": len(prior_ids),
        "overlap": 0,
        "original_arrays_verified": True,
        "manifests": {name: checksum(ASSETS / "manifests" / f"{name}.csv") for name in CONDITIONS},
        "preprocessing": {path.name: checksum(path) for path in sorted((ASSETS / "preprocessing").glob("*.json"))},
        "conditions": {name: {"test_size": sum(counts), "fraud_count": counts[1]}
                       for name, counts in CONDITIONS.items()},
        "outputs": outputs,
    }
    (out / "verification.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return out


def load_verified_union(directory):
    """Validate the prepared union against this checkout before scoring or reporting."""
    verification = (directory / "verification.json").read_bytes()
    report = json.loads(verification)
    manifests = read_manifests()
    union = manifests["union"]
    if any(report["manifests"][name] != checksum(ASSETS / "manifests" / f"{name}.csv") for name in CONDITIONS):
        raise ValueError("Prepared data refers to different prevalence manifests")
    for split in SPLITS:
        name = f"preproc_{split.replace('_', '')}_kall.json"
        if report["preprocessing"][name] != checksum(ASSETS / "preprocessing" / name):
            raise ValueError(f"Prepared data refers to different frozen preprocessing for {split}")
    paths = {}
    for split in SPLITS:
        relative = f"union/{split}/{split}.npz"
        path = directory / relative
        if checksum(path) != report["outputs"][relative]:
            raise ValueError(f"{path}: checksum differs from dataset preparation")
        with np.load(path, allow_pickle=False) as derived, np.load(original_split(split), allow_pickle=False) as original:
            if set(derived.files) != set(original.files):
                raise ValueError(f"{path}: input keys differ from the original split")
            for name in set(original.files) - REPLACED:
                if original[name].dtype != derived[name].dtype or not np.array_equal(original[name], derived[name]):
                    raise ValueError(f"{path}: original array {name} changed")
            if (list(derived["feature_names"]) != FEATURES
                    or not np.array_equal(derived["row_id_test"], union.row_id)
                    or not np.array_equal(derived["y_test"], union.Class)):
                raise ValueError(f"{path}: feature order, test IDs, or labels differ")
            for name in ("X_test", "X_test_angles"):
                values = derived[name]
                if values.shape != (len(union), len(FEATURES)) or not np.isfinite(values).all():
                    raise ValueError(f"{path}: invalid {name}")
        paths[split] = path
    return sha256(verification).hexdigest(), manifests, paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", required=True, type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "runs" / "prevalence" / "data")
    parser.add_argument("--allow-reencoded-source", action="store_true",
                        help="Require all original rows and manifest labels to match even if CSV bytes differ")
    args = parser.parse_args()
    print(prepare(args.raw, args.out, args.allow_reencoded_source))
