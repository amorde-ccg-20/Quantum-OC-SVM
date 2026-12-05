"""Reproduce the saved feature ablations from their selected configurations."""

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

import baselines
import evaluation as ev


ARTIFACTS = Path(__file__).resolve().parent / "results" / "feature-ablation"
PARTITIONS = ("train", "val", "test")


def load_features(split, source):
    path = ARTIFACTS / source["file"]
    if sha256(path.read_bytes()).hexdigest() != source["sha256"]:
        raise ValueError(f"Feature checksum mismatch for split {split.index}")
    with np.load(path, allow_pickle=False) as data:
        names = data["features"]
        if names.shape != (120,):
            raise ValueError(f"Expected 120 columns in {path}")
        for part in PARTITIONS:
            classical = getattr(split, f"X_{part}")
            expected_ids = getattr(split, f"row_id_{part}")
            if (data[part].shape != (len(classical), 120)
                    or not np.array_equal(data[f"{part}_ids"], expected_ids)
                    or not np.array_equal(data[part][:, :30], classical)):
                raise ValueError(f"{path}: {part} rows do not match the submission split")
        return {part: data[part] for part in PARTITIONS}, names.tolist()


def reproduce(output):
    recipe_path = ARTIFACTS / "configs" / "reproduction.json"
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    splits = ev.load_all_splits()
    by_split = {split.index: load_features(split, recipe["inputs"][str(split.index)]) for split in splits}
    output.mkdir(parents=True, exist_ok=False)
    scores_dir = output / "scores"
    for case in recipe["experiments"]:
        spec = baselines.SPECS[case["model"]]
        width = case["n_features"]
        for split in splits:
            arrays, names = by_split[split.index]
            feature_split = replace(split, X_train=arrays["train"][:, -width:],
                                    X_val=arrays["val"][:, -width:], X_test=arrays["test"][:, -width:],
                                    feature_names=names[-width:])
            params = case["splits"][str(split.index)]
            val, test, fit_seconds, score_seconds = baselines.final_scores(spec, feature_split, params)
            ev.save_scores(case["key"], split.index, val, test, val_row_id=split.row_id_val,
                           test_row_id=split.row_id_test, fit_seconds=fit_seconds,
                           score_seconds=score_seconds, config=params, scores_dir=scores_dir)
    return scores_dir


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="new directory for reproduced scores")
    print(reproduce(parser.parse_args().output))
