"""Score a prepared union with frozen models, then report prevalence metrics from saved scores."""

import argparse
import csv
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import warnings

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import roc_auc_score
import yaml

from classical import ap, autoencoder, mahalanobis, pca_reconstruction
from classical.evaluation import precision_at_k, summarise
from experiments import run_test
from experiments.prepare_test_data import ASSETS, FEATURES, ROOT, SPLITS, checksum, load_verified_union
from experiments.run import code
from utils.cache import Cache, key
from utils.logs import Log, versions


QUANTUM = {"s6": "Trainable IQP projected kernel (S6)", "ry-rzz": "RY-RZZ projected kernel"}
CLASSICAL = {
    "mahalanobis": ("Mahalanobis C30", "mahalanobis.json"),
    "pca": ("PCA reconstruction C30", "pca_recon.json"),
    "autoencoder": ("Autoencoder C30", "autoencoder.json"),
}
MODEL_NAMES = QUANTUM | {name: label for name, (label, _) in CLASSICAL.items()}
METRICS = ("ap", "roc_auc", "ap_lift", "normalized_ap", "precision_at_k")


def training_projection(split, cfg, cache_dir, cache_key, log):
    if not cache_dir.is_dir():
        cached = None
    else:
        cached = Cache(cache_dir).get(cache_key)
    if cached is None:
        log.record("training_projection", {"split": split.id, "source": "training rows"},
                   f"[{split.id}] Archived projection unavailable; projecting the original training rows")
        return None

    arrays, metadata = cached
    with np.load(split.data, allow_pickle=False) as dataset:
        inputs = {
            "train": dataset["X_train"], "val": dataset["X_val"],
            "train_ids": dataset["row_id_train"], "val_ids": dataset["row_id_val"],
            "features": dataset["feature_names"],
        }
    identity = metadata["identity"]
    projection = arrays["ref"]
    if (identity["split"] != split.id or identity["config"] != cfg.quantum.model_dump(mode="json")
            or key(identity, inputs) != cache_key
            or projection.shape != (len(inputs["train"]), len(cfg.quantum.kernel.observables))
            or not np.isrealobj(projection) or not np.isfinite(projection).all()):
        raise ValueError(f"{split.id}: archived training projection does not match the frozen model")
    log.record("training_projection", {"split": split.id, "source": str(cache_dir), "key": cache_key})
    return projection


def load_estimator(loader, path, *args):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            return loader(path, *args)
    except InconsistentVersionWarning as exc:
        raise RuntimeError(f"{path}: run with scikit-learn {exc.original_sklearn_version} "
                           f"(installed: {exc.current_sklearn_version})") from exc


def training_kernel_keys(path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = json.load(file)["splits"] if path.suffix == ".json" else csv.DictReader(file)
        keys = {row["split"]: row["kernel_key"] for row in rows}
    return keys


def score_quantum(settings, root, paths, log, runtime, cache_dir):
    config_path = (root / settings["frozen_config"]).resolve()
    cfg = run_test.Config.model_validate(yaml.safe_load(config_path.read_text(encoding="utf-8")))
    cache_keys = training_kernel_keys(root / settings["training_results"])
    if {split.id for split in cfg.splits} != set(SPLITS) or set(cache_keys) != set(SPLITS):
        raise ValueError("The frozen quantum configuration and validation results must cover all three splits")
    train_cache = (root / settings["training_cache"]).resolve()
    test_cache = Cache(cache_dir)
    for original in cfg.splits:
        model_path = (config_path.parent / original.model).resolve()
        split = original.model_copy(update={"model": str(model_path), "data": str(paths[original.id])})
        reference = load_estimator(run_test.load_reference, split, cfg, config_path.parent)
        projection = training_projection(split, cfg, train_cache, cache_keys[split.id], log)
        scores, labels, ids, kernel_key = run_test.score_split(
            split, cfg, config_path.parent, test_cache, log, runtime, reference, projection
        )
        yield split.id, ids, labels, scores[None, :], {
            "artifact": str(model_path), "sha256": checksum(model_path), "reference": split.reference,
            "test_kernel_key": kernel_key, "training_projection_key": cache_keys[split.id] if projection is not None else None,
        }


def load_classical(model, artifact, params):
    width = len(FEATURES)
    if model == "autoencoder":
        return autoencoder.load(artifact, width, params["bottleneck"], params["hidden"]), autoencoder.score
    fitted = load_estimator(joblib.load, artifact)
    if model == "mahalanobis":
        mean, precision = np.asarray(fitted["mean"]), np.asarray(fitted["precision"])
        if (mean.shape != (width,) or precision.shape != (width, width)
                or not np.isrealobj(mean) or not np.isrealobj(precision)
                or not np.isfinite(mean).all() or not np.isfinite(precision).all()
                or fitted.get("shrinkage", params["shrinkage"]) != params["shrinkage"]):
            raise ValueError(f"{artifact}: expected a finite C30 mean and precision matrix for the selected shrinkage")
        return {"mean": mean, "precision": precision}, mahalanobis.score
    if isinstance(fitted, dict):
        fitted = fitted["model"]
    if (not isinstance(fitted, PCA) or getattr(fitted, "n_features_in_", None) != width
            or fitted.n_components_ != params["n_components"]):
        raise ValueError(f"{artifact}: expected the fitted C30 PCA for this split's selected component count")
    return fitted, pca_reconstruction.score


def score_classical(model, artifact_root, paths):
    selection_path = ASSETS / "classical-selection" / CLASSICAL[model][1]
    selection = json.loads(selection_path.read_text(encoding="utf-8"))
    seeds = selection["seeds"]
    # Resolve every prerequisite before scoring the first split.
    artifacts = {}
    for split in SPLITS:
        directory = artifact_root / model / split
        files = ([directory / f"seed_{seed}.pt" for seed in seeds]
                 if model == "autoencoder" else [directory / "model.joblib"])
        missing = [str(path) for path in files if not path.is_file()]
        if missing:
            raise FileNotFoundError("Original fitted checkpoints are required: " + ", ".join(missing))
        artifacts[split] = files

    for i, split in enumerate(SPLITS):
        params = selection["splits"][str(i)]["params"]
        with np.load(paths[split], allow_pickle=False) as file:
            features, ids, labels = file["X_test"], file["row_id_test"], file["y_test"]
        scores = []
        for artifact in artifacts[split]:
            fitted, score = load_classical(model, artifact, params)
            scores.append(score(fitted, features))
        yield split, ids, labels, np.stack(scores), {
            "artifacts": {str(path): checksum(path) for path in artifacts[split]},
            "selection_sha256": checksum(selection_path), "seeds": seeds, "selected_parameters": params,
        }


def validate_scores(scores, ids, labels, union, model):
    seed_count = 5 if model == "autoencoder" else 1
    if (not np.array_equal(ids, union.row_id) or not np.array_equal(labels, union.Class)
            or scores.shape != (seed_count, len(union))
            or not np.isrealobj(scores) or not np.isfinite(scores).all()):
        raise ValueError(f"{model}: unexpected seed count, invalid scores, or mismatched union IDs or labels")


def score_model(model, cfg, root, dataset, output, artifacts, log_interval):
    dataset_id, manifests, paths = dataset
    runtime = {"versions": versions(), "code": code()}
    if model == "autoencoder":
        try:
            runtime["versions"]["torch"] = version("torch")
        except PackageNotFoundError:
            runtime["versions"]["torch"] = None
    log = Log.create(output / "scores" / dataset_id / model, log_interval)
    run = {"dataset_id": dataset_id, "model": model, "splits": {}, **runtime}
    with log.stage(f"Scoring the prevalence union with {MODEL_NAMES[model]}"):
        scored = (score_quantum(cfg[model], root, paths, log, runtime, output / "kernel-cache" / model)
                  if model in QUANTUM else score_classical(model, artifacts, paths))
        for split, ids, labels, scores, provenance in scored:
            validate_scores(scores, ids, labels, manifests["union"], model)
            path = log.arrays(f"{split}.npz", ids=ids, labels=labels, scores=scores)
            run["splits"][split] = {"scores_sha256": checksum(path), **provenance}
            log.record("union_scores", {"split": split, "transactions": len(ids)}, f"[{split}] Saved union scores")
    log.write("scores.json", run)
    (log.path / "complete").touch()
    return log.path


def read_scores(output, dataset_id, union):
    scores = {}
    sources = {}
    for model in MODEL_NAMES:
        directory = output / "scores" / dataset_id / model
        complete = sorted(directory.glob("*/complete"), key=lambda path: (path.stat().st_mtime_ns, path.parent.name))
        if not complete:
            raise FileNotFoundError(f"No completed union scores for {MODEL_NAMES[model]} under {directory}")
        source = complete[-1].parent
        info = json.loads((source / "scores.json").read_text(encoding="utf-8"))
        if info["dataset_id"] != dataset_id or info["model"] != model or set(info["splits"]) != set(SPLITS):
            raise ValueError(f"{source}: incorrect dataset, model, or split coverage")
        sources[model] = str(source)
        for split in SPLITS:
            path = source / f"{split}.npz"
            if checksum(path) != info["splits"][split]["scores_sha256"]:
                raise ValueError(f"{path}: saved score checksum differs from the completed run")
            with np.load(path, allow_pickle=False) as file:
                values = file["scores"]
                validate_scores(values, file["ids"], file["labels"], union, model)
            scores[model, split] = values
    return scores, sources


def condition_metrics(labels, seed_scores):
    k = int(labels.sum())
    prevalence = k / len(labels)
    average_precision = float(np.mean([ap(labels, scores) for scores in seed_scores]))
    return {
        "ap": average_precision,
        "roc_auc": float(np.mean([roc_auc_score(labels, scores) for scores in seed_scores])),
        "ap_lift": average_precision / prevalence,
        "normalized_ap": (average_precision - prevalence) / (1 - prevalence),
        "precision_at_k": float(np.mean([precision_at_k(labels, scores, k) for scores in seed_scores])),
    }


def aggregate(rows, metrics):
    summary = {}
    for metric in metrics:
        mean, sd = summarise([row[metric] for row in rows])
        summary.update({f"mean_{metric}": mean, f"sd_{metric}": sd})
    return summary


def report_tables(manifests, scores):
    instances, summaries, comparisons, paired_summaries = [], [], [], []
    union_index = {row_id: i for i, row_id in enumerate(manifests["union"].row_id)}
    for condition in ("T10", "T15", "T20"):
        manifest = manifests[condition]
        columns = [union_index[row_id] for row_id in manifest.row_id]
        labels = manifest.Class.to_numpy()
        fraud = int(labels.sum())
        metadata = {"condition": condition, "prevalence": fraud / len(labels), "test_size": len(labels), "fraud_count": fraud}
        rows = {}
        for model, label in MODEL_NAMES.items():
            for split in SPLITS:
                seed_scores = scores[model, split][:, columns]
                rows[model, split] = condition_metrics(labels, seed_scores)
                instances.append({**metadata, "model": label, "split": split,
                                  "n_seeds": len(seed_scores), **rows[model, split]})
            summaries.append({**metadata, "model": label,
                              **aggregate([rows[model, split] for split in SPLITS], METRICS)})
        for quantum in QUANTUM:
            for classical in CLASSICAL:
                pair = {**metadata, "quantum": MODEL_NAMES[quantum], "classical": MODEL_NAMES[classical]}
                deltas = []
                for split in SPLITS:
                    delta = {f"delta_{metric}": rows[quantum, split][metric] - rows[classical, split][metric]
                             for metric in METRICS}
                    deltas.append(delta)
                    comparisons.append({**pair, "split": split, **delta})
                paired_summaries.append({**pair, **aggregate(deltas, deltas[0])})
    return instances, summaries, comparisons, paired_summaries


def plot_summary(summaries, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(12, 7), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(2, 3).ravel()
    labels = ("Average precision", "ROC-AUC", "AP lift", "Normalized AP", "Precision@K")
    for ax, metric, title in zip(axes[:5], METRICS, labels, strict=True):
        for model in MODEL_NAMES.values():
            rows = [row for row in summaries if row["model"] == model]
            ax.errorbar([100 * row["prevalence"] for row in rows], [row[f"mean_{metric}"] for row in rows],
                        yerr=[row[f"sd_{metric}"] for row in rows], marker="o", capsize=3, label=model)
        ax.set(title=title, xlabel="Test fraud prevalence (%)", xticks=[10, 15, 20])
        ax.grid(alpha=0.25)
    axes[5].axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[5].legend(handles, labels, loc="center", frameon=False)
    figure.savefig(path, dpi=200)


def report(dataset, output):
    dataset_id, manifests, _ = dataset
    scores, sources = read_scores(output, dataset_id, manifests["union"])
    instances, summaries, pairs, paired_summaries = report_tables(manifests, scores)
    log = Log.create(output / "reports")
    log.table("per_instance.csv", instances)
    log.table("summary.csv", summaries)
    log.table("paired_per_split.csv", pairs)
    log.table("paired_summary.csv", paired_summaries)
    plot_summary(summaries, log.path / "comparison.png")
    log.write("summary.json", {"dataset_id": dataset_id, "score_runs": sources,
                               "model_condition_evaluations": len(instances), "summary": summaries})
    return log.path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "test" / "prevalence" / "frozen.yaml")
    parser.add_argument("--data", type=Path, help="Override the prepared data directory")
    subcommands = parser.add_subparsers(dest="command", required=True)
    score_parser = subcommands.add_parser("score", help="Score one frozen model across all three training splits")
    score_parser.add_argument("model", choices=MODEL_NAMES)
    score_parser.add_argument("--classical-artifacts", type=Path)
    score_parser.add_argument("--log-interval", type=float, default=120.0)
    subcommands.add_parser("report", help="Report the latest completed score run per model for this dataset")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    root = args.config.resolve().parent
    dataset = load_verified_union((args.data or root / cfg["data"]).resolve())
    output = (root / cfg["output"]).resolve()
    if args.command == "score":
        artifacts = (args.classical_artifacts or root / cfg["classical_artifacts"]).resolve()
        print(score_model(args.model, cfg, root, dataset, output, artifacts, args.log_interval))
    else:
        print(report(dataset, output))
