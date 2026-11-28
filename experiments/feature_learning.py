"""Label-informed SPSA for shared or repetition-specific projected IQP weights."""
from typing import Literal
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, PositiveInt, model_validator
from classical import SVM, ap, pr_auc


class LearningCfg(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)
    optimizer: Literal["spsa"]
    objective: Literal["mean_val_ap"]
    iterations: PositiveInt
    learning_rate: PositiveFloat
    perturbation: PositiveFloat
    bounds: tuple[PositiveFloat, PositiveFloat]
    seed: int = Field(ge=0)

    @model_validator(mode="after")
    def check(self):
        lo, hi = self.bounds
        if hi - lo <= 2 * self.perturbation:
            raise ValueError("weight bounds must be wider than twice the initial perturbation")
        return self


def initial_weights(qcfg):
    options = qcfg.map.options
    f=np.asarray(options["feature_weights"],dtype=float)
    e=np.asarray(options["interaction_weights"],dtype=float)
    return np.concatenate((f.ravel(),e.ravel()))


def validate_plan(cfg, kernels, svms):
    if cfg.feature_learning is None:
        return
    if cfg.source != "quantum" or len(kernels) != 1 or len(svms) != 1:
        raise ValueError("feature_learning requires exactly one initial quantum and one SVM configuration")
    q = kernels[0]
    if (q.kernel.kind != "projected" or q.map.kind != "angle"
        or q.map.options.get("axes") != ["z"]
        or q.map.options.get("hadamard") is not True
        or q.map.options.get("gate") != "rzz"
        or "feature_weights" not in q.map.options
        or "interaction_weights" not in q.map.options
        or q.backend.kind != "aer" or q.backend.method != "matrix_product_state"
        or q.backend.options.get("device", "CPU") != "CPU"
        or q.backend.mode != "exact" or q.backend.noisy):
        raise ValueError("this learning mode requires a weighted, projected IQP map on exact noiseless CPU MPS")
    w = initial_weights(q)
    lo, hi = cfg.feature_learning.bounds
    if np.any(w < lo) or np.any(w > hi):
        raise ValueError("initial weights must lie inside feature_learning.bounds")


def weighted_config(base, weights):
    raw = base.model_dump()
    options=raw["map"]["options"]
    f=np.asarray(options["feature_weights"],dtype=float)
    e=np.asarray(options["interaction_weights"],dtype=float)
    weights=np.asarray(weights,dtype=float)
    if weights.shape!=(f.size+e.size,) or not np.isfinite(weights).all():
        raise ValueError("optimizer weight vector has wrong length or nonfinite values")
    options["feature_weights"]=weights[:f.size].reshape(f.shape).tolist()
    options["interaction_weights"]=weights[f.size:].reshape(e.shape).tolist()
    return type(base).model_validate(raw)


def learn_candidates(cfg, root, cache, log, stamp, base, param, pair_fn):
    """Evaluate baseline, SPSA probes and final iterate, using train/val only.

    All evaluated configurations are returned in evaluation order so the existing
    runner applies its usual mean-validation-AP selection and frozen test logic.
    The second pass uses cached train/validation matrices.
    """
    setting = cfg.feature_learning
    rng = np.random.default_rng(setting.seed)
    lo, hi = setting.bounds
    theta = initial_weights(base)
    candidates, history, seen = [], [], {}

    def evaluate(w, iteration, role):
        w = np.asarray(w, dtype=float)
        key = tuple(w.tolist())
        if key in seen:
            return seen[key]
        qcfg = weighted_config(base, w)
        split_rows = []
        for split in cfg.splits:
            name, arrays, _, _, y = pair_fn(split, cfg, qcfg, root, cache, log, stamp)
            svm = SVM(param).fit(arrays["train"])
            if svm.stats["fit_status"] != 0:
                raise RuntimeError(f"SPSA candidate OC-SVM did not converge on {split.id}")
            scores = svm.score(arrays["val"])
            split_rows.append({"split": split.id, "kernel_key": name,
                               "val_ap": ap(y, scores), "val_pr_auc": pr_auc(y, scores)})
        mean_ap = float(np.mean([r["val_ap"] for r in split_rows]))
        index = len(candidates)
        row = {"candidate": index, "iteration": iteration, "role": role,
               "feature_weights": qcfg.map.options["feature_weights"],
               "interaction_weights": qcfg.map.options["interaction_weights"],
               "mean_val_ap": mean_ap, "splits": split_rows}
        candidates.append(qcfg)
        history.append(row)
        seen[key] = mean_ap
        log.write("feature_learning/history.json", history)
        log.record("feature_learning_candidate", row,
                   f"SPSA {role} | candidate={index} iteration={iteration} | mean AP={mean_ap:.6f}")
        return mean_ap

    evaluate(theta, 0, "initial")
    for k in range(setting.iterations):
        a = setting.learning_rate / (k + 1)**0.602
        c = setting.perturbation / (k + 1)**0.101
        # Move the probe center inside the bounds, preserving a symmetric pair.
        center = np.clip(theta, lo + c, hi - c)
        delta = rng.choice([-1.0, 1.0], size=len(theta))
        f_plus = evaluate(center + c * delta, k + 1, "plus")
        f_minus = evaluate(center - c * delta, k + 1, "minus")
        grad = (f_plus - f_minus) * delta / (2 * c)
        theta = np.clip(center + a * grad, lo, hi)
        log.record("feature_learning_update", {"iteration": k + 1,
                   "learning_rate": a, "perturbation": c, "plus_ap": f_plus,
                   "minus_ap": f_minus, "theta": theta.tolist()})
    evaluate(theta, setting.iterations, "final_iterate")
    log.write("feature_learning/summary.json", {
        "optimizer": setting.model_dump(mode="json"),
        "n_weights": len(theta), "evaluated_candidates": len(candidates),
        "feature_weight_shape": list(np.asarray(base.map.options["feature_weights"]).shape),
        "interaction_weight_shape": list(np.asarray(base.map.options["interaction_weights"]).shape),
        "weight_order": "feature weights row-major, then interaction weights row-major",
        "initial_mean_val_ap": history[0]["mean_val_ap"],
        "best_candidate": max(history, key=lambda r: r["mean_val_ap"])["candidate"],
        "selection_rule": "maximum mean validation AP among all evaluated configurations, including initial; first wins ties",
    })
    return candidates
