"""End-to-end pipeline: simulate -> features -> train -> evaluate -> export C -> verify C parity -> RUL.

    python run_pipeline.py            # full run (~1 min)
    python run_pipeline.py --quick    # smaller dataset, for CI
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, classification_report,  # noqa: E402
                             f1_score)
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from pdm.config import CLASSES, FEATURE_NAMES  # noqa: E402
from pdm.export_c import write_config_header, write_model_header  # noqa: E402
from pdm.features import extract_batch  # noqa: E402
from pdm.models import AnomalyDetector, forest_node_count, make_tiny_forest  # noqa: E402
from pdm.rul import run_demo  # noqa: E402
from pdm.simulate import make_dataset  # noqa: E402

RESULTS = ROOT / "results"
FW = ROOT / "firmware"


def main(quick: bool = False):
    RESULTS.mkdir(exist_ok=True)
    n_per_class = 150 if quick else 600
    t0 = time.time()
    vibs, procs, y = make_dataset(n_per_class=n_per_class)
    X = extract_batch(vibs, procs)
    idx_tr, idx_te = train_test_split(np.arange(len(y)), test_size=0.3, stratify=y, random_state=0)
    Xtr, Xte, ytr, yte = X[idx_tr], X[idx_te], y[idx_tr], y[idx_te]
    print(f"[data] {len(y)} windows, {X.shape[1]} features ({time.time() - t0:.1f}s)")

    # ---- model comparison -------------------------------------------------------------
    candidates = {
        "logistic_regression (deployed default)": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=3000, C=10.0)),
        "tiny_random_forest (deployed alt)": make_tiny_forest(),
        "random_forest_300": RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingClassifier(random_state=0),
    }
    comparison = {}
    for name, model in candidates.items():
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        comparison[name] = {"accuracy": round(accuracy_score(yte, pred), 4),
                            "macro_f1": round(f1_score(yte, pred, average="macro"), 4)}
        print(f"[model] {name:32s} acc={comparison[name]['accuracy']:.4f} "
              f"macroF1={comparison[name]['macro_f1']:.4f}")
    rf = candidates["tiny_random_forest (deployed alt)"]
    lr = candidates["logistic_regression (deployed default)"]
    comparison["tiny_random_forest (deployed alt)"]["nodes"] = forest_node_count(rf)
    comparison["random_forest_300"]["nodes"] = forest_node_count(candidates["random_forest_300"])
    pred_rf = rf.predict(Xte)
    pred_lr = lr.predict(Xte)
    report = classification_report(yte, pred_lr, target_names=CLASSES, output_dict=True)

    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(yte, pred_lr, display_labels=CLASSES,
                                            xticks_rotation=45, ax=ax, colorbar=False)
    ax.set_title("Deployed logistic-regression classifier - test set")
    fig.tight_layout()
    fig.savefig(RESULTS / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    order = np.argsort(rf.feature_importances_)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(np.array(FEATURE_NAMES)[order], rf.feature_importances_[order], color="#2a6f97")
    ax.set_xlabel("Gini importance (tiny random forest)")
    ax.set_title("Which signals drive the fault diagnosis")
    fig.tight_layout()
    fig.savefig(RESULTS / "feature_importance.png", dpi=130)
    plt.close(fig)

    # ---- anomaly detector -------------------------------------------------------------
    det = AnomalyDetector().fit(Xtr[ytr == 0])
    flags = det.predict(Xte)
    anomaly = {"false_alarm_rate_healthy": round(float(flags[yte == 0].mean()), 4)}
    for ci, cname in enumerate(CLASSES[1:], start=1):
        anomaly[f"detection_rate_{cname}"] = round(float(flags[yte == ci].mean()), 4)
    print(f"[anomaly] {anomaly}")

    # ---- export to C and verify -------------------------------------------------------
    write_config_header(FW / "lib" / "pdm" / "pdm_config.h")
    model_bytes = write_model_header(rf, lr, det, FW / "lib" / "pdm" / "pdm_model.h")
    vec_path = FW / "host_test" / "test_vectors.bin"
    with open(vec_path, "wb") as fh:
        np.asarray([len(idx_te)], dtype=np.int32).tofile(fh)
        for i in idx_te:
            vibs[i].astype(np.float32).tofile(fh)
            procs[i].astype(np.float32).tofile(fh)
    parity = {"flash_bytes": model_bytes}
    try:
        subprocess.run(["make", "-s", "-C", str(FW / "host_test")], check=True)
        out_csv = FW / "host_test" / "c_predictions.csv"
        for binary, py_pred in [("parity_test", pred_lr), ("parity_test_forest", pred_rf)]:
            proc = subprocess.run([str(FW / "host_test" / binary), str(vec_path), str(out_csv)],
                                  check=True, capture_output=True, text=True)
            print(f"[c:{binary}]", proc.stderr.strip())
            c = np.loadtxt(out_csv, delimiter=",")
            c_pred, c_dist, c_feat = c[:, 0].astype(int), c[:, 1], c[:, 2:]
            parity[binary] = {
                "prediction_agreement_with_python": round(float((c_pred == py_pred).mean()), 4),
                "c_accuracy": round(float((c_pred == yte).mean()), 4),
                "host_us_per_window": float(proc.stderr.split(",")[1].strip().split()[0]),
            }
        parity["max_rel_feature_error"] = float(
            np.max(np.abs(c_feat - Xte) / (np.abs(Xte) + 1e-6)))
        parity["max_health_distance_error"] = float(np.max(np.abs(c_dist - det.score(Xte))))
        vec_path.unlink()
        out_csv.unlink()
    except (subprocess.CalledProcessError, FileNotFoundError) as exc:
        parity["error"] = f"C build/run skipped: {exc}"
    print(f"[parity] {parity}")

    # ---- remaining useful life --------------------------------------------------------
    rul = run_demo(det)
    rows = rul["rows"]
    rul_summary = {"alarm_day": rul["alarm_day"], "failure_day": 75}
    if rows:
        finite = [r for r in rows if np.isfinite(r["pred_rul"])]
        rul_summary["mae_days"] = round(float(np.mean([abs(r["pred_rul"] - r["true_rul"])
                                                        for r in finite])), 2)
        rul_summary["lead_time_days"] = 75 - rul["alarm_day"]
    fig, axes = plt.subplots(2, 1, figsize=(8, 7), sharex=True)
    axes[0].semilogy(rul["hi"], marker=".", color="#2a6f97", label="daily health index")
    axes[0].axhline(det.threshold, color="orange", ls="--", label="alarm threshold")
    axes[0].axhline(rul["hi_fail"], color="red", ls="--", label="failure level")
    if rul["alarm_day"] is not None:
        axes[0].axvline(rul["alarm_day"], color="orange", alpha=0.4)
    axes[0].set_ylabel("Mahalanobis distance")
    axes[0].legend()
    axes[0].set_title("Bearing run-to-failure: health index and RUL forecast")
    if rows:
        axes[1].plot([r["day"] for r in rows], [r["true_rul"] for r in rows], "k-", label="true RUL")
        axes[1].plot([r["day"] for r in rows], [min(r["pred_rul"], 100) for r in rows], "o",
                     color="#c1121f", label="predicted RUL")
        axes[1].legend()
    axes[1].set_xlabel("day")
    axes[1].set_ylabel("days remaining")
    fig.tight_layout()
    fig.savefig(RESULTS / "rul_demo.png", dpi=130)
    plt.close(fig)
    print(f"[rul] {rul_summary}")

    metrics = {
        "dataset": {"windows": int(len(y)), "per_class": n_per_class, "test_windows": int(len(yte))},
        "model_comparison": comparison,
        "deployed_per_class_f1": {c: round(report[c]["f1-score"], 4) for c in CLASSES},
        "anomaly_detector": anomaly,
        "c_export": parity,
        "rul": rul_summary,
    }
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(f"[done] {time.time() - t0:.1f}s -> results/metrics.json")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    main(ap.parse_args().quick)
