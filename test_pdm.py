import math
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pdm.config import CLASSES, FEATURE_NAMES, FS_HZ, WINDOW  # noqa: E402
from pdm.features import extract, extract_batch  # noqa: E402
from pdm.models import AnomalyDetector, make_tiny_forest  # noqa: E402
from pdm.rul import estimate_rul  # noqa: E402
from pdm.simulate import make_dataset, simulate_window  # noqa: E402

PROC = np.array([4.0, 230.0, 55.0, 2.0, 25.0], dtype=np.float32)


def sine(freq, amp=1.0):
    t = np.arange(WINDOW) / FS_HZ
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_simulator_shapes_and_determinism():
    for name in CLASSES:
        v, p = simulate_window(name, np.random.default_rng(1))
        v2, p2 = simulate_window(name, np.random.default_rng(1))
        assert v.shape == (WINDOW,) and np.isfinite(v).all()
        assert np.array_equal(v, v2) and p == p2
    with pytest.raises(ValueError):
        simulate_window("not_a_fault", np.random.default_rng(0))


def test_dry_run_signature():
    rng = np.random.default_rng(3)
    dry = [simulate_window("dry_run", rng)[1] for _ in range(50)]
    ok = [simulate_window("healthy", rng)[1] for _ in range(50)]
    assert max(d["flow_lpm"] for d in dry) < min(o["flow_lpm"] for o in ok)


def test_time_features_of_pure_sine():
    f = extract(sine(50.0, amp=2.0), PROC)
    feats = dict(zip(FEATURE_NAMES, f))
    assert feats["vib_rms"] == pytest.approx(2 / math.sqrt(2), rel=1e-2)
    assert feats["crest_factor"] == pytest.approx(math.sqrt(2), rel=1e-2)
    assert feats["kurtosis"] == pytest.approx(1.5, rel=1e-2)  # kurtosis of a sinusoid
    assert abs(feats["skewness"]) < 1e-2


def test_band_energy_lands_in_right_band():
    feats = dict(zip(FEATURE_NAMES, extract(sine(96.0), PROC)))  # 2x shaft speed
    bands = {k: v for k, v in feats.items() if k.startswith("band_")}
    assert max(bands, key=bands.get) == "band_2x"
    assert bands["band_2x"] == pytest.approx(math.log10(1.0), abs=0.05)  # amplitude 1 -> energy ~1


def test_anomaly_detector_flags_shifted_data():
    rng = np.random.default_rng(0)
    healthy = rng.normal(0, 1, (500, 4))
    det = AnomalyDetector().fit(healthy)
    assert det.predict(rng.normal(0, 1, (500, 4))).mean() < 0.03
    assert det.predict(rng.normal(4, 1, (200, 4))).mean() > 0.95


def test_classifier_learns_simulated_faults():
    vibs, procs, y = make_dataset(n_per_class=60, seed=5)
    X = extract_batch(vibs, procs)
    rf = make_tiny_forest().fit(X[::2], y[::2])
    assert (rf.predict(X[1::2]) == y[1::2]).mean() > 0.8


def test_rul_extrapolation_on_exact_exponential():
    days = np.arange(60)
    hi = 2.0 * np.exp(days / 10.0)
    hi_fail = 2.0 * np.exp(70 / 10.0)  # reaches failure level on day 70
    assert estimate_rul(hi, 50, hi_fail) == pytest.approx(20.0, abs=1e-6)
    assert estimate_rul(np.ones(30), 29, 10.0) == float("inf")  # flat trend -> no forecast


@pytest.mark.skipif(shutil.which("gcc") is None or shutil.which("make") is None,
                    reason="needs a C compiler")
def test_c_library_matches_python(tmp_path):
    """Export small models, compile the C library, and require identical predictions."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from pdm.export_c import write_config_header, write_model_header

    vibs, procs, y = make_dataset(n_per_class=40, seed=9)
    X = extract_batch(vibs, procs)
    rf = make_tiny_forest().fit(X, y)
    lr = make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)).fit(X, y)
    det = AnomalyDetector().fit(X[y == 0])

    lib = tmp_path / "lib" / "pdm"
    lib.mkdir(parents=True)
    for f in ["pdm.c", "pdm.h"]:
        shutil.copy(ROOT / "firmware" / "lib" / "pdm" / f, lib / f)
    write_config_header(lib / "pdm_config.h")
    write_model_header(rf, lr, det, lib / "pdm_model.h")
    ht = tmp_path / "host_test"
    ht.mkdir()
    for f in ["parity_test.c", "Makefile"]:
        shutil.copy(ROOT / "firmware" / "host_test" / f, ht / f)
    subprocess.run(["make", "-s", "-C", str(ht)], check=True)

    vec = tmp_path / "vec.bin"
    with open(vec, "wb") as fh:
        np.asarray([len(y)], dtype=np.int32).tofile(fh)
        for v, p in zip(vibs, procs):
            v.astype(np.float32).tofile(fh)
            p.astype(np.float32).tofile(fh)
    for binary, model in [("parity_test", lr), ("parity_test_forest", rf)]:
        out = tmp_path / f"{binary}.csv"
        subprocess.run([str(ht / binary), str(vec), str(out)], check=True, capture_output=True)
        c = np.loadtxt(out, delimiter=",")
        assert (c[:, 0].astype(int) == model.predict(X)).mean() >= 0.995
        np.testing.assert_allclose(c[:, 1], det.score(X), rtol=1e-3, atol=1e-3)
