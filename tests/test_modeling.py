"""Run: pytest -q   (verifies load_latest fallback on pickle/sklearn version mismatch)"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lv import config as C  # noqa: E402
from lv import modeling as M  # noqa: E402


def test_load_latest_rebuilds_on_pickle_error(tmp_path, monkeypatch):
    pub = tmp_path / "public"
    models = tmp_path / "models"
    pub.mkdir()
    models.mkdir()
    monkeypatch.setattr(C, "PUBLIC", pub)
    monkeypatch.setattr(C, "MODELS", models)

    rng = np.random.default_rng(0)
    n = 20
    df = pd.DataFrame({
        "x": rng.uniform(590000, 610000, n),
        "y": rng.uniform(4550000, 4565000, n),
        "log_m2": rng.uniform(2.3, 3.8, n),
        "imar_tarla": rng.integers(0, 2, n),
        "unit_tl_m2": rng.uniform(1000, 8000, n),
    })
    df.to_csv(pub / "regression_dataset.csv", index=False)

    b = M.fit_bundle(df, "RandomForest", {"n_estimators": 10, "max_depth": 4}, feats=["log_m2", "imar_tarla", "x", "y"])
    M.save_bundle(b)

    monkeypatch.setattr(joblib, "load", lambda *_a, **_kw: (_ for _ in ()).throw(TypeError("Tree.__cinit__")))
    rebuilt = M.load_latest()
    assert rebuilt["name"] == "RandomForest"
    assert rebuilt["version"] == b["version"]
    assert rebuilt["trained_at"] == b["trained_at"]
    assert np.allclose(rebuilt["oof_pred_tl"], b["oof_pred_tl"])
