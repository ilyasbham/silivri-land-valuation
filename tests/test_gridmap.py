import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lv import gridmap as G  # noqa: E402


def test_predict_grid_sets_model_features_and_applies_overrides(monkeypatch):
    grid = pd.DataFrame({"x": [10.0, 20.0], "y": [30.0, 40.0]})
    captured = {}

    def predict_matrix(bundle, features):
        captured["bundle"] = bundle
        captured["features"] = features
        return features["x"].to_numpy()

    monkeypatch.setattr(G.M, "predict_matrix", predict_matrix)
    bundle = object()

    predictions = G.predict_grid(
        bundle, grid, imar_class="tarla", m2=2500, overrides={"viirs_ntl": 8}
    )

    features = captured["features"]
    assert captured["bundle"] is bundle
    assert np.allclose(features["log_m2"], np.log10(2500))
    assert features["imar_tarla"].tolist() == [1, 1]
    assert features["imar_konut"].tolist() == [0, 0]
    assert features["viirs_ntl"].tolist() == [8, 8]
    assert np.array_equal(predictions, [10.0, 20.0])
    assert "log_m2" not in grid.columns
