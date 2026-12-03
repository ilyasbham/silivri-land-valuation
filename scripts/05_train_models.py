"""Step 5: train RF / XGBoost / LightGBM with spatial block CV, tune, compare, SHAP, save best bundle.
Usage: python scripts/05_train_models.py [--iter 15]
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lv import config as C  # noqa: E402
from lv import modeling as M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--iter", type=int, default=15, help="random-search iterations per model")
args = ap.parse_args()

df = pd.read_csv(C.PUBLIC / "regression_dataset.csv")
feats = M.select_features(df)
print(f"{len(df)} rows, {len(feats)} features:", feats)
X, y_log, med = M.prepare_xy(df, feats)
groups = M.spatial_groups(df.x.values, df.y.values)
print("spatial blocks:", len(np.unique(groups)))
fl = M.folds(groups)

rows, best_params, oofs = [], {}, {}
for name in M.MODEL_NAMES:
    # 1) default parameters, spatial block CV
    oof_d = M.cv_predict(name, {}, X, y_log, fl)
    rows.append(dict(model=name, setting="default", **M.metrics(y_log, oof_d)))
    # 2) tuned: nested spatial CV (tuning only on training blocks of each outer fold)
    oof_t = M.nested_tuned_oof(name, X, y_log, groups, n_iter=args.iter)
    rows.append(dict(model=name, setting="tuned (nested spatial CV)", **M.metrics(y_log, oof_t)))
    best_params[name] = M.tune(name, X, y_log, groups, n_iter=max(args.iter, 25), n_splits=5)
    oofs[name] = oof_t
    print(name, "default RMSE %.0f R2 %.3f | tuned RMSE %.0f R2 %.3f" % (
        rows[-2]["RMSE_TL_m2"], rows[-2]["R2"], rows[-1]["RMSE_TL_m2"], rows[-1]["R2"]))

# baseline: predict the global median per imar class (to show the models add value)
base = df.groupby("imar_class").unit_tl_m2.transform("median").values
rows.append(dict(model="Baseline (median by imar class)", setting="-", **M.metrics(y_log, np.log1p(base))))

cmp = pd.DataFrame(rows).round(3)
C.OUTPUTS.mkdir(exist_ok=True)
cmp.to_csv(C.OUTPUTS / "model_comparison.csv", index=False)
(C.OUTPUTS / "model_comparison.md").write_text(cmp.to_markdown(index=False))
(C.OUTPUTS / "best_params.json").write_text(json.dumps(best_params, indent=1, default=float))
print(cmp.to_string(index=False))

# best model = lowest RMSE in log space among tuned (robust to the few very expensive parcels)
tuned = cmp[cmp.setting.str.startswith("tuned")]
best = tuned.sort_values("RMSE_log").iloc[0]["model"]
print("BEST:", best)
params = {k: (int(v) if isinstance(v, (np.integer,)) else float(v) if isinstance(v, (np.floating,)) else v)
          for k, v in best_params[best].items()}
bundle = M.fit_bundle(df, best, params, feats=feats)
path = M.save_bundle(bundle)
print("saved", path)

# scored listings (out-of-fold predictions -> honest fair-price labels)
scored = df[["pid", "x", "y", "latitude", "longitude", "imar_durumu", "imar_class", "m2", "fiyat_tl", "unit_tl_m2"]].copy()
scored["pred_oof"] = bundle["oof_pred_tl"]
scored["ratio"] = scored.unit_tl_m2 / scored.pred_oof
scored["label"] = M.fair_label(scored.unit_tl_m2.values, scored.pred_oof.values)
scored.to_csv(C.OUTPUTS / "listings_scored.csv", index=False)

# SHAP
expl = shap.TreeExplainer(bundle["model"])
sv = expl.shap_values(X)
imp = pd.DataFrame({"feature": feats, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False)
imp.to_csv(C.OUTPUTS / "shap_importance.csv", index=False)
plt.figure()
shap.summary_plot(sv, X, show=False, max_display=20)
plt.tight_layout(); plt.savefig(C.OUTPUTS / "shap_summary.png", dpi=150, bbox_inches="tight"); plt.close()
plt.figure()
shap.summary_plot(sv, X, plot_type="bar", show=False, max_display=20)
plt.tight_layout(); plt.savefig(C.OUTPUTS / "shap_bar.png", dpi=150, bbox_inches="tight"); plt.close()
print(imp.head(10).to_string(index=False))
