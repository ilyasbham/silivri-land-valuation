"""Model training, spatial block cross-validation, tuning, bundles and prediction."""
import datetime as dt
import json
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
import xgboost as xgb
from scipy.stats import loguniform, randint, uniform
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, RandomizedSearchCV

from . import config as C
from . import features as F

MODEL_NAMES = ["RandomForest", "XGBoost", "LightGBM"]


def new_model(name, **params):
    if name == "RandomForest":
        base = dict(n_estimators=400, min_samples_leaf=2, max_features=0.6, n_jobs=1, random_state=C.SEED)
        base.update(params)
        return RandomForestRegressor(**base)
    if name == "XGBoost":
        base = dict(n_estimators=400, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                    tree_method="hist", n_jobs=1, random_state=C.SEED)
        base.update(params)
        return xgb.XGBRegressor(**base)
    if name == "LightGBM":
        import lightgbm as lgb

        base = dict(n_estimators=400, learning_rate=0.05, num_leaves=15, min_child_samples=10, subsample=0.8,
                    subsample_freq=1, colsample_bytree=0.8, n_jobs=1, random_state=C.SEED, verbose=-1)
        base.update(params)
        return lgb.LGBMRegressor(**base)
    raise ValueError(name)


PARAM_DIST = {
    "RandomForest": dict(n_estimators=randint(200, 600), max_depth=[None, 6, 10, 16],
                         min_samples_leaf=randint(1, 9), max_features=uniform(0.3, 0.7)),
    "XGBoost": dict(n_estimators=randint(150, 600), max_depth=randint(2, 7), learning_rate=loguniform(0.02, 0.2),
                    subsample=uniform(0.6, 0.4), colsample_bytree=uniform(0.5, 0.5),
                    min_child_weight=randint(1, 10), reg_lambda=loguniform(0.5, 20)),
    "LightGBM": dict(n_estimators=randint(150, 600), num_leaves=randint(4, 32), learning_rate=loguniform(0.02, 0.2),
                     min_child_samples=randint(5, 30), subsample=uniform(0.6, 0.4),
                     colsample_bytree=uniform(0.5, 0.5), reg_lambda=loguniform(0.5, 20)),
}


# ------------------------------------------------------------------ spatial CV
def spatial_groups(x, y, block_m=C.BLOCK_M):
    ix = np.floor(np.asarray(x) / block_m).astype(int)
    iy = np.floor(np.asarray(y) / block_m).astype(int)
    return ix * 100_000 + iy


def folds(groups, n_splits=C.N_FOLDS):
    n_splits = min(n_splits, len(np.unique(groups)))
    return list(GroupKFold(n_splits=n_splits).split(np.zeros(len(groups)), groups=groups))


def metrics(y_log, p_log):
    y, p = np.expm1(y_log), np.expm1(p_log)
    return dict(R2=r2_score(y, p), RMSE_TL_m2=float(np.sqrt(mean_squared_error(y, p))),
                MAE_TL_m2=mean_absolute_error(y, p), R2_log=r2_score(y_log, p_log),
                RMSE_log=float(np.sqrt(mean_squared_error(y_log, p_log))))


def cv_predict(name, params, X, y_log, fold_list):
    oof = np.zeros(len(y_log))
    for tr, te in fold_list:
        m = new_model(name, **params)
        m.fit(X.iloc[tr], y_log[tr])
        oof[te] = m.predict(X.iloc[te])
    return oof


def tune(name, X, y_log, groups, n_iter=25, n_splits=5):
    cv = folds(groups, n_splits)
    rs = RandomizedSearchCV(new_model(name), PARAM_DIST[name], n_iter=n_iter, cv=cv,
                            scoring="neg_root_mean_squared_error", random_state=C.SEED, n_jobs=-1, refit=False)
    rs.fit(X, y_log)
    return rs.best_params_


def nested_tuned_oof(name, X, y_log, groups, n_iter=15):
    """Outer spatial folds for honest evaluation; inner spatial folds for tuning on the training part only."""
    oof = np.zeros(len(y_log))
    for tr, te in folds(groups, C.N_FOLDS):
        p = tune(name, X.iloc[tr], y_log[tr], groups[tr], n_iter=n_iter, n_splits=3)
        m = new_model(name, **p)
        m.fit(X.iloc[tr], y_log[tr])
        oof[te] = m.predict(X.iloc[te])
    return oof


# ------------------------------------------------------------------ data helpers
def select_features(df):
    feats = []
    for c in C.FEATURE_CANDIDATES:
        if c in df.columns and df[c].notna().mean() >= 0.5 and df[c].nunique() > 1:
            feats.append(c)
    return feats


def prepare_xy(df, feats, medians=None):
    X = df[feats].astype(float).copy()
    medians = medians if medians is not None else X.median().to_dict()
    X = X.fillna(pd.Series(medians))
    y_log = np.log1p(df["unit_tl_m2"].values.astype(float))
    return X, y_log, medians


# ------------------------------------------------------------------ bundles
def next_version():
    existing = sorted(C.MODELS.glob("model_v*.joblib"))
    return len(existing) + 1


def fit_bundle(df, name, params, feats=None, n_splits=C.N_FOLDS, extra=None):
    """Train final model on df + report spatial-CV metrics + OOF predictions."""
    feats = feats or select_features(df)
    X, y_log, med = prepare_xy(df, feats)
    groups = spatial_groups(df["x"].values, df["y"].values)
    fl = folds(groups, n_splits)
    oof = cv_predict(name, params, X, y_log, fl)
    model = new_model(name, **params)
    model.fit(X, y_log)
    bundle = dict(model=model, name=name, params=params, features=feats, medians=med,
                  version=next_version(), trained_at=dt.datetime.now().isoformat(timespec="seconds"),
                  n_train=len(df), cv_metrics=metrics(y_log, oof), oof_pred_tl=np.expm1(oof))
    if extra:
        bundle.update(extra)
    return bundle


def save_bundle(b):
    C.MODELS.mkdir(exist_ok=True)
    path = C.MODELS / f"model_v{b['version']:03d}.joblib"
    joblib.dump(b, path)
    (C.MODELS / "latest.json").write_text(json.dumps(
        {"file": path.name, "version": b["version"], "trained_at": b["trained_at"], "name": b["name"],
         "n_train": b["n_train"], "cv_metrics": b["cv_metrics"], "params": b["params"],
         "features": b["features"], "sklearn_version": sklearn.__version__}, indent=2))
    return path


def _rebuild_from_metadata(info):
    df = pd.read_csv(C.PUBLIC / "regression_dataset.csv")
    params = info.get("params")
    if params is None:
        bp_path = C.OUTPUTS / "best_params.json"
        if bp_path.exists():
            params = json.loads(bp_path.read_text()).get(info["name"], {})
        else:
            params = {}
    b = fit_bundle(df, info["name"], params, feats=info.get("features"))
    b["version"] = info["version"]
    b["trained_at"] = info["trained_at"]
    return b


def load_latest():
    info = json.loads((C.MODELS / "latest.json").read_text())
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            return joblib.load(C.MODELS / info["file"])
    except (InconsistentVersionWarning, TypeError, ValueError, AttributeError, ModuleNotFoundError, OSError):
        return _rebuild_from_metadata(info)


def predict_matrix(b, Xdf):
    X = Xdf.reindex(columns=b["features"]).astype(float)
    X = X.fillna(pd.Series(b["medians"]))
    return np.expm1(b["model"].predict(X))


def predict_points(b, x, y, m2, imar_class):
    m2 = np.broadcast_to(np.asarray(m2, float), np.shape(x)).copy()
    cls = pd.Series(np.broadcast_to(np.asarray(imar_class, dtype=object), np.shape(x)))
    return predict_matrix(b, F.feature_matrix(x, y, m2, cls))


def fair_label(asking_per_m2, predicted, tol=C.FAIR_TOLERANCE):
    r = asking_per_m2 / predicted
    return np.where(r < 1 - tol, "underpriced", np.where(r > 1 + tol, "overpriced", "fair"))
