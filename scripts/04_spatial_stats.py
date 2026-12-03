"""Step 4: Global Moran's I and LISA map of log unit price."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from esda.moran import Moran, Moran_Local
from libpysal.weights import KNN

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lv import config as C  # noqa: E402

df = pd.read_csv(C.PUBLIC / "regression_dataset.csv")
C.OUTPUTS.mkdir(exist_ok=True)
y = np.log(df["unit_tl_m2"].values)
coords = df[["x", "y"]].values
res = {}
for k in (5, 8, 12):
    w = KNN.from_array(coords, k=k)
    w.transform = "r"
    mi = Moran(y, w, permutations=999)
    res[k] = dict(k=k, I=mi.I, expected_I=mi.EI, z_sim=mi.z_sim, p_sim=mi.p_sim)
pd.DataFrame(res.values()).to_csv(C.OUTPUTS / "morans_i.csv", index=False)
print(pd.DataFrame(res.values()).round(4).to_string(index=False))

w = KNN.from_array(coords, k=8)
w.transform = "r"
lisa = Moran_Local(y, w, permutations=999, seed=C.SEED)
sig = lisa.p_sim < 0.05
labels = np.array(["Not significant", "High-High", "Low-High", "Low-Low", "High-Low"])
df["lisa_cluster"] = labels[np.where(sig, lisa.q, 0)]
df["lisa_I"], df["lisa_p"] = lisa.Is, lisa.p_sim
df[["pid", "lisa_cluster", "lisa_I", "lisa_p"]].to_csv(C.OUTPUTS / "lisa_clusters.csv", index=False)
print(df.lisa_cluster.value_counts().to_string())

colors = {"High-High": "#d7191c", "Low-Low": "#2c7bb6", "Low-High": "#abd9e9", "High-Low": "#fdae61", "Not significant": "#d9d9d9"}
fig, ax = plt.subplots(1, 2, figsize=(14, 6))
sc = ax[0].scatter(df.x / 1000, df.y / 1000, c=y, s=14, cmap="viridis")
plt.colorbar(sc, ax=ax[0], label="ln(TL/m²)")
ax[0].set_title("Land value (ln TL/m²)")
for lab, c in colors.items():
    m = df.lisa_cluster == lab
    ax[1].scatter(df.x[m] / 1000, df.y[m] / 1000, c=c, s=18 if lab != "Not significant" else 8, label=f"{lab} ({m.sum()})")
ax[1].legend(fontsize=8)
ax[1].set_title("LISA clusters (k=8, p<0.05, 999 perms)")
for a in ax:
    a.set_xlabel("Easting (km, UTM35N)"); a.set_ylabel("Northing (km)"); a.set_aspect("equal")
plt.tight_layout()
plt.savefig(C.OUTPUTS / "lisa_map.png", dpi=150)
print("saved outputs/lisa_map.png")
