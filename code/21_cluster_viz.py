"""21 — Visualize the 5 K-means profiles (built without race or health): PCA and t-SNE, colored by profile."""
import sys; sys.path.insert(0, "code"); import style; style.apply()
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
RS = 42
d = pd.read_csv("data/meps2022_adults.csv")
num = ["age", "female", "educ_yrs", "fam_size", "married", "employed", "has_usual_source"]; cat = ["pov_cat", "insurance", "region"]
X = pd.concat([d[num].fillna(d[num].median()), pd.get_dummies(d[cat], prefix=cat, prefix_sep=": ", dtype=float)], axis=1)
Z = StandardScaler().fit_transform(X)
lab = KMeans(5, n_init=20, random_state=RS).fit(Z).labels_
NAMES = {0: "High-income private", 4: "Middle-income private", 3: "Low-income mixed", 2: "Public, older & poor", 1: "Uninsured"}
COL = {"High-income private": style.NAVY, "Middle-income private": style.TEAL, "Low-income mixed": style.GOLD,
       "Public, older & poor": style.PLUM, "Uninsured": style.RUST}
prof = pd.Series(lab).map(NAMES).values
pca = PCA(2, random_state=RS).fit(Z); P = pca.transform(Z); ev = pca.explained_variance_ratio_ * 100
sub = np.random.default_rng(RS).choice(len(d), 5000, replace=False)
T = TSNE(2, perplexity=40, init="pca", random_state=RS).fit_transform(Z[sub])
fig, axs = plt.subplots(1, 2, figsize=(14, 6))
for ax, E_, p, ttl, xl, yl in [(axs[0], P[sub], prof[sub], "PCA", f"PC1 ({ev[0]:.0f}% of variance)", f"PC2 ({ev[1]:.0f}% of variance)"),
                               (axs[1], T, prof[sub], "t-SNE (clumps reflect discrete inputs such as region)", "t-SNE 1", "t-SNE 2")]:
    for n in NAMES.values():
        m = p == n; ax.scatter(E_[m, 0], E_[m, 1], s=5, alpha=.55, color=COL[n], linewidths=0, label=n)
        if ttl != "PCA": continue
        cx, cy = np.median(E_[m, 0]), np.median(E_[m, 1])
        ax.text(cx, cy, n, fontsize=9, fontweight="bold", ha="center", va="center", color="white",
                bbox=dict(boxstyle="round,pad=.25", fc=COL[n], ec="none", alpha=.92))
    ax.set_title(ttl); ax.set_xlabel(xl); ax.set_ylabel(yl); ax.grid(False)
axs[1].set_xticks([]); axs[1].set_yticks([])
h, l = axs[0].get_legend_handles_labels(); fig.legend(h, l, markerscale=5, fontsize=10, loc="upper center", ncol=5, bbox_to_anchor=(.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, .93)); style.save(fig, "rev_profiles_pca_tsne", "Source: MEPS 2022, adults 18+. K-means (K = 5) on age, sex, family, SES and access; race and health not used. Random subsample, n = 5,000.")
print("PC1 top loadings:", pd.Series(pca.components_[0], X.columns).abs().sort_values(ascending=False).head(5).round(2).to_dict())
