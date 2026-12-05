"""18 — Revisions after Dec 4, 2026 comments.
(1) Spending vs continuous age: survey-weighted binned means on a log scale, by insurance type (private, Medicaid, Medicare,
    uninsured; Medicaid and Medicare NOT pooled) and by race.
(2) Results by age group (18-34, 35-49, 50-64, 65+): health-adjusted spending by race and by profile.
(3) Race separated from demographics: profiles are re-clustered WITHOUT race (age, sex, family, SES, access only);
    race enters the models as its own set of dummies, and gets its own domain in the R² decomposition.
(4) Joint Double ML with K-1 profile dummies (reference omitted), health as flexible controls:
        Y = sum_{k != ref} theta_k D_k [+ sum_r gamma_r Race_r] + g(health) + e,
    estimated on the full sample (not pairwise subsamples); 5-fold cross-fitting x 3 repeats; LASSO and random forest.
Outcome: log(1 + total $). Conditional associations, not causal effects. DML unweighted; OLS survey-weighted."""
import sys; sys.path.insert(0, "code"); import style; style.apply()
import itertools, numpy as np, pandas as pd, matplotlib, warnings; matplotlib.use("Agg"); warnings.filterwarnings("ignore")
import matplotlib.pyplot as plt, statsmodels.api as sm, statsmodels.formula.api as smf
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LassoCV
from sklearn.ensemble import RandomForestRegressor
from margins import adjusted_means

RS, TAB = 42, "output/tables/"
d = pd.read_csv("data/meps2022_adults.csv")
# ---- four insurance types from the raw file (hierarchy: uninsured > Medicare > Medicaid > private; Tricare/VA-only dropped from plots)
r = pd.read_stata("data/h243.dta", columns=["DUPERSID", "MCREV22", "MCDEV22", "INSCOV22"], convert_categoricals=False)
r["ins4"] = np.select([r.INSCOV22 == 3, r.MCREV22 == 1, r.MCDEV22 == 1, r.INSCOV22 == 1], ["Uninsured", "Medicare", "Medicaid", "Private"], "Other public")
d = d.merge(r[["DUPERSID", "ins4"]].rename(columns={"DUPERSID": "dupersid"}).astype({"dupersid": d.dupersid.dtype}), on="dupersid", how="left")
d["agegrp"] = pd.cut(d.age, [17, 34, 49, 64, 120], labels=["18-34", "35-49", "50-64", "65+"]).astype(str)
d["clu"] = d.strata * 100 + d.psu
AG = ["18-34", "35-49", "50-64", "65+"]
RACES = ["NH White", "NH Black", "Hispanic", "NH Asian"]
RC = {"NH White": style.NAVY, "NH Black": style.RUST, "Hispanic": style.TEAL, "NH Asian": style.GOLD}
print(d.groupby("ins4").weight.sum().div(d.weight.sum()).round(3))

# ======================= (1) spending vs continuous age, log scale =======================
d["abin"] = (d.age // 3) * 3 + 1
def binned(g):
    s = g.groupby("abin").apply(lambda x: pd.Series({"m": np.average(x.total_exp, weights=x.weight), "n": len(x)}))
    return s[s.n >= 40]
fig, axs = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
for ax, col, levels, cols, ttl in [
        (axs[0], "ins4", ["Private", "Medicaid", "Medicare", "Uninsured"], [style.NAVY, style.TEAL, style.PLUM, style.RUST], "By insurance type"),
        (axs[1], "race", RACES, [RC[x] for x in RACES], "By race/ethnicity")]:
    for lv, c in zip(levels, cols):
        s = binned(d[d[col] == lv]); ax.plot(s.index, s.m, "o-", color=c, ms=3.5, lw=1.4, label=lv)
    ax.set_yscale("log"); ax.set_xlabel("Age (3-year bins)"); ax.set_title(ttl); ax.legend(fontsize=8.5)
    ax.axvline(65, color="#999", lw=.8, ls="--")
axs[0].set_ylabel("Mean total spending, $ (log scale)")
axs[0].yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"${v/1000:g}k"))
fig.tight_layout(); style.save(fig, "rev_age_profiles", "Source: MEPS 2022, adults 18+, survey-weighted binned means (bins with n ≥ 40). "
                               "Insurance hierarchy: uninsured all year, any Medicare, any Medicaid (no Medicare), else private.")

# ======================= (3) profiles WITHOUT race =======================
num = ["age", "female", "educ_yrs", "fam_size", "married", "employed", "has_usual_source"]
cat = ["pov_cat", "insurance", "region"]
X = pd.concat([d[num].fillna(d[num].median()), pd.get_dummies(d[cat], prefix=cat, prefix_sep=": ", dtype=float)], axis=1)
Z = StandardScaler().fit_transform(X)
sil = {K: silhouette_score(Z, KMeans(K, n_init=20, random_state=RS).fit(Z).labels_, sample_size=6000, random_state=RS) for K in range(3, 9)}
print("silhouette", {k: round(v, 3) for k, v in sil.items()})
km = KMeans(5, n_init=20, random_state=RS).fit(Z)
NAMES = {0: "High-income, privately insured", 1: "Uninsured", 2: "Publicly insured, older & poor",
         3: "Low-income, mixed coverage", 4: "Middle-income, privately insured"}
d["profile"] = pd.Series(km.labels_).map(NAMES)
REF = "High-income, privately insured"
P = X.assign(w=d.weight, profile=d.profile)
prof = P.groupby("profile").apply(lambda g: g.drop(columns=["w", "profile"]).mul(g.w, axis=0).sum() / g.w.sum()).T
prof.loc["weighted share"] = d.groupby("profile").weight.sum() / d.weight.sum()
prof.loc["n"] = d.groupby("profile").size()
for rc in RACES: prof.loc[f"share {rc}"] = d.assign(x=(d.race == rc) * d.weight).groupby("profile").x.sum() / d.groupby("profile").weight.sum()
prof.round(3).to_csv(TAB + "rev_profiles_norace.csv"); print(prof.round(2))
pd.Series(sil, name="silhouette").to_csv(TAB + "rev_profiles_norace_silhouette.csv")

# ======================= (2) results by age group =======================
HC = "C(health_poor) + C(mental_poor) + diabetes + hypertension + heart_disease + asthma + arthritis + cancer + female"
am = adjusted_means(d, "total_exp", "race", HC, by="agegrp"); am.to_csv(TAB + "rev_race_by_agegroup_adj.csv", index=False)
raw = d.groupby(["agegrp", "race"]).apply(lambda g: np.average(g.total_exp, weights=g.weight)).rename("raw").reset_index()
fig, axs = plt.subplots(1, 4, figsize=(14, 4.2), sharey=True)
for ax, a in zip(axs, AG):
    s = am[(am.by == a) & am.level.isin(RACES)].set_index("level").loc[RACES]; rw = raw[raw.agegrp == a].set_index("race").loc[RACES]
    x = np.arange(4); ax.bar(x, s.adj_mean / 1000, color=[RC[k] for k in RACES], width=.65, yerr=1.96 * s.se / 1000, error_kw=dict(lw=.9, ecolor="#444"))
    ax.scatter(x, rw.raw / 1000, marker="D", color="black", s=18, zorder=3, label="Unadjusted")
    ax.set_xticks(x, ["White", "Black", "Hispanic", "Asian"], fontsize=8.5); ax.set_title(f"Ages {a}")
axs[0].set_ylabel("Mean total spending ($ thousands)"); axs[0].legend(fontsize=8)
fig.tight_layout(); style.save(fig, "rev_race_by_agegroup", "Source: MEPS 2022, adults 18+, survey-weighted. Bars: health- and sex-adjusted means (95% CI); diamonds: unadjusted means.")

PN = ["High-income, privately insured", "Middle-income, privately insured", "Low-income, mixed coverage", "Publicly insured, older & poor", "Uninsured"]
PS = ["High-inc.\nprivate", "Mid-inc.\nprivate", "Low-inc.\nmixed", "Public,\nolder/poor", "Uninsured"]
PC = [style.NAVY, style.TEAL, style.GOLD, style.PLUM, style.RUST]
pm = adjusted_means(d, "total_exp", "profile", HC, by="agegrp"); pm.to_csv(TAB + "rev_profile_by_agegroup_adj.csv", index=False)
cnt = d.groupby(["agegrp", "profile"]).size()
fig, axs = plt.subplots(1, 4, figsize=(15, 4.4), sharey=True)
for ax, a in zip(axs, AG):
    s = pm[pm.by == a].set_index("level").loc[PN]; ok = np.array([cnt.get((a, p), 0) >= 50 for p in PN]); x = np.arange(5)
    ax.bar(x[ok], s.adj_mean[ok] / 1000, color=np.array(PC)[ok], width=.65, yerr=1.96 * s.se[ok] / 1000, error_kw=dict(lw=.9, ecolor="#444"))
    ax.set_xticks(x, PS, fontsize=7.5); ax.set_title(f"Ages {a}")
axs[0].set_ylabel("Health-adjusted mean spending ($ thousands)")
fig.tight_layout(); style.save(fig, "rev_profile_by_agegroup", "Source: MEPS 2022, adults 18+, survey-weighted health- and sex-adjusted means (95% CI). Cells with n < 50 omitted.")

# ======================= R² decomposition with race as its own domain =======================
dd = d.dropna(subset=["health_poor", "mental_poor", "diabetes", "hypertension", "heart_disease", "asthma", "arthritis", "cancer",
                      "employed", "married", "has_usual_source", "educ_yrs"]).copy()
DOMS = {"Race/ethnicity": "C(race)", "Other demographics (age, sex, family, region)": "C(agegrp) + female + married + C(np.minimum(fam_size, 5)) + C(region)",
        "SES incl. access": "educ_yrs + C(pov_cat) + employed + C(ins4) + has_usual_source",
        "Health": "C(health_poor) + C(mental_poor) + diabetes + hypertension + heart_disease + asthma + arthritis + cancer"}
r2 = {}
for k in range(len(DOMS) + 1):
    for S in itertools.combinations(DOMS, k):
        r2[S] = 0 if not S else smf.wls("log_total_exp ~ " + " + ".join(DOMS[s] for s in S), dd, weights=dd.weight).fit().rsquared
from math import factorial
n = len(DOMS); sh = {}
for j in DOMS:
    others = [o for o in DOMS if o != j]; v = 0
    for k in range(n):
        for S in itertools.combinations(others, k):
            Sj = tuple(o for o in DOMS if o in S or o == j); v += factorial(k) * factorial(n - k - 1) / factorial(n) * (r2[Sj] - r2[S])
    sh[j] = v
lmg = pd.DataFrame({"r2": sh}); lmg["share"] = lmg.r2 / lmg.r2.sum(); lmg.round(4).to_csv(TAB + "rev_lmg_race_separate.csv"); print(lmg.round(3))

# ======================= (4) joint DML, K-1 profile dummies =======================
HEALTH = ["health_poor", "mental_poor", "diabetes", "hypertension", "heart_disease", "asthma", "arthritis", "cancer"]
e = d.dropna(subset=HEALTH).reset_index(drop=True)
PD = [p for p in PN if p != REF]; RD = ["NH Black", "Hispanic", "NH Asian", "NH Other/Multi"]
for p in PD: e[p] = (e.profile == p).astype(float)
for rc in RD: e[rc] = (e.race == rc).astype(float)
def learner(nm):
    if nm == "LASSO": return make_pipeline(StandardScaler(), LassoCV(cv=3, n_alphas=20, max_iter=3000, n_jobs=-1, random_state=RS))
    return RandomForestRegressor(200, max_depth=8, min_samples_leaf=20, max_features=.5, n_jobs=-1, random_state=RS)
def expand(H):
    H = H.copy(); b = list(H.columns)
    for c in ["health_poor", "mental_poor"]: H[c + "_sq"] = H[c] ** 2
    for i, a in enumerate(b):
        for c in b[i + 1:]: H[f"{a}*{c}"] = H[a] * H[c]
    return H
def dml_multi(sub, treat, nm, R=3):
    Y = sub.log_total_exp.values; T = sub[treat].values; H = (expand(sub[HEALTH]) if nm == "LASSO" else sub[HEALTH]).values; n = len(Y); TH, VV = [], []
    for rr in range(R):
        u, V = np.zeros(n), np.zeros_like(T)
        for tr, te in KFold(5, shuffle=True, random_state=RS + rr).split(H):
            u[te] = Y[te] - learner(nm).fit(H[tr], Y[tr]).predict(H[te])
            for j in range(T.shape[1]): V[te, j] = T[te, j] - learner(nm).fit(H[tr], T[tr, j]).predict(H[te])
        J = V.T @ V / n; th = np.linalg.solve(V.T @ V, V.T @ u); psi = V * (u - V @ th)[:, None]
        Ji = np.linalg.inv(J); TH.append(th); VV.append(Ji @ (psi.T @ psi / n) @ Ji / n)
    TH = np.array(TH); t = np.median(TH, axis=0); se = np.sqrt(np.median([np.diag(v) + (th - t) ** 2 for th, v in zip(TH, VV)], axis=0))
    return t, se
rows = []
HD = pd.get_dummies(e[HEALTH].astype({"health_poor": int, "mental_poor": int}), columns=["health_poor", "mental_poor"], drop_first=True, dtype=float)
for spec, treat in [("Profiles only", PD), ("Profiles + race", PD + RD)]:
    for meth in ["Raw", "OLS + health", "DML-LASSO", "DML-RF"]:
        if meth.startswith("DML"): t, se = dml_multi(e, treat, meth[4:])
        else:
            Xo = sm.add_constant(e[treat] if meth == "Raw" else pd.concat([e[treat], HD], axis=1))
            m = sm.WLS(e.log_total_exp, Xo, weights=e.weight).fit(cov_type="cluster", cov_kwds={"groups": e.clu}); t, se = m.params[treat].values, m.bse[treat].values
        for k, tk, sk in zip(treat, t, se): rows.append(dict(spec=spec, method=meth, term=k, theta=tk, se=sk))
        print(spec, meth, dict(zip(treat, np.round(t, 3))), flush=True)
# race gaps within each age group (profiles + race, health flexible; LASSO)
for a in AG:
    s = e[e.agegrp == a].reset_index(drop=True); pdk = [p for p in PD if s[p].sum() >= 50]
    t, se = dml_multi(s, pdk + RD, "LASSO")
    for k, tk, sk in zip(pdk + RD, t, se): rows.append(dict(spec=f"Age {a}", method="DML-LASSO", term=k, theta=tk, se=sk))
    print(a, dict(zip(RD, np.round(t[-4:], 3))), flush=True)
T = pd.DataFrame(rows); T["p"] = 2 * (1 - norm.cdf(abs(T.theta / T.se)))
T["pct"], T["lo"], T["hi"] = [100 * (np.exp(T.theta + z * T.se) - 1) for z in (0, -1.96, 1.96)]
T.round(4).to_csv(TAB + "rev_dml_joint.csv", index=False)

# ---- figure: joint DML
M = [("Raw", "o", "#9AA3AE"), ("OLS + health", "s", style.GOLD), ("DML-LASSO", "^", style.NAVY), ("DML-RF", "D", style.TEAL)]
fig, axs = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw=dict(width_ratios=[1, 1]))
for ax, terms, lab, ttl in [(axs[0], PD, [p.replace(", ", ",\n") for p in PD], "Profiles vs high-income privately insured"),
                            (axs[1], RD[:3], ["NH Black", "Hispanic", "NH Asian"], "Race vs NH White (same model)")]:
    yy = np.arange(len(terms))[::-1]
    for i, (m_, mk, c) in enumerate(M):
        s = T[(T.spec == "Profiles + race") & (T.method == m_)].set_index("term").loc[terms]
        ax.errorbar(s.pct, yy + (1.5 - i) * .16, xerr=[s.pct - s.lo, s.hi - s.pct], fmt=mk, color=c, ms=5.5, elinewidth=1.1, label=m_)
    ax.set_yticks(yy, lab, fontsize=8.5); ax.axvline(0, color="#555", lw=.8); ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.set_xlabel("% difference in total spending (95% CI)"); ax.set_title(ttl)
axs[1].legend(fontsize=8, loc="lower left")
fig.tight_layout(); style.save(fig, "rev_dml_joint", "Source: MEPS 2022, adults 18+. One model: 4 profile dummies + 4 race dummies, health flexible; DML 5-fold cross-fitting × 3 repeats (unweighted).")

# ---- figure: race gaps by age group (DML)
fig, ax = plt.subplots(figsize=(8, 4.3)); x = np.arange(4)
for i, rc in enumerate(["NH Black", "Hispanic", "NH Asian"]):
    s = T[(T.method == "DML-LASSO") & (T.term == rc) & T.spec.str.startswith("Age")].set_index("spec").loc[[f"Age {a}" for a in AG]]
    ax.errorbar(x + (i - 1) * .15, s.pct, yerr=[s.pct - s.lo, s.hi - s.pct], fmt="o-", color=RC[rc], ms=6, lw=1.2, label=rc)
ax.axhline(0, color="#555", lw=.8); ax.set_xticks(x, AG); ax.set_xlabel("Age group")
ax.set_ylabel("% gap vs NH White (95% CI)"); ax.legend(fontsize=8.5)
fig.tight_layout(); style.save(fig, "rev_race_gap_by_age_dml", "Source: MEPS 2022. DML-LASSO within each age group; profile dummies + race dummies, health flexible.")
print("Done.")
