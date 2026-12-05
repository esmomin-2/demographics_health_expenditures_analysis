"""19 — Survey-weighted demographics table: full sample and each K-means profile (K = 5, built without race or health)."""
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
d = pd.read_csv("data/meps2022_adults.csv")
num = ["age", "female", "educ_yrs", "fam_size", "married", "employed", "has_usual_source"]; cat = ["pov_cat", "insurance", "region"]
X = pd.concat([d[num].fillna(d[num].median()), pd.get_dummies(d[cat], prefix=cat, prefix_sep=": ", dtype=float)], axis=1)
lab = KMeans(5, n_init=20, random_state=42).fit(StandardScaler().fit_transform(X)).labels_
NAMES = {0: "High-income private", 4: "Middle-income private", 3: "Low-income mixed", 2: "Public, older & poor", 1: "Uninsured"}
d["profile"] = pd.Series(lab).map(NAMES)
d["poor_near"] = d.pov_cat.isin(["Poor (<100% FPL)", "Near poor", "Low income"]).astype(float)
ROWS = [("Weighted share of adults (%)", None), ("N (unweighted)", None), ("Age, mean (years)", "age"), ("Age 65+ (%)", d.age >= 65),
        ("Female (%)", "female"), ("NH White (%)", d.race == "NH White"), ("NH Black (%)", d.race == "NH Black"), ("Hispanic (%)", d.race == "Hispanic"),
        ("NH Asian (%)", d.race == "NH Asian"), ("Married (%)", "married"), ("Education, mean (years)", "educ_yrs"), ("Employed (%)", "employed"),
        ("Income < 200% FPL (%)", "poor_near"), ("Private insurance (%)", d.insurance == "Any private"), ("Public only (%)", d.insurance == "Public only"),
        ("Uninsured (%)", d.insurance == "Uninsured"), ("Usual source of care (%)", "has_usual_source"), ("Fair/poor health (%)", d.health_poor >= 4),
        ("Chronic conditions, mean", "n_chronic"), ("Mean total spending ($)", "total_exp")]
def col(g):
    out = {}
    for name, v in ROWS:
        if name.startswith("Weighted"): out[name] = 100 * g.weight.sum() / d.weight.sum(); continue
        if name.startswith("N "): out[name] = len(g); continue
        x = g[v] if isinstance(v, str) else v[g.index].astype(float)
        ok = x.notna(); m = np.average(x[ok], weights=g.weight[ok]); out[name] = m * (100 if "(%)" in name else 1)
    return pd.Series(out)
T = pd.concat({"All adults": col(d), **{p: col(d[d.profile == p]) for p in NAMES.values()}}, axis=1)
T.round(1).to_csv("output/tables/demographics_table.csv"); print(T.round(1).to_string())
