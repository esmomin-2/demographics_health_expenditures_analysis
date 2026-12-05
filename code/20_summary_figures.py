"""20 — Simple summary figures: (a) three key findings, (b) demographics table (overall and by K-means profile)."""
import sys; sys.path.insert(0, "code"); import style; style.apply()
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, shutil

# ---------- (a) three key findings
d = pd.read_csv("data/meps2022_adults.csv")
d["ag"] = pd.cut(d.age, [17, 34, 49, 64, 120], labels=["18–34", "35–49", "50–64", "65+"])
raw = d.groupby("ag", observed=True).apply(lambda g: np.average(g.total_exp, weights=g.weight)) / 1000
adj = pd.read_csv("output/tables/t1b_health_adjusted_means_by_group.csv").query("variable == 'age_grp'").set_index("group").total_exp / 1000
ins = pd.read_csv("output/tables/t1b_health_adjusted_means_by_group.csv").query("variable == 'insurance'").set_index("group").total_exp / 1000
dml = pd.read_csv("output/tables/rev_dml_joint.csv").query("spec == 'Profiles + race' and method == 'DML-RF'").set_index("term").pct

fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
ax = axs[0]; x = np.arange(4); w = .38
ax.bar(x - w/2, raw.values, w, color="#B8BEC8", label="Unadjusted"); ax.bar(x + w/2, adj.values, w, color=style.NAVY, label="Same health")
ax.set_xticks(x, raw.index); ax.set_ylabel("Mean spending ($ thousands)"); ax.legend(fontsize=9, loc="upper left")
ax.set_title("1. Age differences are mostly health\n65+ spend 3× more raw, 1.2× at the same health", fontsize=11)
ax = axs[1]; r = ["NH Black", "Hispanic", "NH Asian"]; v = dml.loc[r].values
ax.barh(["Black", "Hispanic", "Asian"][::-1], v[::-1], color=style.RUST, height=.55)
for i, val in enumerate(v[::-1]): ax.text(val - 2, i, f"{val:.0f}%", va="center", ha="right", fontsize=10, fontweight="bold")
ax.set_xlim(-90, 0); ax.axvline(0, color="#555", lw=.8); ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
ax.set_xlabel("% gap vs White adults (same health, income, coverage)")
ax.set_title("2. Race gaps persist\nat the same health, income and coverage", fontsize=11)
ax = axs[2]; lv = ["Any private", "Public only", "Uninsured"]
b = ax.bar(["Private", "Public", "Uninsured"], ins.loc[lv].values, color=[style.NAVY, style.TEAL, style.RUST], width=.6)
for rect, val in zip(b, ins.loc[lv].values): ax.text(rect.get_x() + rect.get_width()/2, val + .15, f"${val:.1f}k", ha="center", fontsize=10, fontweight="bold")
ax.set_ylabel("Mean spending at same health ($ thousands)")
ax.set_title("3. Insurance matters most\nuninsured spend less than half, even at equal health", fontsize=11)
fig.tight_layout(w_pad=3)
style.save(fig, "f9_key_findings", "Source: MEPS 2022, adults 18+, survey-weighted. Race gaps from Double ML (random forest) in typical spending.")
shutil.copy("output/figures/f9_key_findings.png", "output/main_figures/figure_15_key_findings.png")

# ---------- (b) demographics table figure
T = pd.read_csv("output/tables/demographics_table.csv", index_col=0)
keep = ["Weighted share of adults (%)", "N (unweighted)", "Age, mean (years)", "Age 65+ (%)", "Female (%)", "NH White (%)", "NH Black (%)",
        "Hispanic (%)", "NH Asian (%)", "Education, mean (years)", "Employed (%)", "Income < 200% FPL (%)", "Private insurance (%)",
        "Uninsured (%)", "Usual source of care (%)", "Fair/poor health (%)", "Mean total spending ($)"]
T = T.loc[keep]
def fmt(r, v):
    if "($)" in r: return f"${v:,.0f}"
    if r.startswith("N "): return f"{v:,.0f}"
    if "(%)" in r: return f"{v:.0f}%"
    return f"{v:.1f}"
cells = [[fmt(r, v) for v in T.loc[r]] for r in T.index]
rows = [r.replace(" (%)", "").replace("Weighted share of adults", "Share of adults").replace("Mean total spending ($)", "Mean spending") for r in T.index]
cols = ["All adults", "High-income\nprivate", "Middle-income\nprivate", "Low-income\nmixed", "Public,\nolder & poor", "Uninsured"]
fig, ax = plt.subplots(figsize=(11, 6.4)); ax.axis("off")
tb = ax.table(cellText=cells, rowLabels=rows, colLabels=cols, loc="center", cellLoc="center", rowLoc="left")
tb.auto_set_font_size(False); tb.set_fontsize(9.5); tb.scale(1, 1.32)
for (i, j), c in tb.get_celld().items():
    c.set_edgecolor("white"); c.set_linewidth(1.2)
    if i == 0: c.set_facecolor(style.NAVY); c.get_text().set_color("white"); c.get_text().set_fontweight("bold"); c.set_height(c.get_height() * 1.9)
    elif i % 2 == 0: c.set_facecolor("#F1F3F7")
    else: c.set_facecolor("white")
    if j == 0 and i > 0: c.get_text().set_fontweight("bold")
    if i == len(rows): c.get_text().set_fontweight("bold")
ax.set_title("Who is in each K-means profile", loc="left", fontsize=12)
fig.tight_layout(); style.save(fig, "demographics_table", "Source: MEPS 2022, adults 18+, survey-weighted except N. Profiles built without race or health.")
