"""
Stats plan #4 - How effective is complete resection?
Pediatric cervicofacial NTM (REDCap raw export)

Run: python 06_complete_excision_effectiveness.py
Outputs -> folder "06_complete_excision_effectiveness" next to this script.

Definitions
 Cohort : >=1 interventions instance with int_type = 4 AND followup = 1
 Success : txfail = 0 on all complete-excision instance(s) AND persistent_disease = 0
 Sensitivity: FIRST complete-excision instance only
 time_res : months from presentation to last known disease identification
 comp___* : recorded at last follow-up; not attributable to the excision specifically

NEW (figs 6-9) - severity measures
 lesion_dim1   : max US lesion_dim1 (im_type=1) with im_dt on/before first complete excision
 n_locations   : distinct lymph___* levels checked across all Physical Exam instances (pre-surgery by form design)
 skin/fistula  : any of symptoms___4, symptoms___6, lymph_appear___6/7/8, im_us___5, im_ct___5, exc_skin=1
"""
import os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta, fisher_exact, mannwhitneyu

# ===================== SETTINGS =====================
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "IncidenceGeographicD_DATA_2026-12-06_1834.csv")
EXCLUDE_NONE_OF_ABOVE = True
OUTDIR = os.path.join(HERE, "06_complete_excision_effectiveness")
os.makedirs(OUTDIR, exist_ok=True)
# ====================================================

COMP = {"comp___1": "Medication side effects", "comp___2": "Fistula",
        "comp___3": "Unsatisfactory scarring", "comp___4": "Facial nerve weakness",
        "comp___5": "Frey's syndrome", "any_comp": "Any complication"}

out_lines = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s); out_lines.append(s)

def cp_ci(k, n, a=0.05):
    if n == 0: return (np.nan, np.nan)
    lo = 0.0 if k == 0 else beta.ppf(a/2, k, n-k+1)
    hi = 1.0 if k == n else beta.ppf(1-a/2, k+1, n-k)
    return lo*100, hi*100

def fmt(k, n):
    if n == 0: return "0/0"
    lo, hi = cp_ci(k, n)
    return f"{k}/{n} ({k/n*100:.1f}%; 95% CI {lo:.1f}-{hi:.1f})"

def med_iqr(x):
    x = pd.Series(x).dropna()
    if not len(x): return "n=0"
    return (f"n={len(x)}, median {x.median():.1f} mo (IQR {x.quantile(.25):.1f}-{x.quantile(.75):.1f}), "
            f"range {x.min():.1f}-{x.max():.1f}")

num = lambda s: pd.to_numeric(s, errors="coerce")

# ---------- load ----------
d = pd.read_csv(DATA, low_memory=False)
d["record_id"] = d["record_id"].astype(str)
base = d[d["redcap_repeat_instrument"].isna()].drop_duplicates("record_id").copy()
p(f"Records (non-repeating rows): {len(base)}")
if EXCLUDE_NONE_OF_ABOVE:
    inc = [c for c in base if c.startswith("inclusion_criteria___") and c != "inclusion_criteria___10"]
    only_none = num(base["inclusion_criteria___10"]).eq(1) & base[inc].apply(num).fillna(0).sum(1).eq(0)
    p(f"Excluded 'None of the above' only: {int(only_none.sum())}")
    base = base[~only_none]

# ---------- complete-excision instances ----------
iv = d[d["redcap_repeat_instrument"].eq("interventionsmanagement")].copy()
iv["int_type"] = num(iv["int_type"]); iv["txfail"] = num(iv["txfail"])
iv["int_dt_parsed"] = pd.to_datetime(iv["int_dt"], errors="coerce")
exc = iv[iv["int_type"].eq(4)].copy()

def all_excision_txfail(s):
    if (s == 1).any(): return 1.0
    if s.notna().all(): return 0.0
    return np.nan

g = exc.groupby("record_id")
pt = pd.DataFrame({"n_excision_instances": g.size(),
                   "txfail_all_excisions": g["txfail"].apply(all_excision_txfail)})
first_exc = (exc.sort_values(["record_id", "int_dt_parsed", "redcap_repeat_instance"], na_position="last")
             .drop_duplicates("record_id").set_index("record_id"))
pt["txfail_first_excision"] = first_exc["txfail"]
pt["first_excision_date"] = first_exc["int_dt_parsed"]

# ---------- cohort ----------
b = base.merge(pt, left_on="record_id", right_index=True, how="inner")
n_exc_any = len(b)
b["followup"] = num(b["followup"])
cohort = b[b["followup"].eq(1)].copy()
cohort["persistent_disease"] = num(cohort["persistent_disease"])
cohort["time_res"] = num(cohort["time_res"])
for v in list(COMP)[:-1]:
    cohort[v] = num(cohort[v])
cohort["any_comp"] = (cohort[list(COMP)[:-1]].fillna(0).sum(1) > 0).astype(int)

def success_col(txcol):
    tx, pdz = cohort[txcol], cohort["persistent_disease"]
    out = pd.Series(np.nan, index=cohort.index)
    out[(tx == 1) | (pdz == 1)] = 0
    out[(tx == 0) & (pdz == 0)] = 1
    out[tx.isna()] = np.nan
    return out

cohort["success_primary"] = success_col("txfail_all_excisions")
cohort["success_first_exc"] = success_col("txfail_first_excision")

p("\n=== COHORT ===")
flow = pd.DataFrame([
    {"Step": "Eligible patients", "n": len(base)},
    {"Step": "Had >=1 complete excision (int_type=4)", "n": n_exc_any},
    {"Step": " ...and followup = 1 (analysis cohort)", "n": len(cohort)},
    {"Step": " Excluded: txfail missing on excision instance(s)", "n": int(cohort["txfail_all_excisions"].isna().sum())},
    {"Step": " Excluded: txfail present but persistent_disease missing",
     "n": int((cohort["txfail_all_excisions"].eq(0) & cohort["persistent_disease"].isna()).sum())},
    {"Step": "Analyzable for success (primary)", "n": int(cohort["success_primary"].notna().sum())},
])
p(flow.to_string(index=False))
p(f"Patients with >1 complete-excision instance: {int((cohort['n_excision_instances'] > 1).sum())}")

# ---------- treatment success ----------
p("\n=== TREATMENT SUCCESS AFTER COMPLETE EXCISION (exact Clopper-Pearson 95% CI) ===")
rows = []
for col, lbl in [("success_primary", "Primary: all complete-excision instances"),
                 ("success_first_exc", "Sensitivity: first complete excision only")]:
    s = cohort[col].dropna(); k, n = int(s.sum()), len(s); lo, hi = cp_ci(k, n)
    rows.append({"Definition": lbl, "Success n": k, "N analyzable": n,
                 "% success": round(k/n*100, 1) if n else np.nan,
                 "95% CI low": round(lo, 1), "95% CI high": round(hi, 1),
                 "n (%; 95% CI)": fmt(k, n), "Not analyzable": int(cohort[col].isna().sum())})
succ = pd.DataFrame(rows); p(succ.to_string(index=False))

ns = cohort[cohort["success_primary"].eq(0)]
reasons = pd.DataFrame([
    {"Reason": "txfail = 1 only", "n": int((ns["txfail_all_excisions"].eq(1) & ~ns["persistent_disease"].eq(1)).sum())},
    {"Reason": "persistent_disease = 1 only", "n": int((~ns["txfail_all_excisions"].eq(1) & ns["persistent_disease"].eq(1)).sum())},
    {"Reason": "Both", "n": int((ns["txfail_all_excisions"].eq(1) & ns["persistent_disease"].eq(1)).sum())},
])
p("\nReasons for non-success (primary):"); p(reasons.to_string(index=False))

# ---------- time_res ----------
p("\n=== DURATION OF DISEASE (time_res, months) ===")
an = cohort[cohort["success_primary"].notna()]
tr_tab = pd.DataFrame([
    {"Group": "Analysis cohort (followup=1)", "Summary": med_iqr(cohort["time_res"])},
    {"Group": "Analyzable for success", "Summary": med_iqr(an["time_res"])},
    {"Group": "Success", "Summary": med_iqr(an.loc[an["success_primary"].eq(1), "time_res"])},
    {"Group": "Not success", "Summary": med_iqr(an.loc[an["success_primary"].eq(0), "time_res"])},
])
x1 = an.loc[an["success_primary"].eq(1), "time_res"].dropna()
x0 = an.loc[an["success_primary"].eq(0), "time_res"].dropna()
p_mw = mannwhitneyu(x1, x0).pvalue if len(x1) and len(x0) else np.nan
tr_tab.loc[len(tr_tab)] = {"Group": "Success vs not success (Mann-Whitney U)",
                           "Summary": f"p={p_mw:.4f}" if pd.notna(p_mw) else "not testable"}
p(tr_tab.to_string(index=False))

# ---------- complications ----------
p("\n=== COMPLICATIONS IN COMPLETE-EXCISION COHORT (followup=1) ===")
N = len(cohort); rows = []
for v, lbl in COMP.items():
    k = int(cohort[v].eq(1).sum()); lo, hi = cp_ci(k, N)
    rows.append({"Complication": lbl, "n": k, "N": N, "%": round(k/N*100, 1) if N else np.nan,
                 "95% CI low": round(lo, 1), "95% CI high": round(hi, 1), "n (%; 95% CI)": fmt(k, N)})
comp_tab = pd.DataFrame(rows); p(comp_tab.to_string(index=False))

fn = cohort[cohort["comp___4"].eq(1)]
fn_type = num(fn["comp_fnd"]).map({1: "Permanent", 2: "Transient"}).fillna("Not specified").value_counts()
p("\nFacial nerve weakness type:"); p(fn_type.to_string())

rows = []
for v, lbl in COMP.items():
    s1 = an[an["success_primary"].eq(1)]; s0 = an[an["success_primary"].eq(0)]
    k1, k0 = int(s1[v].eq(1).sum()), int(s0[v].eq(1).sum())
    pv = fisher_exact([[k1, len(s1)-k1], [k0, len(s0)-k0]])[1] if len(s1) and len(s0) else np.nan
    rows.append({"Complication": lbl, f"Success (N={len(s1)})": fmt(k1, len(s1)),
                 f"Not success (N={len(s0)})": fmt(k0, len(s0)), "p (Fisher)": round(pv, 4)})
comp_by_succ = pd.DataFrame(rows)
p("\nComplications by treatment success:"); p(comp_by_succ.to_string(index=False))

# ---------- charts ----------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUTDIR, name), dpi=300); plt.close(fig)
    print(f" saved {name}")

# Fig 1
fig, ax = plt.subplots(figsize=(9, 3.8))
f = flow.iloc[::-1]
ax.barh(range(len(f)), f["n"], color=["#55A868", "#999999", "#999999", "#4C72B0", "#4C72B0", "#4C72B0"])
for i, n in enumerate(f["n"]): ax.text(n, i, f" {n}", va="center")
ax.set_yticks(range(len(f)), [s.strip(" .") for s in f["Step"]])
ax.set_xlabel("Patients (n)"); ax.set_title("Complete excision cohort")
save(fig, "fig1_cohort_flow.png")

# Fig 2 (primary only)
fig, ax = plt.subplots(figsize=(7, 3))
row = succ.iloc[0]; pc, lo, hi = row["% success"], row["95% CI low"], row["95% CI high"]
k, n = int(row["Success n"]), int(row["N analyzable"])
ax.barh(0, pc, color="#4C72B0", height=0.45, xerr=[[pc - lo], [hi - pc]], capsize=5)
ax.text(hi + 1, 0, f"{k}/{n} ({pc:.1f}%)", va="center", fontsize=11)
ax.set_yticks([0]); ax.set_yticklabels(["Complete excision"])
ax.set_xlim(0, 115); ax.set_ylim(-0.7, 0.7)
ax.set_xlabel("Treatment success (%), exact 95% CI")
ax.set_title("Treatment success after complete excision\n(No treatment failure or persistent disease)")
save(fig, "fig2_treatment_success.png")

# Fig 3
fig, ax = plt.subplots(figsize=(7, 4))
groups = [("Success", x1, "#55A868"), ("Not success", x0, "#C44E52")]
bp = ax.boxplot([x for _, x, _ in groups], patch_artist=True, widths=0.5, showfliers=False)
for patch, (_, _, col) in zip(bp["boxes"], groups): patch.set_facecolor(col); patch.set_alpha(0.5)
rng = np.random.default_rng(1)
for i, (_, x, col) in enumerate(groups, start=1):
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(x)), x, s=10, color=col, alpha=0.7, zorder=3)
ax.set_xticks([1, 2], [f"{g} (n={len(x)})" for g, x, _ in groups])
ax.set_ylabel("time_res (months)")
ax.set_title("Duration of disease: presentation to last known disease identification"
             + (f"\nMann-Whitney p={p_mw:.3f}" if pd.notna(p_mw) else ""), fontsize=10)
save(fig, "fig3_time_res_distribution.png")

# Fig 3B
p("\n=== FIGURE 3B: DURATION BY COMPLETE EXCISION STATUS ===")
duration_cohort = base.copy()
duration_cohort["followup"] = num(duration_cohort["followup"])
duration_cohort["time_res"] = num(duration_cohort["time_res"])
duration_cohort = duration_cohort[duration_cohort["followup"].eq(1)].copy()
excision_ids = set(iv.loc[iv["int_type"].eq(4), "record_id"])
duration_cohort["excision_group"] = np.where(duration_cohort["record_id"].isin(excision_ids),
                                             "Any complete excision", "No complete excision")
duration_analysis = duration_cohort[duration_cohort["time_res"].notna()].copy()
groups_3b = ["Any complete excision", "No complete excision"]
duration_results, plot_data = [], []
for group in groups_3b:
    x = duration_analysis.loc[duration_analysis["excision_group"].eq(group), "time_res"]
    plot_data.append(x.to_numpy())
    duration_results.append({"Group": group, "N": len(x), "Median months": x.median(),
                             "Q1": x.quantile(0.25), "Q3": x.quantile(0.75),
                             "Minimum": x.min(), "Maximum": x.max(), "Median (IQR)": med_iqr(x)})
duration_3b_results = pd.DataFrame(duration_results)
p(duration_3b_results.to_string(index=False))
if all(len(x) > 0 for x in plot_data):
    mw_stat, p_3b = mannwhitneyu(plot_data[0], plot_data[1], alternative="two-sided")
else:
    mw_stat, p_3b = np.nan, np.nan
p(f"\nMann-Whitney U statistic: {mw_stat}"); p(f"Mann-Whitney p-value: {p_3b}")

fig, ax = plt.subplots(figsize=(8, 5))
colors = ["#4C72B0", "#DD8452"]
bp = ax.boxplot(plot_data, patch_artist=True, widths=0.45, showfliers=False,
                medianprops={"color": "black", "linewidth": 2})
for patch, color in zip(bp["boxes"], colors): patch.set_facecolor(color); patch.set_alpha(0.45)
rng = np.random.default_rng(42)
for i, (values, color) in enumerate(zip(plot_data, colors), start=1):
    ax.scatter(np.full(len(values), i) + rng.uniform(-0.12, 0.12, len(values)), values,
               color=color, alpha=0.65, s=18, zorder=3)
ax.set_xticks([1, 2], [f"{g}\n(n={len(v)})" for g, v in zip(groups_3b, plot_data)])
ax.set_ylabel("Duration of disease (months)")
p_label = "p = not testable" if pd.isna(p_3b) else ("p < 0.001" if p_3b < 0.001 else f"p = {p_3b:.3f}")
ax.set_title(f"Duration of disease by complete excision status\nMann-Whitney U test: {p_label}")
save(fig, "fig3b_duration_excision_vs_no_excision.png")

# Fig 4
o = comp_tab.iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 4))
ax.barh(o["Complication"], o["%"], color=["#C44E52" if c == "Any complication" else "#4C72B0" for c in o["Complication"]],
        xerr=[o["%"] - o["95% CI low"], o["95% CI high"] - o["%"]], capsize=4)
for i, (n, pc, hi) in enumerate(zip(o["n"], o["%"], o["95% CI high"])):
    ax.text(hi + 0.8, i, f"{n}/{N} ({pc}%)", va="center")
ax.set_xlim(0, o["95% CI high"].max() + 15)
ax.set_xlabel("Patients with complication (%), exact 95% CI")
ax.set_title(f"Complications in complete-excision patients with follow-up (N={N})")
save(fig, "fig4_complications_after_excision.png")

# Fig 5
p("\n=== COMPLETE EXCISION ONLY VS ADDITIONAL TREATMENT ===")
all_interventions = iv[iv["int_type"].isin([1, 2, 3, 4])].copy()
intervention_counts = all_interventions.groupby("record_id").size().rename("total_interventions")
other_treatment = (all_interventions.assign(other=lambda x: x["int_type"] != 4)
                   .groupby("record_id")["other"].any().rename("has_other_treatment"))
comparison = cohort.merge(intervention_counts, on="record_id", how="left").merge(other_treatment, on="record_id", how="left")
comparison["treatment_group"] = np.where(
    (comparison["total_interventions"] == 1) & (comparison["has_other_treatment"] == False),
    "Complete excision only", "Complete excision + another treatment")
comparison = comparison[comparison["success_primary"].notna()].copy()
groups = ["Complete excision only", "Complete excision + another treatment"]
results = []
for group in groups:
    sub = comparison[comparison["treatment_group"] == group]
    n = len(sub); k = int(sub["success_primary"].sum()); lo, hi = cp_ci(k, n)
    results.append({"Treatment group": group, "Success n": k, "N": n,
                    "Success (%)": k / n * 100 if n else np.nan,
                    "95% CI low": lo, "95% CI high": hi, "n (%; 95% CI)": fmt(k, n)})
comparison_results = pd.DataFrame(results)
p(comparison_results.to_string(index=False))
group1 = comparison[comparison["treatment_group"] == groups[0]]
group2 = comparison[comparison["treatment_group"] == groups[1]]
success1 = int(group1["success_primary"].sum()); failure1 = len(group1) - success1
success2 = int(group2["success_primary"].sum()); failure2 = len(group2) - success2
if len(group1) > 0 and len(group2) > 0:
    odds_ratio, p_value = fisher_exact([[success1, failure1], [success2, failure2]])
else:
    odds_ratio, p_value = np.nan, np.nan
p(f"\nFisher's exact p-value: {p_value}"); p(f"Odds ratio: {odds_ratio}")

fig, ax = plt.subplots(figsize=(8, 4))
y = np.arange(len(groups))
rates = comparison_results["Success (%)"].fillna(0).to_numpy()
lower = comparison_results["95% CI low"].fillna(0).to_numpy()
upper = comparison_results["95% CI high"].fillna(0).to_numpy()
ax.barh(y, rates, color=["#4C72B0", "#DD8452"], height=0.5, xerr=[rates - lower, upper - rates], capsize=5, ecolor="black")
for i, row in comparison_results.iterrows():
    if row["N"] == 0: continue
    ax.text(row["95% CI high"] + 1, i, f'{int(row["Success n"])}/{int(row["N"])} ({row["Success (%)"]:.1f}%)', va="center", fontsize=10)
ax.set_yticks(y); ax.set_yticklabels(groups); ax.invert_yaxis(); ax.set_xlim(0, 120)
ax.set_xlabel("Treatment success (%), exact 95% CI")
p_label = "p = not testable" if pd.isna(p_value) else ("p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}")
ax.set_title(f"Treatment success after complete excision\nComplete excision only vs additional treatment ({p_label})")
save(fig, "fig5_excision_only_vs_additional_treatment.png")

# ============================================================
# SEVERITY ANALYSIS: SUCCESS + COMPLICATIONS vs DISEASE SEVERITY
# (complete-excision cohort, followup = 1)
# ============================================================
p("\n=== DISEASE SEVERITY vs SUCCESS AND COMPLICATIONS ===")
from scipy.stats import chi2_contingency

sev = cohort[["record_id", "first_excision_date", "success_primary", "any_comp"]
             + [c for c in COMP if c != "any_comp"]].copy()

# --- 1) lesion_dim1: largest US dimension on/before first complete excision ---
im = d[d["redcap_repeat_instrument"].eq("imaging")].copy()
im["im_type"] = num(im["im_type"]); im["lesion_dim1"] = num(im["lesion_dim1"])
im["im_dt_parsed"] = pd.to_datetime(im["im_dt"], errors="coerce")
us = im[im["im_type"].eq(1) & im["lesion_dim1"].notna()].merge(
    sev[["record_id", "first_excision_date"]], on="record_id", how="inner")
us_pre = us[us["im_dt_parsed"].notna() & us["first_excision_date"].notna()
            & (us["im_dt_parsed"] <= us["first_excision_date"])]
sev["lesion_dim1_max"] = sev["record_id"].map(us_pre.groupby("record_id")["lesion_dim1"].max())
sev["lesion_cat"] = pd.cut(sev["lesion_dim1_max"], [0, 2, 3, np.inf], right=False,
                           labels=["<2 cm", "2-<3 cm", ">=3 cm"])
p(f"lesion_dim1 available (US on/before first excision): {sev['lesion_dim1_max'].notna().sum()} of {len(sev)}")

# --- 2) number of nodal locations: union of lymph___* across pre-op PE instances ---
pe = d[d["redcap_repeat_instrument"].eq("physical_exam")].copy()
lcols = [c for c in pe if c.startswith("lymph___")]
pe[lcols] = pe[lcols].apply(num).fillna(0)
pe_ids = set(pe["record_id"])
n_loc = pe.groupby("record_id")[lcols].max().sum(1)
sev["n_locations"] = sev["record_id"].map(n_loc)
sev.loc[sev["n_locations"].eq(0), "n_locations"] = np.nan   # PE present but no level checked -> unknown
sev["loc_cat"] = pd.cut(sev["n_locations"], [0, 1, 2, np.inf], labels=["1", "2", ">=3"])
p(f"Nodal-location count available (>=1 level on PE): {sev['n_locations'].notna().sum()} of {len(sev)}")

# --- 3) skin or fistula involvement (any source) ---
bpe = base.set_index("record_id")
src = pd.DataFrame(index=sev["record_id"])
src["sx_fistula"] = num(bpe["symptoms___4"]).reindex(src.index).eq(1)
src["sx_skin"]    = num(bpe["symptoms___6"]).reindex(src.index).eq(1)
for c in ["lymph_appear___6", "lymph_appear___7", "lymph_appear___8"]:
    src[c] = src.index.map(pe.assign(v=num(pe[c]).eq(1)).groupby("record_id")["v"].any()).fillna(False).astype(bool)
for c in ["im_us___5", "im_ct___5"]:
    src[c] = src.index.map(im.assign(v=num(im[c]).eq(1)).groupby("record_id")["v"].any()).fillna(False).astype(bool)
exc["exc_skin_n"] = num(exc["exc_skin"])
src["exc_skin"] = src.index.map(exc.groupby("record_id")["exc_skin_n"].apply(lambda s: s.eq(1).any())).fillna(False).astype(bool)
sev["skin_fistula"] = np.where(src.any(axis=1).values, "Skin/fistula involved", "Not documented")
p("Skin/fistula sources: symptoms___4/6, lymph_appear___6/7/8 (PE), im_us___5, im_ct___5, exc_skin=1 (excision).")
p("'Not documented' = none of these checked; unchecked boxes are not confirmed negatives.")
p(src.sum().to_string())

# --- helpers ---
def rate_table(groupcol, order, outcome, label):
    rows = []
    sub = sev[sev[groupcol].notna()]
    if outcome == "success_primary": sub = sub[sub["success_primary"].notna()]
    for g in order:
        x = sub[sub[groupcol].astype(str).eq(g)][outcome]
        k, n = int(x.eq(1).sum()), len(x); lo, hi = cp_ci(k, n)
        rows.append({"Measure": label, "Group": g, "Outcome": outcome, "k": k, "N": n,
                     "%": k/n*100 if n else np.nan, "CI low": lo, "CI high": hi, "n (%; 95% CI)": fmt(k, n)})
    t = pd.DataFrame(rows)
    ct = np.array([[r.k, r.N - r.k] for r in t.itertuples() if r.N > 0])
    if len(ct) == 2: pv = fisher_exact(ct)[1]; test = "Fisher"
    elif len(ct) > 2 and ct.sum(0).min() > 0: pv = chi2_contingency(ct)[1]; test = "Chi-square"
    else: pv, test = np.nan, "not testable"
    t["p"] = pv; t["Test"] = test
    return t

def continuous_table(col, label):
    rows = []
    for out, lab1, lab0 in [("success_primary", "Success", "Not success"), ("any_comp", "Any complication", "No complication")]:
        s = sev[sev[col].notna() & sev[out].notna()]
        a, b0 = s.loc[s[out].eq(1), col], s.loc[s[out].eq(0), col]
        pv = mannwhitneyu(a, b0).pvalue if len(a) and len(b0) else np.nan
        rows.append({"Measure": label, "Outcome": out,
                     "Group 1": f"{lab1}: {med_iqr(a).replace(' mo','')}", "Group 0": f"{lab0}: {med_iqr(b0).replace(' mo','')}",
                     "p (Mann-Whitney)": pv})
    return pd.DataFrame(rows)[["Measure", "Outcome", "Group 1", "Group 0", "p (Mann-Whitney)"]]

measures = [("lesion_cat", ["<2 cm", "2-<3 cm", ">=3 cm"], "Largest lesion dimension (US)"),
            ("loc_cat", ["1", "2", ">=3"], "Number of nodal locations (PE)"),
            ("skin_fistula", ["Not documented", "Skin/fistula involved"], "Skin or fistula involvement")]
sev_tabs = []
for col, order, lbl in measures:
    for out in ["success_primary", "any_comp"] + [c for c in COMP if c != "any_comp"]:
        sev_tabs.append(rate_table(col, order, out, lbl))
sev_rates = pd.concat(sev_tabs, ignore_index=True)
p("\nRates by severity group:"); p(sev_rates[["Measure", "Group", "Outcome", "n (%; 95% CI)", "p", "Test"]].to_string(index=False))
sev_cont = pd.concat([continuous_table("lesion_dim1_max", "lesion_dim1 (cm)"),
                      continuous_table("n_locations", "Number of nodal locations")], ignore_index=True)
p("\nContinuous severity measures:"); p(sev_cont.to_string(index=False))
p("Note: complications are recorded at last follow-up and are not attributable to the excision specifically.")

# --- charts ---
def plabel(pv): return "p not testable" if pd.isna(pv) else ("p < 0.001" if pv < 0.001 else f"p = {pv:.3f}")

# Fig 6: grouped panel - success and any complication by each severity measure
fig, axes = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
for ax, (col, order, lbl) in zip(axes, measures):
    xs = np.arange(len(order)); w = 0.38
    for j, (out, colr, name) in enumerate([("success_primary", "#4C72B0", "Treatment success"),
                                            ("any_comp", "#C44E52", "Any complication")]):
        t = sev_rates[(sev_rates["Measure"].eq(lbl)) & (sev_rates["Outcome"].eq(out))]
        pc = t["%"].fillna(0).to_numpy()
        ax.bar(xs + (j - .5)*w, pc, w, color=colr, label=f"{name} ({plabel(t['p'].iloc[0])})",
               yerr=[pc - t["CI low"].fillna(0), t["CI high"].fillna(0) - pc], capsize=3)
        for x, r in zip(xs, t.itertuples()):
            ax.text(x + (j - .5)*w, 2, f"{r.k}/{r.N}", ha="center", fontsize=8, color="white", rotation=90, va="bottom")
    ax.set_xticks(xs, order); ax.set_title(lbl, fontsize=10); ax.set_ylim(0, 115)
    ax.legend(fontsize=7.5, loc="upper center", frameon=False)
axes[0].set_ylabel("Patients (%), exact 95% CI")
fig.suptitle("Treatment success and complications by disease severity (complete excision, follow-up = 1)")
save(fig, "fig6_severity_success_complications.png")

# Fig 7: lesion_dim1 distribution by success and by any complication
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, (out, l1, l0) in zip(axes, [("success_primary", "Success", "Not success"),
                                    ("any_comp", "Any complication", "No complication")]):
    s = sev[sev["lesion_dim1_max"].notna() & sev[out].notna()]
    data = [s.loc[s[out].eq(1), "lesion_dim1_max"], s.loc[s[out].eq(0), "lesion_dim1_max"]]
    bp = ax.boxplot(data, patch_artist=True, widths=.5, showfliers=False)
    for pt_, c in zip(bp["boxes"], ["#55A868", "#C44E52"]): pt_.set_facecolor(c); pt_.set_alpha(.45)
    rng = np.random.default_rng(3)
    for i, x in enumerate(data, 1): ax.scatter(i + rng.uniform(-.12, .12, len(x)), x, s=10, alpha=.6, color="k", zorder=3)
    pv = mannwhitneyu(*data).pvalue if all(len(x) for x in data) else np.nan
    ax.set_xticks([1, 2], [f"{l1}\n(n={len(data[0])})", f"{l0}\n(n={len(data[1])})"])
    ax.set_title(f"Mann-Whitney {plabel(pv)}", fontsize=10)
axes[0].set_ylabel("Largest US lesion dimension (cm)")
fig.suptitle("Pre-excision lesion size by outcome")
save(fig, "fig7_lesion_size_by_outcome.png")

# Fig 8: number of nodal locations by outcome (stacked % bars)
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
for ax, (out, l1, l0) in zip(axes, [("success_primary", "Success", "Not success"),
                                    ("any_comp", "Any complication", "No complication")]):
    s = sev[sev["loc_cat"].notna() & sev[out].notna()]
    ctab = pd.crosstab(s[out].map({1: l1, 0: l0}), s["loc_cat"].astype(str)).reindex(index=[l1, l0], columns=["1", "2", ">=3"]).fillna(0)
    pct = ctab.div(ctab.sum(1), axis=0) * 100; left = np.zeros(len(pct))
    for c, colr in zip(pct.columns, ["#A1C9F4", "#4C72B0", "#1F3B6E"]):
        ax.barh(pct.index, pct[c], left=left, color=colr, label=f"{c} location(s)")
        for i, (v, n) in enumerate(zip(pct[c], ctab[c])):
            if v > 6: ax.text(left[i] + v/2, i, int(n), ha="center", va="center", color="white", fontsize=8)
        left += pct[c].to_numpy()
    s2 = s.dropna(subset=["n_locations"]); a, b0 = s2.loc[s2[out].eq(1), "n_locations"], s2.loc[s2[out].eq(0), "n_locations"]
    pv = mannwhitneyu(a, b0).pvalue if len(a) and len(b0) else np.nan
    ax.set_yticks(range(2), [f"{i}\n(n={int(ctab.loc[i].sum())})" for i in ctab.index])
    ax.set_xlabel("% of patients"); ax.set_title(f"Mann-Whitney (count) {plabel(pv)}", fontsize=10)
axes[1].legend(fontsize=8, frameon=False, bbox_to_anchor=(1, 1))
fig.suptitle("Number of involved nodal locations by outcome")
save(fig, "fig8_nodal_locations_by_outcome.png")

# Fig 9: individual complications by skin/fistula involvement
order = ["Not documented", "Skin/fistula involved"]
t = sev_rates[sev_rates["Measure"].eq("Skin or fistula involvement") & ~sev_rates["Outcome"].eq("success_primary")]
fig, ax = plt.subplots(figsize=(9, 4.8)); outs = list(COMP); ys = np.arange(len(outs)); h = .38
for j, (g, colr) in enumerate(zip(order, ["#999999", "#DD8452"])):
    tt = t[t["Group"].eq(g)].set_index("Outcome").reindex(outs)
    pc = tt["%"].fillna(0).to_numpy()
    ax.barh(ys + (j - .5)*h, pc, h, color=colr, label=f"{g} (N={int(tt['N'].iloc[0])})",
            xerr=[pc - tt["CI low"].fillna(0), tt["CI high"].fillna(0) - pc], capsize=3)
for i, o in enumerate(outs):
    ax.text(103, i, plabel(t[t["Outcome"].eq(o)]["p"].iloc[0]), va="center", fontsize=8)
ax.set_yticks(ys, [COMP[o] for o in outs]); ax.invert_yaxis(); ax.set_xlim(0, 115)
ax.set_xlabel("Patients with complication (%), exact 95% CI (Fisher p at right)")
ax.legend(frameon=False, fontsize=8, loc="center right", bbox_to_anchor=(0.88, 0.5))
ax.set_title("Complications by skin or fistula involvement")
save(fig, "fig9_complications_by_skin_fistula.png")

sev_patients = sev.join(src.reset_index(drop=True).set_index(sev.index))

# ============================================================
# SAVE ALL RESULTS
# ============================================================
patient_list = cohort[["record_id", "n_excision_instances", "first_excision_date", "txfail_first_excision",
                       "txfail_all_excisions", "persistent_disease", "success_primary", "success_first_exc",
                       "time_res"] + list(COMP)]

with pd.ExcelWriter(os.path.join(OUTDIR, "excision_effectiveness_results.xlsx")) as w:
    # NEW: severity analyses
    sev_rates.to_excel(w, sheet_name="Severity rates", index=False)
    sev_cont.to_excel(w, sheet_name="Severity continuous", index=False)
    sev_patients.to_excel(w, sheet_name="Severity patients", index=False)
    # Previous analyses
    comparison_results.to_excel(w, sheet_name="Excision vs additional", index=False)
    comparison[["record_id", "treatment_group", "total_interventions", "has_other_treatment",
                "txfail_all_excisions", "persistent_disease", "success_primary"]].to_excel(
        w, sheet_name="Excision comparison patients", index=False)
    duration_3b_results.to_excel(w, sheet_name="Duration excision vs none", index=False)
    duration_analysis[["record_id", "excision_group", "time_res"]].to_excel(w, sheet_name="Duration comparison patients", index=False)
    pd.DataFrame([{"Test": "Mann-Whitney U", "Statistic": mw_stat, "p-value": p_3b}]).to_excel(
        w, sheet_name="Duration comparison test", index=False)
    flow.to_excel(w, sheet_name="Cohort flow", index=False)
    succ.to_excel(w, sheet_name="Treatment success", index=False)
    reasons.to_excel(w, sheet_name="Non-success reasons", index=False)
    tr_tab.to_excel(w, sheet_name="time_res", index=False)
    comp_tab.to_excel(w, sheet_name="Complications", index=False)
    fn_type.rename_axis("FN type").reset_index(name="n").to_excel(w, sheet_name="FN type", index=False)
    comp_by_succ.to_excel(w, sheet_name="Complications by success", index=False)
    patient_list.to_excel(w, sheet_name="Patient list", index=False)

with open(os.path.join(OUTDIR, "excision_effectiveness_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines))

print(f"\nAll results + figures saved in: {OUTDIR}")
