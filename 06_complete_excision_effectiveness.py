"""
Stats plan #4 - How effective is complete resection?
Pediatric cervicofacial NTM (REDCap raw export)

Run:  python 06_complete_excision_effectiveness.py
Outputs go to folder "06_complete_excision_effectiveness" (created next to this script):
  excision_effectiveness_results.xlsx   (all tables, one sheet each)
  excision_effectiveness_results.txt    (console printout)
  fig1_cohort_flow.png
  fig2_treatment_success.png
  fig3_time_res_distribution.png
  fig4_complications_after_excision.png

Definitions
  Cohort    : >=1 interventions instance with int_type = 4 AND followup = 1
  Excluded  : txfail missing on the complete-excision instance(s)
              (and, reported separately, persistent_disease missing - success cannot be determined)
  Success   : txfail = 0 on the complete-excision instance(s) AND persistent_disease = 0
  Primary   : patient-level - ALL complete-excision instances must have txfail = 0
              (any excision instance with txfail = 1 -> failure)
  Sensitivity: FIRST complete-excision instance only (by int_dt, then instance number)
  time_res  : months from presentation to last known disease identification
              (NOT time from excision to healing) -> median (IQR)
  comp___*  : recorded at last follow-up, any time during treatment;
              not attributable to the excision specifically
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
    """Patient-level: any 1 -> 1; all 0 -> 0; otherwise (some blank, none 1) -> missing."""
    if (s == 1).any(): return 1.0
    if s.notna().all(): return 0.0
    return np.nan

g = exc.groupby("record_id")
pt = pd.DataFrame({
    "n_excision_instances": g.size(),
    "txfail_all_excisions": g["txfail"].apply(all_excision_txfail),
})
first_exc = (exc.sort_values(["record_id", "int_dt_parsed", "redcap_repeat_instance"], na_position="last")
                .drop_duplicates("record_id").set_index("record_id"))
pt["txfail_first_excision"] = first_exc["txfail"]
pt["first_excision_date"] = first_exc["int_dt_parsed"]

# ---------- cohort ----------
b = base.merge(pt, left_on="record_id", right_index=True, how="inner")   # had int_type = 4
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
    out[(tx == 1) | (pdz == 1)] = 0          # documented failure OR persistent disease -> not success
    out[(tx == 0) & (pdz == 0)] = 1          # success
    out[tx.isna()] = np.nan                  # plan: txfail missing -> excluded
    return out

cohort["success_primary"] = success_col("txfail_all_excisions")
cohort["success_first_exc"] = success_col("txfail_first_excision")

p("\n=== COHORT ===")
flow = pd.DataFrame([
    {"Step": "Eligible patients", "n": len(base)},
    {"Step": "Had >=1 complete excision (int_type=4)", "n": n_exc_any},
    {"Step": "  ...and followup = 1 (analysis cohort)", "n": len(cohort)},
    {"Step": "  Excluded: txfail missing on excision instance(s)", "n": int(cohort["txfail_all_excisions"].isna().sum())},
    {"Step": "  Excluded: txfail present but persistent_disease missing",
     "n": int((cohort["txfail_all_excisions"].eq(0) & cohort["persistent_disease"].isna()).sum())},
    {"Step": "Analyzable for success (primary)", "n": int(cohort["success_primary"].notna().sum())},
])
p(flow.to_string(index=False))
p(f"Patients with >1 complete-excision instance: {int((cohort['n_excision_instances'] > 1).sum())}")
p("Note: patients with txfail=1 are counted as failures even if persistent_disease is blank.")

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

# reasons for non-success (primary)
ns = cohort[cohort["success_primary"].eq(0)]
reasons = pd.DataFrame([
    {"Reason": "txfail = 1 only", "n": int((ns["txfail_all_excisions"].eq(1) & ~ns["persistent_disease"].eq(1)).sum())},
    {"Reason": "persistent_disease = 1 only", "n": int((~ns["txfail_all_excisions"].eq(1) & ns["persistent_disease"].eq(1)).sum())},
    {"Reason": "Both", "n": int((ns["txfail_all_excisions"].eq(1) & ns["persistent_disease"].eq(1)).sum())},
])
p("\nReasons for non-success (primary):"); p(reasons.to_string(index=False))

# ---------- time_res ----------
p("\n=== DURATION OF DISEASE (time_res: presentation -> last known disease identification, months) ===")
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
p(f"time_res blank in analysis cohort: {int(cohort['time_res'].isna().sum())} of {len(cohort)}")

# ---------- complications ----------
p("\n=== COMPLICATIONS IN COMPLETE-EXCISION COHORT (followup=1) ===")
p("Note: comp___* recorded at last follow-up, any time during treatment; not attributable to the excision itself.")
N = len(cohort); rows = []
for v, lbl in COMP.items():
    k = int(cohort[v].eq(1).sum()); lo, hi = cp_ci(k, N)
    rows.append({"Complication": lbl, "n": k, "N": N, "%": round(k/N*100, 1) if N else np.nan,
                 "95% CI low": round(lo, 1), "95% CI high": round(hi, 1), "n (%; 95% CI)": fmt(k, N)})
comp_tab = pd.DataFrame(rows); p(comp_tab.to_string(index=False))

fn = cohort[cohort["comp___4"].eq(1)]
fn_type = num(fn["comp_fnd"]).map({1: "Permanent", 2: "Transient"}).fillna("Not specified").value_counts()
p("\nFacial nerve weakness type:"); p(fn_type.to_string())

# complications by success status (Fisher)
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
    print(f"  saved {name}")

# Fig 1 cohort flow
fig, ax = plt.subplots(figsize=(9, 3.8))
f = flow.iloc[::-1]
ax.barh(range(len(f)), f["n"], color=["#55A868", "#999999", "#999999", "#4C72B0", "#4C72B0", "#4C72B0"])
for i, n in enumerate(f["n"]): ax.text(n, i, f" {n}", va="center")
ax.set_yticks(range(len(f)), [s.strip(" .") for s in f["Step"]])
ax.set_xlabel("Patients (n)"); ax.set_title("Complete excision cohort")
save(fig, "fig1_cohort_flow.png")

# ============================================================
# FIGURE 2: TREATMENT SUCCESS AFTER COMPLETE EXCISION
# PRIMARY ANALYSIS ONLY (NO GRAY BAR)
# ============================================================

fig, ax = plt.subplots(figsize=(7, 3))

# Use only the primary analysis
row = succ.iloc[0]

pc = row["% success"]
lo = row["95% CI low"]
hi = row["95% CI high"]

k = int(row["Success n"])
n = int(row["N analyzable"])

# Single blue bar
ax.barh(
    0,
    pc,
    color="#4C72B0",
    height=0.45,
    xerr=[[pc - lo], [hi - pc]],
    capsize=5
)

# Display success rate
ax.text(
    hi + 1,
    0,
    f"{k}/{n} ({pc:.1f}%)",
    va="center",
    fontsize=11
)

ax.set_yticks([0])
ax.set_yticklabels(["Complete excision"])

ax.set_xlim(0, 115)
ax.set_ylim(-0.7, 0.7)

ax.set_xlabel("Treatment success (%), exact 95% CI")

ax.set_title(
    "Treatment success after complete excision\n"
    "(No treatment failure or persistent disease)"
)

save(fig, "fig2_treatment_success.png")

# Fig 3 time_res
fig, ax = plt.subplots(figsize=(7, 4))
groups = [("Success", x1, "#55A868"), ("Not success", x0, "#C44E52")]
data = [x for _, x, _ in groups]
bp = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=False)
for patch, (_, _, col) in zip(bp["boxes"], groups): patch.set_facecolor(col); patch.set_alpha(0.5)
rng = np.random.default_rng(1)
for i, (_, x, col) in enumerate(groups, start=1):
    ax.scatter(i + rng.uniform(-0.12, 0.12, len(x)), x, s=10, color=col, alpha=0.7, zorder=3)
ax.set_xticks([1, 2], [f"{g} (n={len(x)})" for g, x, _ in groups])
ax.set_ylabel("time_res (months)")
ax.set_title("Duration of disease: presentation to last known disease identification"
             + (f"\nMann-Whitney p={p_mw:.3f}" if pd.notna(p_mw) else ""), fontsize=10)
save(fig, "fig3_time_res_distribution.png")


# ============================================================
# FIGURE 3B: DURATION OF DISEASE
# ANY COMPLETE EXCISION VS NO COMPLETE EXCISION
# ============================================================

p("\n=== FIGURE 3B: DURATION BY COMPLETE EXCISION STATUS ===")

# Start with all eligible patients, not just the excision cohort
duration_cohort = base.copy()

duration_cohort["followup"] = num(duration_cohort["followup"])
duration_cohort["time_res"] = num(duration_cohort["time_res"])

# Include patients with documented follow-up
duration_cohort = duration_cohort[
    duration_cohort["followup"].eq(1)
].copy()

# Identify patients with at least one complete excision
excision_ids = set(
    iv.loc[iv["int_type"].eq(4), "record_id"]
)

duration_cohort["excision_group"] = np.where(
    duration_cohort["record_id"].isin(excision_ids),
    "Any complete excision",
    "No complete excision"
)

# Exclude missing duration values from statistical comparison
duration_analysis = duration_cohort[
    duration_cohort["time_res"].notna()
].copy()

groups_3b = [
    "Any complete excision",
    "No complete excision"
]

duration_results = []
plot_data = []

for group in groups_3b:

    x = duration_analysis.loc[
        duration_analysis["excision_group"].eq(group),
        "time_res"
    ]

    plot_data.append(x.to_numpy())

    duration_results.append({
        "Group": group,
        "N": len(x),
        "Median months": x.median(),
        "Q1": x.quantile(0.25),
        "Q3": x.quantile(0.75),
        "Minimum": x.min(),
        "Maximum": x.max(),
        "Median (IQR)": med_iqr(x)
    })

duration_3b_results = pd.DataFrame(duration_results)

p(duration_3b_results.to_string(index=False))

# Mann-Whitney U test
if all(len(x) > 0 for x in plot_data):

    mw_stat, p_3b = mannwhitneyu(
        plot_data[0],
        plot_data[1],
        alternative="two-sided"
    )

else:
    mw_stat = np.nan
    p_3b = np.nan

p(f"\nMann-Whitney U statistic: {mw_stat}")
p(f"Mann-Whitney p-value: {p_3b}")

p(
    "Note: time_res represents months from presentation "
    "to last known disease identification, not time "
    "from surgery to confirmed healing."
)

# ------------------------------------------------------------
# CREATE FIGURE 3B
# ------------------------------------------------------------

fig, ax = plt.subplots(figsize=(8, 5))

colors = ["#4C72B0", "#DD8452"]

# Boxplots
bp = ax.boxplot(
    plot_data,
    patch_artist=True,
    widths=0.45,
    showfliers=False,
    medianprops={"color": "black", "linewidth": 2}
)

for patch, color in zip(bp["boxes"], colors):
    patch.set_facecolor(color)
    patch.set_alpha(0.45)

# Individual patient observations
rng = np.random.default_rng(42)

for i, (values, color) in enumerate(
    zip(plot_data, colors),
    start=1
):

    jitter = rng.uniform(
        -0.12,
        0.12,
        len(values)
    )

    ax.scatter(
        np.full(len(values), i) + jitter,
        values,
        color=color,
        alpha=0.65,
        s=18,
        zorder=3
    )

# Group labels with sample sizes
ax.set_xticks(
    [1, 2],
    [
        f"{group}\n(n={len(values)})"
        for group, values in zip(groups_3b, plot_data)
    ]
)

ax.set_ylabel("Duration of disease (months)")

# Statistical annotation
if pd.notna(p_3b):

    p_label = (
        "p < 0.001"
        if p_3b < 0.001
        else f"p = {p_3b:.3f}"
    )

else:
    p_label = "p = not testable"

ax.set_title(
    "Duration of disease by complete excision status\n"
    f"Mann-Whitney U test: {p_label}"
)

save(
    fig,
    "fig3b_duration_excision_vs_no_excision.png"
)

p("\nFigure 3B saved successfully.")


# Fig 4 complications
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



# ============================================================
# FIGURE 5: COMPLETE EXCISION ONLY VS COMPLETE EXCISION
# PLUS ANOTHER TREATMENT
# ============================================================

p("\n=== COMPLETE EXCISION ONLY VS ADDITIONAL TREATMENT ===")

# Retrieve every recorded intervention for each patient
all_interventions = iv[
    iv["int_type"].isin([1, 2, 3, 4])
].copy()

# Count recorded intervention instances by patient
intervention_counts = (
    all_interventions
    .groupby("record_id")
    .size()
    .rename("total_interventions")
)

# Identify whether each patient received another intervention type
other_treatment = (
    all_interventions
    .assign(other=lambda x: x["int_type"] != 4)
    .groupby("record_id")["other"]
    .any()
    .rename("has_other_treatment")
)

# Add treatment history to the complete-excision cohort
comparison = cohort.copy()

comparison = comparison.merge(
    intervention_counts,
    on="record_id",
    how="left"
)

comparison = comparison.merge(
    other_treatment,
    on="record_id",
    how="left"
)

# Assign mutually exclusive groups
comparison["treatment_group"] = np.where(
    (comparison["total_interventions"] == 1)
    & (comparison["has_other_treatment"] == False),
    "Complete excision only",
    "Complete excision + another treatment"
)

# Exclude patients without evaluable treatment success
comparison = comparison[
    comparison["success_primary"].notna()
].copy()

groups = [
    "Complete excision only",
    "Complete excision + another treatment"
]

# Calculate treatment success
results = []

for group in groups:

    sub = comparison[
        comparison["treatment_group"] == group
    ]

    n = len(sub)

    k = int(sub["success_primary"].sum())

    lo, hi = cp_ci(k, n)

    results.append({
        "Treatment group": group,
        "Success n": k,
        "N": n,
        "Success (%)": k / n * 100 if n else np.nan,
        "95% CI low": lo,
        "95% CI high": hi,
        "n (%; 95% CI)": fmt(k, n)
    })

comparison_results = pd.DataFrame(results)

p(comparison_results.to_string(index=False))


# ============================================================
# FISHER'S EXACT TEST
# ============================================================

group1 = comparison[
    comparison["treatment_group"] == groups[0]
]

group2 = comparison[
    comparison["treatment_group"] == groups[1]
]

success1 = int(group1["success_primary"].sum())
failure1 = len(group1) - success1

success2 = int(group2["success_primary"].sum())
failure2 = len(group2) - success2

if len(group1) > 0 and len(group2) > 0:

    odds_ratio, p_value = fisher_exact([
        [success1, failure1],
        [success2, failure2]
    ])

else:
    odds_ratio = np.nan
    p_value = np.nan

p(f"\nFisher's exact p-value: {p_value}")
p(f"Odds ratio: {odds_ratio}")


# ============================================================
# CREATE FIGURE 5
# ============================================================

fig, ax = plt.subplots(figsize=(8, 4))

colors = ["#4C72B0", "#DD8452"]

y = np.arange(len(groups))

rates = comparison_results["Success (%)"].fillna(0).to_numpy()

lower = comparison_results["95% CI low"].fillna(0).to_numpy()
upper = comparison_results["95% CI high"].fillna(0).to_numpy()

errors = [
    rates - lower,
    upper - rates
]

ax.barh(
    y,
    rates,
    color=colors,
    height=0.5,
    xerr=errors,
    capsize=5,
    ecolor="black"
)

# Add patient counts and percentages
for i, row in comparison_results.iterrows():

    if row["N"] == 0:
        continue

    ax.text(
        row["95% CI high"] + 1,
        i,
        f'{int(row["Success n"])}/{int(row["N"])} '
        f'({row["Success (%)"]:.1f}%)',
        va="center",
        fontsize=10
    )

ax.set_yticks(y)
ax.set_yticklabels(groups)

ax.invert_yaxis()

ax.set_xlim(0, 120)

ax.set_xlabel(
    "Treatment success (%), exact 95% CI"
)

if pd.notna(p_value):

    p_label = (
        "p < 0.001"
        if p_value < 0.001
        else f"p = {p_value:.3f}"
    )

else:
    p_label = "p = not testable"

ax.set_title(
    "Treatment success after complete excision\n"
    f"Complete excision only vs additional treatment ({p_label})"
)

save(
    fig,
    "fig5_excision_only_vs_additional_treatment.png"
)

print("\nFigure 5 saved successfully.")



# ============================================================
# SAVE ALL RESULTS
# ============================================================

patient_list = cohort[
    [
        "record_id",
        "n_excision_instances",
        "first_excision_date",
        "txfail_first_excision",
        "txfail_all_excisions",
        "persistent_disease",
        "success_primary",
        "success_first_exc",
        "time_res"
    ] + list(COMP)
]

# Save Excel workbook
with pd.ExcelWriter(
    os.path.join(OUTDIR, "excision_effectiveness_results.xlsx")
) as w:

    # New analysis: complete excision only vs additional treatment
    comparison_results.to_excel(
        w,
        sheet_name="Excision vs additional",
        index=False
    )

    comparison[
        [
            "record_id",
            "treatment_group",
            "total_interventions",
            "has_other_treatment",
            "txfail_all_excisions",
            "persistent_disease",
            "success_primary"
        ]
    ].to_excel(
        w,
        sheet_name="Excision comparison patients",
        index=False
    )

    # Figure 3B: Duration by complete excision status
    duration_3b_results.to_excel(
        w,
        sheet_name="Duration excision vs none",
        index=False
    )

    duration_analysis[
        [
            "record_id",
            "excision_group",
            "time_res"
        ]
    ].to_excel(
        w,
        sheet_name="Duration comparison patients",
        index=False
    )

    pd.DataFrame([{
        "Test": "Mann-Whitney U",
        "Statistic": mw_stat,
        "p-value": p_3b
    }]).to_excel(
        w,
        sheet_name="Duration comparison test",
        index=False
    )

    # Original analyses
    flow.to_excel(
        w,
        sheet_name="Cohort flow",
        index=False
    )

    succ.to_excel(
        w,
        sheet_name="Treatment success",
        index=False
    )

    reasons.to_excel(
        w,
        sheet_name="Non-success reasons",
        index=False
    )

    tr_tab.to_excel(
        w,
        sheet_name="time_res",
        index=False
    )

    comp_tab.to_excel(
        w,
        sheet_name="Complications",
        index=False
    )

    fn_type.rename_axis("FN type").reset_index(
        name="n"
    ).to_excel(
        w,
        sheet_name="FN type",
        index=False
    )

    comp_by_succ.to_excel(
        w,
        sheet_name="Complications by success",
        index=False
    )

    patient_list.to_excel(
        w,
        sheet_name="Patient list",
        index=False
    )

# Save console results
with open(
    os.path.join(OUTDIR, "excision_effectiveness_results.txt"),
    "w",
    encoding="utf-8"
) as f:
    f.write("\n".join(out_lines))

print(f"\nAll results + 6 figures saved in: {OUTDIR}")