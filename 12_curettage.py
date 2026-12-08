"""
Stats plan #10 - How effective is incision and curettage?
Pediatric cervicofacial NTM (REDCap raw export)

Run (PowerShell):
    cd "C:\\Users\\M338087.MFAD\\Atypical Myco\\Atypical_Myco_Analysis"
    python 12_curettage.py

Outputs go to folder "12_curettage" (created next to this script):
    curettage_results.xlsx   (all tables, one sheet each)
    curettage_results.txt    (console printout)
    fig1_cohort_flow.png
    fig2_curettage_outcomes.png
    fig3_curettage_vs_complete_excision.png
    fig4_next_step_after_failed_curettage.png
    fig5_odds_ratio_forest.png
    fig6_duration_of_disease.png

------------------------------------------------------------------------------------------
DEFINITIONS
------------------------------------------------------------------------------------------
Curettage instance : int_type = 3 AND int_inexc_type = 2 (incision and curettage)
Index curettage    : the patient's FIRST curettage instance (lowest redcap_repeat_instance)
Cohort             : >=1 curettage instance AND followup = 1
Excluded           : txfail missing on the index curettage
Success (cure)     : txfail = 0 on index curettage AND persistent_disease = 0
                     (txfail = 1 OR persistent_disease = 1 -> not cured;
                      txfail = 0 with persistent_disease blank -> not evaluable)
Re-intervention    : txfail_done = 2 ("new intervention") on the index curettage.
                     txfail = 0 -> no re-intervention; txfail = 1 with txfail_done = 1 (watchful
                     waiting) -> no re-intervention; txfail = 1 with txfail_done blank -> not evaluable.
Supplemental       : any later intervention recorded after the index curettage (antibiotics or
                     surgery), and any later complete excision. "Later" uses int_dt when both dates
                     exist, otherwise instance order.
Fistula            : comp___2 at last follow-up (any time during treatment, patient level).
                     Counted only when the follow-up form was filled (persistent_disease answered),
                     because REDCap exports unfilled checkboxes as 0. Not attributable to the
                     curettage itself.

COMPARISON WITH COMPLETE EXCISION (stats plan #4 group)
  Primary     : curettage cohort vs patients with complete excision (int_type = 4) and NO
                curettage instance (mutually exclusive groups). Index CE = first complete excision.
                Same success / re-intervention / fistula definitions, followup = 1.
  Sensitivity : FIRST surgical procedure (first int_type 3 or 4 instance) was curettage vs complete
                excision. Patients whose first surgery was another incomplete-excision type
                (I&D, FNA, biopsy, etc.) are excluded from this comparison.
  Tests       : Fisher's exact; OR (curettage vs complete excision) with Woolf 95% CI
                (Haldane +0.5 if a zero cell).

INSTANCE LEVEL (secondary): every curettage instance; success = txfail = 0, re-intervention =
  txfail_done = 2. Exact CIs ignore clustering of repeat procedures within a patient.

DURATION OF DISEASE: time_res = months from presentation to LAST KNOWN DISEASE IDENTIFICATION
  (patient level, whole treatment course; not time from the curettage to healing). Median (IQR),
  Mann-Whitney U: curettage vs complete excision; within curettage cured vs not cured and
  re-intervention vs none.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta, fisher_exact, mannwhitneyu

warnings.filterwarnings("ignore")

# ===================== SETTINGS =====================
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "IncidenceGeographicD_DATA_2026-12-06_1834.csv")
EXCLUDE_NONE_OF_ABOVE = True
PROC_CODE = 2                      # int_inexc_type: 2 = incision and curettage
PROC = "Curettage"                 # label used in tables and figures
PROC_LC = "curettage"              # label used mid-sentence
OUTDIR = os.path.join(HERE, "12_curettage")
os.makedirs(OUTDIR, exist_ok=True)
# ====================================================

INT_LABEL = {1: "Observation", 2: "Antibiotics", 3: "Incomplete excision/biopsy", 4: "Complete excision"}
INEXC = {1: "I&D", 2: "Incision & curettage", 3: "FNA", 4: "Incisional biopsy",
         5: "Excisional biopsy", 6: "Core needle biopsy", 7: "Selective neck dissection"}
GP, GC = PROC, "Complete excision"
COL = {GP: "#8172B3", GC: "#4C72B0"}
OUTCOMES = [("success", "Cure (txfail=0 AND no persistent disease)"),
            ("reintervention", "Re-intervention (txfail_done=2)"),
            ("fistula", "Fistula (comp___2)")]

out_lines = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s); out_lines.append(s)

num = lambda s: pd.to_numeric(s, errors="coerce")

def cp_ci(k, n, a=0.05):
    if n == 0: return (np.nan, np.nan)
    lo = 0.0 if k == 0 else beta.ppf(a/2, k, n-k+1)
    hi = 1.0 if k == n else beta.ppf(1-a/2, k+1, n-k)
    return lo*100, hi*100

def fmt(k, n):
    if n == 0: return "0/0"
    lo, hi = cp_ci(k, n)
    return f"{k}/{n} ({k/n*100:.1f}%; 95% CI {lo:.1f}-{hi:.1f})"

def rate_row(label, s):
    s = pd.Series(s, dtype=float); ev = s.dropna(); k, n = int(ev.sum()), len(ev); lo, hi = cp_ci(k, n)
    return {"Outcome": label, "Total": len(s), "Evaluable": n, "Event n": k,
            "%": round(k/n*100, 1) if n else np.nan,
            "95% CI low": round(lo, 1) if n else np.nan, "95% CI high": round(hi, 1) if n else np.nan,
            "n (%; 95% CI)": fmt(k, n), "Not evaluable": int(s.isna().sum())}

def or_woolf(a, b, c, d):
    corr = any(v == 0 for v in (a, b, c, d))
    if corr: a, b, c, d = a+.5, b+.5, c+.5, d+.5
    orr = (a*d)/(b*c); se = np.sqrt(1/a + 1/b + 1/c + 1/d)
    return orr, np.exp(np.log(orr) - 1.96*se), np.exp(np.log(orr) + 1.96*se), corr

def compare(a_df, b_df, col, label, comparison):
    a = a_df[col].dropna(); b = b_df[col].dropna()
    ka, na, kb, nb = int(a.sum()), len(a), int(b.sum()), len(b)
    if na and nb:
        orr, lo, hi, corr = or_woolf(ka, na-ka, kb, nb-kb)
        pv = fisher_exact([[ka, na-ka], [kb, nb-kb]])[1]
    else:
        orr = lo = hi = pv = np.nan; corr = False
    return {"Comparison": comparison, "Outcome": label, GP: fmt(ka, na), GC: fmt(kb, nb),
            "Proc n": ka, "Proc N": na, "Proc %": round(ka/na*100, 1) if na else np.nan,
            "CE n": kb, "CE N": nb, "CE %": round(kb/nb*100, 1) if nb else np.nan,
            f"OR ({PROC} vs CE)": round(orr, 3) if pd.notna(orr) else np.nan,
            "95% CI low": round(lo, 3) if pd.notna(lo) else np.nan,
            "95% CI high": round(hi, 3) if pd.notna(hi) else np.nan,
            "Haldane correction": corr, "Fisher p": round(pv, 4) if pd.notna(pv) else np.nan}

# ======================= LOAD =======================
d = pd.read_csv(DATA, low_memory=False)
d["record_id"] = d["record_id"].astype(str)
base = d[d["redcap_repeat_instrument"].isna()].drop_duplicates("record_id").copy()
p(f"Records (non-repeating rows): {len(base)}")
if EXCLUDE_NONE_OF_ABOVE:
    inc = [c for c in base if c.startswith("inclusion_criteria___") and c != "inclusion_criteria___10"]
    only_none = num(base["inclusion_criteria___10"]).eq(1) & base[inc].apply(num).fillna(0).sum(1).eq(0)
    p(f"Excluded 'None of the above' only: {int(only_none.sum())}")
    base = base[~only_none]
base = base.set_index("record_id", drop=False)
for c in ["followup", "persistent_disease", "time_res", "comp___2"]:
    base[c] = num(base[c])

iv = d[d["redcap_repeat_instrument"].eq("interventionsmanagement") & d["record_id"].isin(base.index)].copy()
for c in ["int_type", "int_inexc_type", "txfail", "txfail_done", "redcap_repeat_instance"]:
    iv[c] = num(iv[c])
iv = iv[iv["int_type"].isin([1, 2, 3, 4])].drop(
    columns=[c for c in ["followup", "persistent_disease", "time_res", "comp___2"] if c in iv])
iv = iv.sort_values(["record_id", "redcap_repeat_instance"]).reset_index(drop=True)
iv["seq"] = iv.groupby("record_id").cumcount() + 1
iv["int_dt_parsed"] = pd.to_datetime(iv["int_dt"], errors="coerce")
iv["is_proc"] = iv["int_type"].eq(3) & iv["int_inexc_type"].eq(PROC_CODE)
iv["is_ce"] = iv["int_type"].eq(4)
iv["label"] = np.where(iv["int_type"].eq(3),
                       iv["int_inexc_type"].map(INEXC).fillna("Incomplete excision (type not recorded)"),
                       iv["int_type"].map(INT_LABEL))
iv["next_int"] = iv.groupby("record_id")["label"].shift(-1).fillna("No further intervention recorded")

p("\nIncomplete-excision (int_type=3) instances by type:")
p(iv.loc[iv["int_type"].eq(3), "label"].value_counts().to_string())

def later(row, types):
    """Any intervention of `types` after this row: int_dt if both dates exist, else instance order."""
    o = iv[(iv["record_id"] == row["record_id"]) & (iv["seq"] != row["seq"]) & iv["int_type"].isin(types)]
    if o.empty: return False
    d0 = row["int_dt_parsed"]
    by_date = o["int_dt_parsed"].notna() & pd.notna(d0)
    is_later = (by_date & (o["int_dt_parsed"] > d0)) | (~by_date & (o["seq"] > row["seq"]))
    return bool(is_later.any())

def index_table(mask):
    """Patient-level table built from each patient's FIRST instance matching mask."""
    idx = iv[mask].drop_duplicates("record_id").copy()
    idx["any_later_procedure"] = [later(r, (2, 3, 4)) for _, r in idx.iterrows()]
    idx["later_complete_excision"] = [later(r, (4,)) for _, r in idx.iterrows()]
    t = idx.set_index("record_id")[["seq", "redcap_repeat_instance", "int_dt", "int_type", "label", "txfail",
                                    "txfail_done", "next_int", "any_later_procedure", "later_complete_excision"]]
    t["n_matching_instances"] = iv[mask].groupby("record_id").size()
    t = t.join(base[["followup", "persistent_disease", "time_res", "comp___2"]])
    t["success"] = np.nan
    t.loc[t["txfail"].eq(1) | t["persistent_disease"].eq(1), "success"] = 0
    t.loc[t["txfail"].eq(0) & t["persistent_disease"].eq(0), "success"] = 1
    t.loc[t["txfail"].isna(), "success"] = np.nan
    t["reintervention"] = np.select(
        [t["txfail"].eq(0), t["txfail"].eq(1) & t["txfail_done"].eq(2), t["txfail"].eq(1) & t["txfail_done"].eq(1)],
        [0.0, 1.0, 0.0], default=np.nan)
    t["fistula"] = np.where(t["persistent_disease"].notna(), t["comp___2"].fillna(0), np.nan)
    t["any_later_procedure"] = t["any_later_procedure"].astype(float)
    t["later_complete_excision"] = t["later_complete_excision"].astype(float)
    return t

# ======================= CURETTAGE COHORT =======================
p("\n" + "="*80 + f"\n{PROC.upper()} EFFECTIVENESS (index = first {PROC_LC})\n" + "="*80)
pr_all = index_table(iv["is_proc"])
pr_fu = pr_all[pr_all["followup"].eq(1)]
pr_an = pr_fu[pr_fu["txfail"].notna()].copy()
flow = pd.DataFrame([
    ("Eligible patients", len(base)),
    (f"Patients with >=1 {PROC_LC} (int_type=3, int_inexc_type={PROC_CODE})", len(pr_all)),
    ("  ...with followup = 1 (cohort)", len(pr_fu)),
    (f"  Excluded: txfail missing on index {PROC_LC}", int(pr_fu["txfail"].isna().sum())),
    ("  Analyzable", len(pr_an)),
    (f"  Patients with >1 {PROC_LC}", int((pr_an["n_matching_instances"] > 1).sum())),
    (f"  Index {PROC_LC} was the first intervention", int(pr_an["seq"].eq(1).sum())),
], columns=["Step", "n"])
p(flow.to_string(index=False))
if len(pr_an) < 10:
    p(f"*** WARNING: only {len(pr_an)} analyzable patient(s); percentages are very imprecise. ***")

pr_out = pd.DataFrame([
    rate_row(OUTCOMES[0][1], pr_an["success"]),
    rate_row(f"Index {PROC_LC} not failed (txfail=0 only)", 1 - pr_an["txfail"]),
    rate_row(OUTCOMES[1][1], pr_an["reintervention"]),
    rate_row("Supplemental: any later intervention recorded (abx or surgery)", pr_an["any_later_procedure"]),
    rate_row("Supplemental: later complete excision", pr_an["later_complete_excision"]),
    rate_row(OUTCOMES[2][1], pr_an["fistula"]),
])
p(f"\nOutcomes after {PROC_LC} (exact Clopper-Pearson 95% CI):"); p(pr_out.to_string(index=False))
p(f"Failed {PROC_LC} with txfail_done blank (re-intervention not evaluable): "
  f"{int((pr_an['txfail'].eq(1) & pr_an['txfail_done'].isna()).sum())}")
p("Fistula: patient-level comp___2, any time during treatment; cannot be attributed to the "
  f"{PROC_LC} alone.")

failed = pr_an[pr_an["txfail"].eq(1)]
done_tab = failed["txfail_done"].map({1: "Watchful waiting", 2: "New intervention"}).fillna(
    "Not documented").value_counts().rename_axis(f"What was done after failed {PROC_LC} (txfail_done)").reset_index(name="n")
next_tab = failed["next_int"].value_counts().rename_axis(
    f"Next recorded intervention after failed {PROC_LC}").reset_index(name="n")
p("\n" + done_tab.to_string(index=False)); p("\n" + next_tab.to_string(index=False))

# ======================= INSTANCE LEVEL =======================
p("\n" + "="*80 + f"\nINSTANCE LEVEL: every {PROC_LC} instance\n" + "="*80)
inst = iv[iv["is_proc"]].copy()
inst["inst_success"] = 1 - inst["txfail"]
inst["inst_reint"] = np.select([inst["txfail"].eq(0), inst["txfail"].eq(1) & inst["txfail_done"].eq(2),
                                inst["txfail"].eq(1) & inst["txfail_done"].eq(1)], [0.0, 1.0, 0.0], default=np.nan)
inst["proc_number"] = inst.groupby("record_id").cumcount() + 1
inst_tab = pd.DataFrame([rate_row(f"All {PROC_LC} instances: not failed (txfail=0)", inst["inst_success"]),
                         rate_row(f"All {PROC_LC} instances: re-intervention (txfail_done=2)", inst["inst_reint"]),
                         rate_row(f"1st {PROC_LC}: not failed", inst.loc[inst["proc_number"].eq(1), "inst_success"]),
                         rate_row(f"Repeat {PROC_LC} (2nd+): not failed", inst.loc[inst["proc_number"].gt(1), "inst_success"])])
inst_tab.insert(1, "Patients", [inst["record_id"].nunique()] * 2 +
                [inst.loc[inst["proc_number"].eq(1), "record_id"].nunique(),
                 inst.loc[inst["proc_number"].gt(1), "record_id"].nunique()])
p(inst_tab.to_string(index=False))

# ======================= COMPARISON WITH COMPLETE EXCISION =======================
p("\n" + "="*80 + "\nCOMPARISON WITH COMPLETE EXCISION\n" + "="*80)
proc_ids = set(iv.loc[iv["is_proc"], "record_id"])
ce_all = index_table(iv["is_ce"] & ~iv["record_id"].isin(proc_ids))
ce_an = ce_all[ce_all["followup"].eq(1) & ce_all["txfail"].notna()].copy()
p(f"Primary: {PROC_LC} analyzable n={len(pr_an)} vs complete excision (never had {PROC_LC}) "
  f"analyzable n={len(ce_an)} (CE patients without {PROC_LC}: {len(ce_all)}; "
  f"followup=1: {int(ce_all['followup'].eq(1).sum())})")

surg = iv[iv["int_type"].isin([3, 4])]
first_surg = surg.drop_duplicates("record_id")
fs_pr = index_table(iv.index.isin(first_surg[first_surg["is_proc"]].index))
fs_ce = index_table(iv.index.isin(first_surg[first_surg["is_ce"]].index))
fs_pr = fs_pr[fs_pr["followup"].eq(1) & fs_pr["txfail"].notna()]
fs_ce = fs_ce[fs_ce["followup"].eq(1) & fs_ce["txfail"].notna()]
p(f"Sensitivity (first surgery): {PROC_LC} first n={len(fs_pr)} vs complete excision first n={len(fs_ce)}; "
  f"first surgery was another incomplete-excision type (excluded): "
  f"{int((~first_surg['is_proc'] & ~first_surg['is_ce']).sum())}")

comp_rows = []
for nm, a_df, b_df in [(f"Primary: {PROC} vs CE (never had {PROC_LC})", pr_an, ce_an),
                       (f"Sensitivity: first surgery {PROC_LC} vs CE", fs_pr, fs_ce)]:
    for col, lbl in OUTCOMES:
        comp_rows.append(compare(a_df, b_df, col, lbl, nm))
comp = pd.DataFrame(comp_rows)
ORC = f"OR ({PROC} vs CE)"
p(comp.drop(columns=["Proc n", "Proc N", "CE n", "CE N"]).to_string(index=False))

# ======================= DURATION OF DISEASE (time_res) =======================
def med_iqr(x):
    x = pd.Series(x).dropna()
    if not len(x): return "n=0"
    return (f"n={len(x)}, median {x.median():.1f} mo (IQR {x.quantile(.25):.1f}-{x.quantile(.75):.1f}), "
            f"range {x.min():.1f}-{x.max():.1f}")

def mw(a, b):
    a, b = pd.Series(a).dropna(), pd.Series(b).dropna()
    return mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan

p("\n" + "="*80 + "\nDURATION OF DISEASE (time_res: presentation -> last known disease identification, months)\n" + "="*80)
t_pr = pr_an["time_res"].dropna()
t_ce = ce_an["time_res"].dropna()
t_cured = pr_an.loc[pr_an["success"].eq(1), "time_res"].dropna()
t_notcured = pr_an.loc[pr_an["success"].eq(0), "time_res"].dropna()
t_reint = pr_an.loc[pr_an["reintervention"].eq(1), "time_res"].dropna()
t_noreint = pr_an.loc[pr_an["reintervention"].eq(0), "time_res"].dropna()
p_pr_ce, p_cure, p_reint = mw(t_pr, t_ce), mw(t_cured, t_notcured), mw(t_reint, t_noreint)
ptxt = lambda v: f"p={v:.4f}" if pd.notna(v) else "not testable"
tr_tab = pd.DataFrame([
    {"Group": f"{PROC} (all analyzable)", "Summary": med_iqr(t_pr)},
    {"Group": f"Complete excision, never had {PROC}", "Summary": med_iqr(t_ce)},
    {"Group": f"  {PROC} vs complete excision (Mann-Whitney U)", "Summary": ptxt(p_pr_ce)},
    {"Group": f"{PROC}: cured", "Summary": med_iqr(t_cured)},
    {"Group": f"{PROC}: not cured", "Summary": med_iqr(t_notcured)},
    {"Group": "  Cured vs not cured (Mann-Whitney U)", "Summary": ptxt(p_cure)},
    {"Group": f"{PROC}: re-intervention", "Summary": med_iqr(t_reint)},
    {"Group": f"{PROC}: no re-intervention", "Summary": med_iqr(t_noreint)},
    {"Group": "  Re-intervention vs none (Mann-Whitney U)", "Summary": ptxt(p_reint)},
])
p(tr_tab.to_string(index=False))
p(f"time_res blank: {PROC} {int(pr_an['time_res'].isna().sum())} of {len(pr_an)}; "
  f"complete excision {int(ce_an['time_res'].isna().sum())} of {len(ce_an)}")
p(f"Note: time_res is patient-level and covers the whole treatment course, not time from the {PROC_LC} to healing.")

flow = pd.concat([flow, pd.DataFrame([
    (f"Comparator: complete excision, never had {PROC_LC}", len(ce_all)),
    ("  ...followup = 1 and txfail present", len(ce_an))], columns=["Step", "n"])], ignore_index=True)

# ======================= FIGURES =======================
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUTDIR, name), dpi=300); plt.close(fig); print(f"  saved {name}")

# Fig 1 cohort flow
f = flow.iloc[::-1]
fig, ax = plt.subplots(figsize=(9, 4.2))
ax.barh(range(len(f)), f["n"], color="#4C72B0")
for i, n in enumerate(f["n"]): ax.text(n, i, f" {n}", va="center", fontsize=9)
ax.set_yticks(range(len(f)), [s.strip() for s in f["Step"]], fontsize=8)
ax.set_xlabel("Patients (n)"); ax.set_title(f"{PROC} analysis: cohort (steps are not additive)")
save(fig, "fig1_cohort_flow.png")

# Fig 2 outcomes
o = pr_out.drop(index=1).reset_index(drop=True)
cols = ["#55A868", "#C44E52", "#DD8452", "#8172B3", "#937860"]
fig, ax = plt.subplots(figsize=(9, 3.6))
for i, r in o.iterrows():
    if not r["Evaluable"]:
        ax.text(1, i, "n=0", va="center"); continue
    pc, lo, hi = r["%"], r["95% CI low"], r["95% CI high"]
    ax.barh(i, pc, color=cols[i], height=0.55, xerr=[[pc-lo], [hi-pc]], capsize=4)
    ax.text(hi + 1, i, f"{int(r['Event n'])}/{int(r['Evaluable'])} ({pc:.1f}%)", va="center", fontsize=9)
ax.set_yticks(range(len(o)), [s.replace("Supplemental: ", "") for s in o["Outcome"]], fontsize=8)
ax.invert_yaxis(); ax.set_xlim(0, 125); ax.set_xlabel("Patients (%), exact 95% CI")
ax.set_title(f"Outcomes after incision and curettage (N={len(pr_an)}, followup=1)")
save(fig, "fig2_curettage_outcomes.png")

# Fig 3 vs complete excision (primary)
cp_ = comp[comp["Comparison"].str.startswith("Primary")].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9, 4)); x = np.arange(len(cp_)); w = 0.38
for j, (g_, kc, nc) in enumerate([(GP, "Proc n", "Proc N"), (GC, "CE n", "CE N")]):
    ks, nn = cp_[kc].to_numpy(int), cp_[nc].to_numpy(int)
    pcs = np.where(nn > 0, ks / np.maximum(nn, 1) * 100, 0)
    ci = np.array([cp_ci(k, n) if n else (0, 0) for k, n in zip(ks, nn)])
    ax.bar(x + (j - .5) * w, pcs, w, color=COL[g_], label=g_,
           yerr=[np.clip(pcs - ci[:, 0], 0, None), np.clip(ci[:, 1] - pcs, 0, None)], capsize=3)
    for i in range(len(cp_)):
        ax.text(x[i] + (j - .5) * w, ci[i, 1] + 2, f"{ks[i]}/{nn[i]}", ha="center", fontsize=8)
ax.set_xticks(x, [f"{lbl.split(' (')[0]}\nFisher p={pv}" for lbl, pv in zip(cp_["Outcome"], cp_["Fisher p"])])
ax.set_ylim(0, 115); ax.set_ylabel("Patients (%), exact 95% CI"); ax.legend(frameon=False)
ax.set_title(f"{PROC} vs complete excision (primary comparison)")
save(fig, "fig3_curettage_vs_complete_excision.png")

# Fig 4 next step after failed curettage
nt = next_tab.iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 0.45 * max(len(nt), 2) + 1.4))
if len(nt):
    ax.barh(nt.iloc[:, 0], nt["n"], color="#C44E52")
    for i, n in enumerate(nt["n"]): ax.text(n, i, f" {n}", va="center")
ax.set_xlabel("Patients (n)"); ax.set_title(f"Next recorded intervention after a failed {PROC_LC} (N={len(failed)})")
save(fig, "fig4_next_step_after_failed_curettage.png")

# Fig 5 OR forest
fr = comp.dropna(subset=[ORC]).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9, 0.5 * max(len(fr), 2) + 1.6))
for i, r in fr.iterrows():
    ax.plot([r["95% CI low"], r["95% CI high"]], [i, i], color="black")
    ax.plot(r[ORC], i, "s", color="#8172B3" if r["Comparison"].startswith("Primary") else "#999999", ms=7)
    ax.text(1.01, i, f"{r[ORC]:.2f} ({r['95% CI low']:.2f}-{r['95% CI high']:.2f}), p={r['Fisher p']}",
            transform=ax.get_yaxis_transform(), va="center", fontsize=7)
ax.axvline(1, ls="--", color="grey"); ax.set_xscale("log")
ax.set_yticks(range(len(fr)), [f"{r['Comparison'].split(':')[0]} | {r['Outcome'].split(' (')[0]}" for _, r in fr.iterrows()],
              fontsize=8)
ax.invert_yaxis(); ax.set_xlabel(f"Odds ratio, {PROC_LC} vs complete excision (log scale)")
ax.set_title(f"{PROC} vs complete excision: odds ratios")
save(fig, "fig5_odds_ratio_forest.png")

# Fig 6 duration of disease: (A) vs complete excision, (B) cured vs not cured
fig, axs = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
rng = np.random.default_rng(1)
panels = [
    (axs[0], [(GP, t_pr, COL[GP]), (GC, t_ce, COL[GC])],
     f"A. {PROC} vs complete excision\nMann-Whitney " + ptxt(p_pr_ce)),
    (axs[1], [("Cured", t_cured, "#55A868"), ("Not cured", t_notcured, "#C44E52")],
     f"B. {PROC} patients: cured vs not cured\nMann-Whitney " + ptxt(p_cure)),
]
for ax, groups, title in panels:
    data = [x.to_numpy() if len(x) else np.array([np.nan]) for _, x, _ in groups]
    bp = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=False)
    for patch, (_, _, c_) in zip(bp["boxes"], groups):
        patch.set_facecolor(c_); patch.set_alpha(0.5)
    for i, (_, x, c_) in enumerate(groups, start=1):
        ax.scatter(i + rng.uniform(-0.12, 0.12, len(x)), x, s=10, color=c_, alpha=0.7, zorder=3)
    ax.set_xticks([1, 2], [f"{g_} (n={len(x)})" for g_, x, _ in groups])
    ax.set_title(title, fontsize=10)
axs[0].set_ylabel("time_res (months)")
fig.suptitle("Duration of disease: presentation to last known disease identification", fontsize=11)
save(fig, "fig6_duration_of_disease.png")

# ======================= SAVE =======================
notes = pd.DataFrame({"Note": [l.strip() for l in __doc__.strip().splitlines() if l.strip()]})
with pd.ExcelWriter(os.path.join(OUTDIR, "curettage_results.xlsx")) as w:
    for name, df_ in [("Cohort flow", flow), ("Curettage outcomes", pr_out), ("After failed curettage", done_tab),
                      ("Next after failed curettage", next_tab), ("Instance level", inst_tab),
                      ("Curettage vs complete excision", comp), ("Duration of disease", tr_tab),
                      ("Curettage patient list", pr_all.reset_index().rename(columns={"index": "record_id"})),
                      ("CE comparator list", ce_all.reset_index().rename(columns={"index": "record_id"})),
                      ("Definitions", notes)]:
        df_.to_excel(w, sheet_name=name[:31], index=False)
with open(os.path.join(OUTDIR, "curettage_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines))
print(f"\nAll results + 6 figures saved in: {OUTDIR}")
