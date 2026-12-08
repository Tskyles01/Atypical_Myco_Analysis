"""
Stats plan #7 - Efficacy of observation alone (spontaneous resolution)
Pediatric cervicofacial NTM (REDCap raw export)

Run (PowerShell):
    cd "C:\\Users\\M338087.MFAD\\Atypical Myco\\Atypical_Myco_Analysis"
    python 09_observation_alone.py

Outputs go to folder "09_observation_alone" (created next to this script):
    observation_results.xlsx   (all tables, one sheet each)
    observation_results.txt    (console printout)
    fig1_cohort_flow.png
    fig2_success_observation.png
    fig3_observation_length_time_res.png
    fig4_failure_types.png
    fig5_next_step_after_observation.png

------------------------------------------------------------------------------------------
DEFINITIONS
------------------------------------------------------------------------------------------
PRIMARY (per stats plan)
  Cohort     : int_type = 1 is the ONLY intervention instance AND followup = 1
  Excluded   : any instance with int_type in (2,3,4)  (counted and reported)
  Success    : txfail = 0 AND persistent_disease = 0  -> % with exact (Clopper-Pearson) 95% CI
  Describe   : int_clinobs_length (weeks), time_res (months), median (IQR);
               int_clinobs_rat, txfail_spec___*, txfail_done (verbatim / counts)

SECONDARY (descriptive; observation is uncommon in this dataset)
  S1 Observation as FIRST intervention (any later treatment allowed), followup = 1
       Success = txfail = 0 on the observation instance AND persistent_disease = 0
  S2 EVERY observation instance (instance level, any position in the treatment sequence)
       Instance success = txfail = 0. Split by: first intervention vs after prior treatment.
  S3 Watchful waiting after a FAILED intervention (txfail_done = 1 on any instance):
       describe txfail_watch (free text) - another form of observation without new treatment.

NOTES
  - Observation instances have no int_dt in REDCap, so order = redcap_repeat_instance.
  - "Next step" = the next intervention instance by instance number.
  - time_res = months from presentation to LAST KNOWN DISEASE IDENTIFICATION, not time to cure.
  - int_clinobs_length is in WEEKS (codebook).
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta

warnings.filterwarnings("ignore")

# ===================== SETTINGS =====================
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "IncidenceGeographicD_DATA_2026-12-06_1834.csv")
EXCLUDE_NONE_OF_ABOVE = True
OUTDIR = os.path.join(HERE, "09_observation_alone")
os.makedirs(OUTDIR, exist_ok=True)
# ====================================================

INT_LABEL = {1: "Observation", 2: "Antibiotics", 3: "Incomplete excision/biopsy", 4: "Complete excision"}
SPEC = {"txfail_spec___1": "Progression of LAD size", "txfail_spec___2": "Progression of fistula",
        "txfail_spec___3": "Progression of discoloration", "txfail_spec___4": "Overall lack of improvement",
        "txfail_spec___5": "New LAD", "txfail_spec___99": "Other"}
DONE = {1: "Watchful waiting", 2: "New intervention"}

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
    if n == 0: return "0/0 (not estimable)"
    lo, hi = cp_ci(k, n)
    return f"{k}/{n} ({k/n*100:.1f}%; 95% CI {lo:.1f}-{hi:.1f})"

def med_iqr(x, unit=""):
    x = pd.Series(x).dropna()
    if not len(x): return "n=0"
    return (f"n={len(x)}, median {x.median():.1f}{unit} (IQR {x.quantile(.25):.1f}-{x.quantile(.75):.1f}), "
            f"range {x.min():.1f}-{x.max():.1f}")

def rate_row(label, s):
    s = pd.Series(s, dtype=float); ev = s.dropna(); k, n = int(ev.sum()), len(ev); lo, hi = cp_ci(k, n)
    return {"Group": label, "Total": len(s), "Evaluable": n, "Success n": k,
            "Success %": round(k/n*100, 1) if n else np.nan,
            "95% CI low": round(lo, 1) if n else np.nan, "95% CI high": round(hi, 1) if n else np.nan,
            "n (%; 95% CI)": fmt(k, n), "Not evaluable": int(s.isna().sum())}

def composite(tx, pdz):
    tx, pdz = pd.Series(tx), pd.Series(pdz)
    out = pd.Series(np.nan, index=tx.index)
    out[(tx == 1) | (pdz == 1)] = 0
    out[(tx == 0) & (pdz == 0)] = 1
    out[tx.isna()] = np.nan
    return out

def spec_text(r):
    items = [lbl for c, lbl in SPEC.items() if c in r and num(pd.Series([r[c]])).iloc[0] == 1]
    if pd.notna(r.get("txfail_spec_oth")) and str(r.get("txfail_spec_oth")).strip():
        items.append(f"Other: {str(r['txfail_spec_oth']).strip()}")
    return "; ".join(items)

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
for c in ["followup", "persistent_disease", "time_res"]:
    base[c] = num(base[c])

iv = d[d["redcap_repeat_instrument"].eq("interventionsmanagement") & d["record_id"].isin(base.index)].copy()
for c in ["int_type", "txfail", "txfail_done", "redcap_repeat_instance", "int_clinobs_length"] + list(SPEC):
    if c in iv: iv[c] = num(iv[c])
iv = iv[iv["int_type"].isin([1, 2, 3, 4])].drop(
    columns=[c for c in ["followup", "persistent_disease", "time_res"] if c in iv])
iv = iv.sort_values(["record_id", "redcap_repeat_instance"]).reset_index(drop=True)
iv["seq"] = iv.groupby("record_id").cumcount() + 1
iv["n_int"] = iv.groupby("record_id")["seq"].transform("max")
iv["next_int"] = iv.groupby("record_id")["int_type"].shift(-1).map(INT_LABEL).fillna("No further intervention recorded")
iv["prev_int"] = iv.groupby("record_id")["int_type"].shift(1).map(INT_LABEL).fillna("None (first intervention)")
iv["failure_type"] = iv.apply(spec_text, axis=1)
iv["txfail_done_lbl"] = iv["txfail_done"].map(DONE)
iv = iv.join(base[["followup", "persistent_disease", "time_res"]], on="record_id")

types = iv.groupby("record_id")["int_type"].apply(set)
ever_obs = types[types.apply(lambda s: 1 in s)].index
obs_only = types[types.apply(lambda s: s == {1})].index
obs_plus = types[types.apply(lambda s: 1 in s and bool(s & {2, 3, 4}))].index

# ======================= PRIMARY =======================
p("\n" + "="*80 + "\nPRIMARY: OBSERVATION AS THE ONLY INTERVENTION (spontaneous resolution)\n" + "="*80)
pt_obs_only = base.loc[base.index.isin(obs_only)].copy()
oo_inst = iv[iv["record_id"].isin(obs_only)].copy()
pt_obs_only["n_obs_instances"] = oo_inst.groupby("record_id").size()
# if >1 observation instance: failure if ANY instance txfail = 1; missing if any blank and none 1
def all_tx(s):
    if (s == 1).any(): return 1.0
    if s.notna().all(): return 0.0
    return np.nan
pt_obs_only["txfail_obs"] = oo_inst.groupby("record_id")["txfail"].apply(all_tx)
prim = pt_obs_only[pt_obs_only["followup"].eq(1)].copy()
prim["success"] = composite(prim["txfail_obs"], prim["persistent_disease"])

flow = pd.DataFrame([
    ("Eligible patients", len(base)),
    ("Patients with >=1 recorded intervention", iv["record_id"].nunique()),
    ("Patients with >=1 observation instance (int_type=1)", len(ever_obs)),
    ("  Excluded: observation + antibiotics/surgery (int_type 2/3/4)", len(obs_plus)),
    ("  Observation was the ONLY intervention", len(obs_only)),
    ("    ...without followup = 1 (excluded)", int(pt_obs_only["followup"].ne(1).sum())),
    ("    ...with followup = 1 (PRIMARY COHORT)", len(prim)),
    ("    Excluded: txfail missing", int(prim["txfail_obs"].isna().sum())),
    ("    Analyzable for success", int(prim["success"].notna().sum())),
], columns=["Step", "n"])
p(flow.to_string(index=False))
excl = pd.DataFrame({"Patients excluded for additional treatment": [len(obs_plus)],
                     "  received antibiotics": [int(types.loc[obs_plus].apply(lambda s: 2 in s).sum())],
                     "  received incomplete excision/biopsy": [int(types.loc[obs_plus].apply(lambda s: 3 in s).sum())],
                     "  received complete excision": [int(types.loc[obs_plus].apply(lambda s: 4 in s).sum())]}).T
excl.columns = ["n"]; p("\n" + excl.to_string())

prim_rate = pd.DataFrame([rate_row("Observation only, followup=1 (txfail=0 AND persistent_disease=0)", prim["success"])])
p("\nSpontaneous resolution with observation alone (exact 95% CI):"); p(prim_rate.to_string(index=False))
if prim["success"].notna().sum() < 10:
    p(f"*** WARNING: only {int(prim['success'].notna().sum())} analyzable patient(s). "
      f"The percentage is not a meaningful estimate; report as a case count. ***")
prim_desc = pd.DataFrame([
    {"Measure": "Observation length (int_clinobs_length, weeks)", "Summary": med_iqr(oo_inst.loc[oo_inst["record_id"].isin(prim.index), "int_clinobs_length"], " wk")},
    {"Measure": "time_res (months, presentation -> last known disease)", "Summary": med_iqr(prim["time_res"], " mo")},
    {"Measure": "time_res, successes only", "Summary": med_iqr(prim.loc[prim["success"].eq(1), "time_res"], " mo")},
])
p(prim_desc.to_string(index=False))
prim_list = oo_inst[["record_id", "redcap_repeat_instance", "followup", "txfail", "persistent_disease", "time_res",
                     "int_clinobs_length", "int_clinobs_rat", "failure_type", "txfail_done_lbl", "txfail_watch"]].copy()
prim_list["in_primary_cohort"] = prim_list["record_id"].isin(prim.index)
prim_list["success"] = prim_list["record_id"].map(prim["success"])
p("\nAll observation-only patients (verbatim):"); p(prim_list.to_string(index=False))

# ======================= S1 OBSERVATION FIRST =======================
p("\n" + "="*80 + "\nS1: OBSERVATION AS FIRST INTERVENTION (later treatment allowed), followup = 1\n" + "="*80)
s1 = iv[iv["seq"].eq(1) & iv["int_type"].eq(1) & iv["followup"].eq(1)].copy()
s1["obs_success"] = 1 - s1["txfail"]
s1["composite"] = composite(s1["txfail"], s1["persistent_disease"])
s1["went_on_to"] = s1["record_id"].map(types).apply(
    lambda s: ", ".join(INT_LABEL[t] for t in sorted(s - {1})) if s - {1} else "Nothing (observation only)")
s1_rate = pd.DataFrame([rate_row("Observation instance success (txfail=0)", s1["obs_success"]),
                        rate_row("Composite (txfail=0 AND persistent_disease=0)", s1["composite"])])
p(s1_rate.to_string(index=False))
p("Observation length: " + med_iqr(s1["int_clinobs_length"], " wk"))
s1_list = s1[["record_id", "txfail", "persistent_disease", "composite", "int_clinobs_length", "int_clinobs_rat",
              "failure_type", "txfail_done_lbl", "next_int", "went_on_to", "time_res"]]
p(s1_list.to_string(index=False))

# ======================= S2 EVERY OBSERVATION INSTANCE =======================
p("\n" + "="*80 + "\nS2: EVERY OBSERVATION INSTANCE (instance level)\n" + "="*80)
ob = iv[iv["int_type"].eq(1)].copy()
ob["position"] = np.where(ob["seq"].eq(1), "First intervention", "After prior treatment")
ob["inst_success"] = 1 - ob["txfail"]
s2_rate = pd.DataFrame([rate_row("All observation instances", ob["inst_success"]),
                        rate_row("  First intervention", ob.loc[ob["position"].eq("First intervention"), "inst_success"]),
                        rate_row("  After prior treatment", ob.loc[ob["position"].eq("After prior treatment"), "inst_success"])])
s2_rate.insert(1, "Patients", [ob["record_id"].nunique(),
                               ob.loc[ob["position"].eq("First intervention"), "record_id"].nunique(),
                               ob.loc[ob["position"].eq("After prior treatment"), "record_id"].nunique()])
p(s2_rate.to_string(index=False))
s2_len = pd.DataFrame([{"Group": g_, "Observation length (weeks)": med_iqr(ob.loc[m_, "int_clinobs_length"], " wk"),
                        "time_res (months, patient-level)": med_iqr(ob.loc[m_].drop_duplicates("record_id")["time_res"], " mo")}
                       for g_, m_ in [("All", ob.index == ob.index),
                                      ("Success (txfail=0)", ob["txfail"].eq(0)),
                                      ("Failure (txfail=1)", ob["txfail"].eq(1)),
                                      ("First intervention", ob["position"].eq("First intervention")),
                                      ("After prior treatment", ob["position"].eq("After prior treatment"))]])
p(s2_len.to_string(index=False))

# rationale (verbatim)
rat = ob[["record_id", "redcap_repeat_instance", "position", "prev_int", "txfail", "int_clinobs_length",
          "int_clinobs_rat"]].copy()
rat["int_clinobs_rat"] = rat["int_clinobs_rat"].fillna("Not documented")
p(f"\nRationale for observation documented in {int((rat['int_clinobs_rat'] != 'Not documented').sum())} of {len(rat)} instances "
  "(verbatim list in Excel sheet 'Observation rationale').")

# failures
fail = ob[ob["txfail"].eq(1)].copy()
rows = []
for c, lbl in SPEC.items():
    k = int(fail[c].eq(1).sum()) if c in fail else 0
    rows.append({"Failure type (txfail_spec, check all)": lbl, "n": k, "N failed": len(fail),
                 "%": round(k/len(fail)*100, 1) if len(fail) else np.nan})
fail_spec = pd.DataFrame(rows)
p("\nFailed observation instances - type of failure:"); p(fail_spec.to_string(index=False))
done_tab = fail["txfail_done_lbl"].fillna("Not documented").value_counts().rename_axis("txfail_done").reset_index(name="n")
p("\nWhat was done with failure (txfail_done):"); p(done_tab.to_string(index=False))
next_tab = pd.crosstab(ob["next_int"], ob["txfail"].map({0: "Success", 1: "Failure"}).fillna("txfail missing"),
                       margins=True, margins_name="Total")
p("\nNext recorded intervention after each observation instance:"); p(next_tab.to_string())
fail_list = fail[["record_id", "redcap_repeat_instance", "position", "int_clinobs_length", "failure_type",
                  "txfail_done_lbl", "txfail_watch", "next_int", "persistent_disease"]]
p("\nFailed observation instances (detail):"); p(fail_list.to_string(index=False))

# ======================= S3 WATCHFUL WAITING AFTER FAILURE =======================
p("\n" + "="*80 + "\nS3: WATCHFUL WAITING AFTER A FAILED INTERVENTION (txfail_done = 1)\n" + "="*80)
ww = iv[iv["txfail_done"].eq(1)].copy()
ww["failed_intervention"] = ww["int_type"].map(INT_LABEL)
ww_tab = pd.crosstab(ww["failed_intervention"], ww["next_int"], margins=True, margins_name="Total")
p(f"Instances where failure was managed with watchful waiting: {len(ww)} in {ww['record_id'].nunique()} patients")
p(ww_tab.to_string())
p("Verbatim txfail_watch text in Excel sheet 'Watchful waiting after failure'.")
ww_list = ww[["record_id", "redcap_repeat_instance", "failed_intervention", "failure_type", "txfail_watch",
              "next_int", "persistent_disease"]]

# ======================= FIGURES =======================
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUTDIR, name), dpi=300); plt.close(fig); print(f"  saved {name}")

# Fig 1
fig, ax = plt.subplots(figsize=(9, 4.2))
f = flow.iloc[::-1]
ax.barh(range(len(f)), f["n"], color=["#55A868" if "PRIMARY" in s or "Analyzable" in s else "#4C72B0" for s in f["Step"]])
for i, n in enumerate(f["n"]): ax.text(n, i, f" {n}", va="center", fontsize=9)
ax.set_yticks(range(len(f)), [s.strip() for s in f["Step"]], fontsize=8); ax.set_xscale("symlog")
ax.set_xlabel("Patients (n, symlog scale)"); ax.set_title("Observation alone: cohort (steps are not additive)")
save(fig, "fig1_cohort_flow.png")

# Fig 2 success: primary + secondary
bars = [("Observation only\n(primary, patient)", prim_rate.iloc[0], "#55A868"),
        ("Observation first\n(composite, patient)", s1_rate.iloc[1], "#CCB974"),
        ("All observation\ninstances (txfail=0)", s2_rate.iloc[0], "#4C72B0"),
        ("  ...first intervention", s2_rate.iloc[1], "#8FAADC"),
        ("  ...after prior treatment", s2_rate.iloc[2], "#8FAADC")]
fig, ax = plt.subplots(figsize=(8.5, 4))
for i, (lbl, r, col) in enumerate(bars):
    if not r["Evaluable"]:
        ax.text(1, i, "n=0", va="center"); continue
    pc, lo, hi = r["Success %"], r["95% CI low"], r["95% CI high"]
    ax.barh(i, pc, color=col, height=0.55, xerr=[[pc - lo], [hi - pc]], capsize=4)
    ax.text(hi + 1, i, f"{int(r['Success n'])}/{int(r['Evaluable'])} ({pc:.1f}%)", va="center", fontsize=9)
ax.set_yticks(range(len(bars)), [b[0] for b in bars], fontsize=8); ax.invert_yaxis()
ax.set_xlim(0, 125); ax.set_xlabel("Success (%), exact 95% CI")
ax.set_title("Resolution with observation (very small numbers - interpret as case counts)")
save(fig, "fig2_success_observation.png")

# Fig 3 observation length + time_res
fig, axs = plt.subplots(1, 2, figsize=(9, 4))
rng = np.random.default_rng(1)
for ax, col, ylab, ttl in [(axs[0], "int_clinobs_length", "Observation length (weeks)", "Observation length"),
                           (axs[1], "time_res", "time_res (months)", "Presentation -> last known disease")]:
    src = ob if col == "int_clinobs_length" else ob.drop_duplicates("record_id")
    grp = [("Success", src[src["txfail"].eq(0)][col].dropna(), "#55A868"),
           ("Failure", src[src["txfail"].eq(1)][col].dropna(), "#C44E52")]
    for i, (lbl, x, c_) in enumerate(grp, start=1):
        ax.scatter(i + rng.uniform(-.1, .1, len(x)), x, color=c_, s=30, alpha=.8, zorder=3)
        if len(x): ax.hlines(x.median(), i - .25, i + .25, color="black", lw=2)
    ax.set_xticks([1, 2], [f"{g_} (n={len(x)})" for g_, x, _ in grp]); ax.set_xlim(.4, 2.6)
    ax.set_ylabel(ylab); ax.set_title(ttl, fontsize=10)
fig.suptitle("All observation instances (bar = median)", fontsize=11)
save(fig, "fig3_observation_length_time_res.png")

# Fig 4 failure types
fs = fail_spec.iloc[::-1]
fig, ax = plt.subplots(figsize=(7.5, 3.4))
ax.barh(fs["Failure type (txfail_spec, check all)"], fs["n"], color="#C44E52")
for i, (n, pc) in enumerate(zip(fs["n"], fs["%"])): ax.text(n, i, f" {n} ({pc}%)", va="center", fontsize=9)
ax.set_xlabel("Failed observation instances (n, check all that apply)")
ax.set_title(f"Why observation failed (N={len(fail)} failed instances)")
save(fig, "fig4_failure_types.png")

# Fig 5 next step
nt = pd.crosstab(ob["txfail"].map({0: "Observation succeeded", 1: "Observation failed"}).fillna("txfail missing"),
                 ob["next_int"])
pal = {"Antibiotics": "#DD8452", "Incomplete excision/biopsy": "#8172B3", "Complete excision": "#4C72B0",
       "Observation": "#CCB974", "No further intervention recorded": "#BBBBBB"}
fig, ax = plt.subplots(figsize=(9, 3)); left = np.zeros(len(nt))
for c_ in nt.columns:
    ax.barh(nt.index, nt[c_], left=left, color=pal.get(c_, "#777777"), label=c_)
    for i, v in enumerate(nt[c_]):
        if v: ax.text(left[i] + v/2, i, str(v), ha="center", va="center", fontsize=9)
    left += nt[c_].to_numpy()
ax.set_xlabel("Observation instances (n)"); ax.legend(fontsize=8, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
ax.set_title("Next recorded intervention after observation")
save(fig, "fig5_next_step_after_observation.png")

# ======================= SAVE =======================
notes = pd.DataFrame({"Note": [l.strip() for l in __doc__.strip().splitlines() if l.strip()]})
with pd.ExcelWriter(os.path.join(OUTDIR, "observation_results.xlsx")) as w:
    for name, df_, idx_ in [("Cohort flow", flow, False), ("Excluded (added treatment)", excl, True),
                            ("Primary success", prim_rate, False), ("Primary length & time_res", prim_desc, False),
                            ("Observation-only patients", prim_list, False),
                            ("S1 Observation first", s1_rate, False), ("S1 patient list", s1_list, False),
                            ("S2 All obs instances", s2_rate, False), ("S2 Length & time_res", s2_len, False),
                            ("Observation rationale", rat, False), ("Failure types", fail_spec, False),
                            ("txfail_done", done_tab, False), ("Next intervention", next_tab, True),
                            ("Failed obs detail", fail_list, False),
                            ("WW after failure summary", ww_tab, True), ("Watchful waiting after failure", ww_list, False),
                            ("Definitions", notes, False)]:
        df_.to_excel(w, sheet_name=name[:31], index=idx_)
with open(os.path.join(OUTDIR, "observation_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines))
print(f"\nAll results + 5 figures saved in: {OUTDIR}")
