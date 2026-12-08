"""
Stats plan #9 - How effective is incision and drainage (I&D)?
Pediatric cervicofacial NTM (REDCap raw export)

Run (PowerShell):
    cd "C:\\Users\\M338087.MFAD\\Atypical Myco\\Atypical_Myco_Analysis"
    python 11_incision_drainage.py

Outputs go to folder "11_incision_drainage" (created next to this script):
    id_results.xlsx   (all tables, one sheet each)
    id_results.txt    (console printout)
    fig1_cohort_flow.png
    fig2_id_outcomes.png
    fig3_id_vs_complete_excision.png
    fig4_next_step_after_failed_id.png
    fig5_odds_ratio_forest.png

------------------------------------------------------------------------------------------
DEFINITIONS
------------------------------------------------------------------------------------------
I&D instance     : int_type = 3 AND int_inexc_type = 1
Index I&D        : the patient's FIRST I&D instance (lowest redcap_repeat_instance)
Cohort           : >=1 I&D instance AND followup = 1
Excluded         : txfail missing on the index I&D
Success (cure)   : txfail = 0 on index I&D AND persistent_disease = 0
                   (txfail = 1 OR persistent_disease = 1 -> not cured;
                    txfail = 0 with persistent_disease blank -> not evaluable)
Re-intervention  : txfail_done = 2 ("new intervention") on the index I&D.
                   txfail = 0 -> no re-intervention; txfail = 1 with txfail_done = 1 (watchful
                   waiting) -> no re-intervention; txfail = 1 with txfail_done blank -> not evaluable.
Supplemental     : any later intervention recorded after the index I&D (antibiotics or surgery),
                   and any later complete excision. "Later" uses int_dt when both dates exist,
                   otherwise instance order.
Fistula          : comp___2 at last follow-up (any time during treatment, patient level).
                   Counted only when the follow-up form was filled (persistent_disease answered),
                   because REDCap exports unfilled checkboxes as 0. Not attributable to the I&D itself.

COMPARISON WITH COMPLETE EXCISION (stats plan #4 group)
  Primary     : I&D cohort vs patients with complete excision (int_type = 4) and NO I&D instance
                (mutually exclusive groups). Index CE = first complete-excision instance.
                Same success / re-intervention / fistula definitions, followup = 1.
  Sensitivity : FIRST surgical procedure (first int_type 3 or 4 instance) was I&D vs complete
                excision. Patients whose first surgery was another incomplete-excision type
                (FNA, biopsy, etc.) are excluded from this comparison.
  Tests       : Fisher's exact; OR (I&D vs complete excision) with Woolf 95% CI
                (Haldane +0.5 if a zero cell).

INSTANCE LEVEL (secondary): every I&D instance; success = txfail = 0, re-intervention =
  txfail_done = 2. Exact CIs ignore clustering of repeat I&Ds within a patient.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta, fisher_exact

warnings.filterwarnings("ignore")

# ===================== SETTINGS =====================
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "IncidenceGeographicD_DATA_2026-12-06_1834.csv")
EXCLUDE_NONE_OF_ABOVE = True
OUTDIR = os.path.join(HERE, "11_incision_drainage")
os.makedirs(OUTDIR, exist_ok=True)
# ====================================================

INT_LABEL = {1: "Observation", 2: "Antibiotics", 3: "Incomplete excision/biopsy", 4: "Complete excision"}
INEXC = {1: "I&D", 2: "Incision & curettage", 3: "FNA", 4: "Incisional biopsy",
         5: "Excisional biopsy", 6: "Core needle biopsy", 7: "Selective neck dissection"}
GI, GC = "I&D", "Complete excision"
COL = {GI: "#C44E52", GC: "#4C72B0"}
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
    return {"Comparison": comparison, "Outcome": label, GI: fmt(ka, na), GC: fmt(kb, nb),
            "I&D n": ka, "I&D N": na, "I&D %": round(ka/na*100, 1) if na else np.nan,
            "CE n": kb, "CE N": nb, "CE %": round(kb/nb*100, 1) if nb else np.nan,
            "OR (I&D vs CE)": round(orr, 3) if pd.notna(orr) else np.nan,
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
iv["is_id"] = iv["int_type"].eq(3) & iv["int_inexc_type"].eq(1)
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

# ======================= I&D COHORT =======================
p("\n" + "="*80 + "\nI&D EFFECTIVENESS (index = first I&D)\n" + "="*80)
id_all = index_table(iv["is_id"])
id_fu = id_all[id_all["followup"].eq(1)]
id_an = id_fu[id_fu["txfail"].notna()].copy()
flow = pd.DataFrame([
    ("Eligible patients", len(base)),
    ("Patients with >=1 I&D (int_type=3, int_inexc_type=1)", len(id_all)),
    ("  ...with followup = 1 (cohort)", len(id_fu)),
    ("  Excluded: txfail missing on index I&D", int(id_fu["txfail"].isna().sum())),
    ("  Analyzable", len(id_an)),
    ("  Patients with >1 I&D", int((id_an["n_matching_instances"] > 1).sum())),
    ("  Index I&D was the first intervention", int(id_an["seq"].eq(1).sum())),
], columns=["Step", "n"])
p(flow.to_string(index=False))

id_out = pd.DataFrame([
    rate_row(OUTCOMES[0][1], id_an["success"]),
    rate_row("Index I&D not failed (txfail=0 only)", 1 - id_an["txfail"]),
    rate_row(OUTCOMES[1][1], id_an["reintervention"]),
    rate_row("Supplemental: any later intervention recorded (abx or surgery)", id_an["any_later_procedure"]),
    rate_row("Supplemental: later complete excision", id_an["later_complete_excision"]),
    rate_row(OUTCOMES[2][1], id_an["fistula"]),
])
p("\nOutcomes after I&D (exact Clopper-Pearson 95% CI):"); p(id_out.to_string(index=False))
p(f"Failed I&D with txfail_done blank (re-intervention not evaluable): "
  f"{int((id_an['txfail'].eq(1) & id_an['txfail_done'].isna()).sum())}")
p("Fistula: patient-level comp___2, any time during treatment; I&D creates a drainage tract, "
  "so this cannot be attributed to the I&D alone.")

failed = id_an[id_an["txfail"].eq(1)]
done_tab = failed["txfail_done"].map({1: "Watchful waiting", 2: "New intervention"}).fillna(
    "Not documented").value_counts().rename_axis("What was done after failed I&D (txfail_done)").reset_index(name="n")
next_tab = failed["next_int"].value_counts().rename_axis("Next recorded intervention after failed I&D").reset_index(name="n")
p("\n" + done_tab.to_string(index=False)); p("\n" + next_tab.to_string(index=False))

# ======================= INSTANCE LEVEL =======================
p("\n" + "="*80 + "\nINSTANCE LEVEL: every I&D instance\n" + "="*80)
inst = iv[iv["is_id"]].copy()
inst["inst_success"] = 1 - inst["txfail"]
inst["inst_reint"] = np.select([inst["txfail"].eq(0), inst["txfail"].eq(1) & inst["txfail_done"].eq(2),
                                inst["txfail"].eq(1) & inst["txfail_done"].eq(1)], [0.0, 1.0, 0.0], default=np.nan)
inst["id_number"] = inst.groupby("record_id").cumcount() + 1
inst_tab = pd.DataFrame([rate_row("All I&D instances: not failed (txfail=0)", inst["inst_success"]),
                         rate_row("All I&D instances: re-intervention (txfail_done=2)", inst["inst_reint"]),
                         rate_row("1st I&D: not failed", inst.loc[inst["id_number"].eq(1), "inst_success"]),
                         rate_row("Repeat I&D (2nd+): not failed", inst.loc[inst["id_number"].gt(1), "inst_success"])])
inst_tab.insert(1, "Patients", [inst["record_id"].nunique()] * 2 +
                [inst.loc[inst["id_number"].eq(1), "record_id"].nunique(),
                 inst.loc[inst["id_number"].gt(1), "record_id"].nunique()])
p(inst_tab.to_string(index=False))

# ======================= COMPARISON WITH COMPLETE EXCISION =======================
p("\n" + "="*80 + "\nCOMPARISON WITH COMPLETE EXCISION\n" + "="*80)
id_ids = set(iv.loc[iv["is_id"], "record_id"])
ce_all = index_table(iv["is_ce"] & ~iv["record_id"].isin(id_ids))
ce_an = ce_all[ce_all["followup"].eq(1) & ce_all["txfail"].notna()].copy()
p(f"Primary: I&D analyzable n={len(id_an)} vs complete excision (no I&D ever) analyzable n={len(ce_an)} "
  f"(CE patients with no I&D: {len(ce_all)}; followup=1: {int(ce_all['followup'].eq(1).sum())})")

# sensitivity: first surgical procedure
surg = iv[iv["int_type"].isin([3, 4])]
first_surg = surg.drop_duplicates("record_id")
fs_id_mask = iv.index.isin(first_surg[first_surg["is_id"]].index)
fs_ce_mask = iv.index.isin(first_surg[first_surg["is_ce"]].index)
fs_id = index_table(fs_id_mask); fs_ce = index_table(fs_ce_mask)
fs_id = fs_id[fs_id["followup"].eq(1) & fs_id["txfail"].notna()]
fs_ce = fs_ce[fs_ce["followup"].eq(1) & fs_ce["txfail"].notna()]
p(f"Sensitivity (first surgery): I&D first n={len(fs_id)} vs complete excision first n={len(fs_ce)}; "
  f"first surgery was another incomplete-excision type (excluded): "
  f"{int((~first_surg['is_id'] & ~first_surg['is_ce']).sum())}")

comp_rows = []
for nm, a_df, b_df in [("Primary: I&D vs CE (no I&D)", id_an, ce_an),
                       ("Sensitivity: first surgery I&D vs CE", fs_id, fs_ce)]:
    for col, lbl in OUTCOMES:
        comp_rows.append(compare(a_df, b_df, col, lbl, nm))
comp = pd.DataFrame(comp_rows)
p(comp.drop(columns=["I&D n", "I&D N", "CE n", "CE N"]).to_string(index=False))

flow = pd.concat([flow, pd.DataFrame([
    ("Comparator: complete excision, never had I&D", len(ce_all)),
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
ax.set_xlabel("Patients (n)"); ax.set_title("I&D analysis: cohort (steps are not additive)")
save(fig, "fig1_cohort_flow.png")

# Fig 2 I&D outcomes
o = id_out.drop(index=1).reset_index(drop=True)
cols = ["#55A868", "#C44E52", "#DD8452", "#8172B3", "#937860"]
fig, ax = plt.subplots(figsize=(9, 3.6))
for i, r in o.iterrows():
    if not r["Evaluable"]: continue
    pc, lo, hi = r["%"], r["95% CI low"], r["95% CI high"]
    ax.barh(i, pc, color=cols[i], height=0.55, xerr=[[pc-lo], [hi-pc]], capsize=4)
    ax.text(hi + 1, i, f"{int(r['Event n'])}/{int(r['Evaluable'])} ({pc:.1f}%)", va="center", fontsize=9)
ax.set_yticks(range(len(o)), [s.replace("Supplemental: ", "") for s in o["Outcome"]], fontsize=8)
ax.invert_yaxis(); ax.set_xlim(0, 125); ax.set_xlabel("Patients (%), exact 95% CI")
ax.set_title(f"Outcomes after incision and drainage (N={len(id_an)}, followup=1)")
save(fig, "fig2_id_outcomes.png")

# Fig 3 I&D vs complete excision (primary)
cp_ = comp[comp["Comparison"].str.startswith("Primary")].reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9, 4)); x = np.arange(len(cp_)); w = 0.38
for j, (g_, kc, nc) in enumerate([(GI, "I&D n", "I&D N"), (GC, "CE n", "CE N")]):
    ks, nn = cp_[kc].to_numpy(int), cp_[nc].to_numpy(int)
    pcs = np.where(nn > 0, ks / np.maximum(nn, 1) * 100, 0)
    ci = np.array([cp_ci(k, n) if n else (0, 0) for k, n in zip(ks, nn)])
    ax.bar(x + (j - .5) * w, pcs, w, color=COL[g_], label=g_,
           yerr=[np.clip(pcs - ci[:, 0], 0, None), np.clip(ci[:, 1] - pcs, 0, None)], capsize=3)
    for i in range(len(cp_)):
        ax.text(x[i] + (j - .5) * w, ci[i, 1] + 2, f"{ks[i]}/{nn[i]}", ha="center", fontsize=8)
ax.set_xticks(x, [f"{lbl.split(' (')[0]}\nFisher p={pv}" for lbl, pv in zip(cp_["Outcome"], cp_["Fisher p"])])
ax.set_ylim(0, 115); ax.set_ylabel("Patients (%), exact 95% CI"); ax.legend(frameon=False)
ax.set_title("I&D vs complete excision (primary comparison)")
save(fig, "fig3_id_vs_complete_excision.png")

# Fig 4 next step after failed I&D
nt = next_tab.iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 0.45 * max(len(nt), 2) + 1.4))
ax.barh(nt.iloc[:, 0], nt["n"], color="#C44E52")
for i, n in enumerate(nt["n"]): ax.text(n, i, f" {n}", va="center")
ax.set_xlabel("Patients (n)"); ax.set_title(f"Next recorded intervention after a failed I&D (N={len(failed)})")
save(fig, "fig4_next_step_after_failed_id.png")

# Fig 5 OR forest
fr = comp.dropna(subset=["OR (I&D vs CE)"]).reset_index(drop=True)
fig, ax = plt.subplots(figsize=(9, 0.5 * max(len(fr), 2) + 1.6))
for i, r in fr.iterrows():
    ax.plot([r["95% CI low"], r["95% CI high"]], [i, i], color="black")
    ax.plot(r["OR (I&D vs CE)"], i, "s", color="#C44E52" if r["Comparison"].startswith("Primary") else "#999999", ms=7)
    ax.text(1.01, i, f"{r['OR (I&D vs CE)']:.2f} ({r['95% CI low']:.2f}-{r['95% CI high']:.2f}), p={r['Fisher p']}",
            transform=ax.get_yaxis_transform(), va="center", fontsize=7)
ax.axvline(1, ls="--", color="grey"); ax.set_xscale("log")
ax.set_yticks(range(len(fr)), [f"{r['Comparison'].split(':')[0]} | {r['Outcome'].split(' (')[0]}" for _, r in fr.iterrows()],
              fontsize=8)
ax.invert_yaxis(); ax.set_xlabel("Odds ratio, I&D vs complete excision (log scale)")
ax.set_title("I&D vs complete excision: odds ratios")
save(fig, "fig5_odds_ratio_forest.png")

# ======================= SAVE =======================
plist = id_all.reset_index().rename(columns={"index": "record_id"})
notes = pd.DataFrame({"Note": [l.strip() for l in __doc__.strip().splitlines() if l.strip()]})
with pd.ExcelWriter(os.path.join(OUTDIR, "id_results.xlsx")) as w:
    for name, df_ in [("Cohort flow", flow), ("I&D outcomes", id_out), ("After failed I&D", done_tab),
                      ("Next after failed I&D", next_tab), ("Instance level", inst_tab),
                      ("I&D vs complete excision", comp), ("I&D patient list", plist),
                      ("CE comparator list", ce_all.reset_index().rename(columns={"index": "record_id"})),
                      ("Definitions", notes)]:
        df_.to_excel(w, sheet_name=name[:31], index=False)
with open(os.path.join(OUTDIR, "id_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines))
print(f"\nAll results + 5 figures saved in: {OUTDIR}")
