"""
Stats plan #8 (single analysis) - Surgery alone vs surgery + antibiotics
Pediatric cervicofacial NTM (REDCap raw export)

Run (PowerShell):
    cd "C:\\Users\\M338087.MFAD\\Atypical Myco\\Atypical_Myco_Analysis"
    python 10_surgery_vs_surgery_abx.py

Outputs go to folder "10_surgery_vs_surgery_abx" (created next to this script):
    surgery_vs_abx_results.xlsx   (all tables, one sheet each)
    surgery_vs_abx_results.txt    (console printout)
    fig1_cohort_flow.png
    fig2_success_by_group.png
    fig3_complications_by_group.png
    fig4_time_res_by_group.png
    fig5_group_b_antibiotic_exposure.png

------------------------------------------------------------------------------------------
DEFINITIONS (one analysis only)
------------------------------------------------------------------------------------------
Cohort      : ALL patients with >=1 complete excision (int_type = 4), regardless of any other
              procedures (incomplete excision/biopsy, observation, antibiotics) before or after.
Group A     : Surgery alone = no int_type = 2 instance AND no preop_ab = 1 / postop_ab = 1
              on any surgical instance (int_type 3 or 4).
Group B     : Surgery + antibiotics = any int_type = 2 instance OR preop_ab = 1 OR
              postop_ab = 1 on any surgical instance (int_type 3 or 4).
Blank       : BLANK preop_ab / postop_ab is treated as NO antibiotics.
              (Set PERIOP_FROM_ALL_SURGERIES = False to use only the complete-excision
               instance(s) for preop/postop antibiotics.)
Exclusions  : followup != 1 (lost to follow-up / not documented)
              txfail missing on the complete-excision instance(s)
Success     : txfail = 0 on ALL complete-excision instances AND persistent_disease = 0
              (any complete-excision txfail = 1 OR persistent_disease = 1 -> not success;
               txfail = 0 with persistent_disease blank -> not evaluable)
Complications: comp___1-5 recorded at last follow-up (any time during treatment), among
              followup = 1 patients whose follow-up form was filled (persistent_disease answered).
              REDCap exports unfilled checkboxes as 0, so blank forms would otherwise be counted
              as "no complication". Reported per item, ANY complication, and ANY SURGICAL
              complication (comp___2-5, excluding medication side effects).
Tests       : Fisher's exact; OR (B vs A) with Woolf 95% CI (Haldane +0.5 if a zero cell).
time_res    : months from presentation to LAST KNOWN DISEASE IDENTIFICATION (not time to cure);
              median (IQR), Mann-Whitney U.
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
PERIOP_FROM_ALL_SURGERIES = True   # preop/postop abx on incomplete excisions also count
OUTDIR = os.path.join(HERE, "10_surgery_vs_surgery_abx")
os.makedirs(OUTDIR, exist_ok=True)
# ====================================================

COMP_ITEMS = {"comp___1": "Medication side effects", "comp___2": "Fistula",
              "comp___3": "Unsatisfactory scarring", "comp___4": "Facial nerve weakness",
              "comp___5": "Frey's syndrome"}
COMP = {**COMP_ITEMS, "any_comp": "Any complication", "any_surg_comp": "Any surgical complication (2-5)"}
GA, GB = "A: Surgery alone", "B: Surgery + antibiotics"
COL = {GA: "#4C72B0", GB: "#DD8452"}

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

def med_iqr(x):
    x = pd.Series(x).dropna()
    if not len(x): return "n=0"
    return (f"n={len(x)}, median {x.median():.1f} mo (IQR {x.quantile(.25):.1f}-{x.quantile(.75):.1f}), "
            f"range {x.min():.1f}-{x.max():.1f}")

def or_woolf(a, b, c, d):
    corr = any(v == 0 for v in (a, b, c, d))
    if corr: a, b, c, d = a+.5, b+.5, c+.5, d+.5
    orr = (a*d)/(b*c); se = np.sqrt(1/a + 1/b + 1/c + 1/d)
    return orr, np.exp(np.log(orr) - 1.96*se), np.exp(np.log(orr) + 1.96*se), corr

def compare(df, col, label):
    """Binary outcome (1/0/NaN): Group B vs Group A."""
    a = df.loc[df["group"].eq(GA), col].dropna(); b = df.loc[df["group"].eq(GB), col].dropna()
    ka, na, kb, nb = int(a.sum()), len(a), int(b.sum()), len(b)
    if na and nb:
        orr, lo, hi, corr = or_woolf(kb, nb-kb, ka, na-ka)
        pv = fisher_exact([[kb, nb-kb], [ka, na-ka]])[1]
    else:
        orr = lo = hi = pv = np.nan; corr = False
    return {"Outcome": label, GA: fmt(ka, na), GB: fmt(kb, nb),
            "A n": ka, "A N": na, "A %": round(ka/na*100, 1) if na else np.nan,
            "B n": kb, "B N": nb, "B %": round(kb/nb*100, 1) if nb else np.nan,
            "OR (B vs A)": round(orr, 3) if pd.notna(orr) else np.nan,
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
for c in ["followup", "persistent_disease", "time_res"] + list(COMP_ITEMS):
    base[c] = num(base[c])

iv = d[d["redcap_repeat_instrument"].eq("interventionsmanagement") & d["record_id"].isin(base.index)].copy()
for c in ["int_type", "txfail", "preop_ab", "postop_ab", "redcap_repeat_instance"]:
    iv[c] = num(iv[c])
iv = iv[iv["int_type"].isin([1, 2, 3, 4])].sort_values(["record_id", "redcap_repeat_instance"])
iv["int_dt_parsed"] = pd.to_datetime(iv["int_dt"], errors="coerce")

# ======================= COHORT & GROUPS =======================
ce = iv[iv["int_type"].eq(4)]
ce_ids = ce["record_id"].unique()
iv_ce = iv[iv["record_id"].isin(ce_ids)]
peri_src = iv_ce[iv_ce["int_type"].isin([3, 4])] if PERIOP_FROM_ALL_SURGERIES else ce

def all_tx(s):
    if (s == 1).any(): return 1.0
    if s.notna().all(): return 0.0
    return np.nan

g = ce.groupby("record_id")
pt = pd.DataFrame({
    "n_complete_excisions": g.size(),
    "txfail_complete_excision": g["txfail"].apply(all_tx),
    "first_excision_date": g["int_dt_parsed"].min(),
})
pg = peri_src.groupby("record_id")
pt["preop_abx"] = pg["preop_ab"].apply(lambda x: (x == 1).any()).reindex(pt.index, fill_value=False)
pt["postop_abx"] = pg["postop_ab"].apply(lambda x: (x == 1).any()).reindex(pt.index, fill_value=False)
pt["periop_blank"] = pg.apply(lambda x: x["preop_ab"].isna().any() | x["postop_ab"].isna().any()
                              ).reindex(pt.index, fill_value=False)
abx = iv_ce[iv_ce["int_type"].eq(2)]
pt["n_abx_courses"] = abx.groupby("record_id").size().reindex(pt.index, fill_value=0)
pt["abx_course"] = pt["n_abx_courses"] > 0
pt["periop_abx"] = pt["preop_abx"] | pt["postop_abx"]
pt["group"] = np.where(pt["abx_course"] | pt["periop_abx"], GB, GA)
pt["other_procedures"] = iv_ce.groupby("record_id")["int_type"].apply(
    lambda s: ", ".join({1: "observation", 3: "incomplete excision/biopsy"}[int(t)]
                        for t in sorted(set(s) & {1, 3})) or "none").reindex(pt.index)

def exposure(r):
    if r["group"] != GB: return ""
    if r["abx_course"] and r["periop_abx"]: return "Peri-op + separate course"
    if r["abx_course"]: return "Separate course only"
    return "Peri-op only (pre/postop flag)"
pt["abx_exposure"] = pt.apply(exposure, axis=1)

def course_timing(rid):
    a = abx.loc[abx["record_id"].eq(rid), "int_dt_parsed"].dropna(); f = pt.loc[rid, "first_excision_date"]
    if not len(abx[abx["record_id"].eq(rid)]): return ""
    if not len(a) or pd.isna(f): return "date unknown"
    parts = []
    if (a < f).any(): parts.append("before excision")
    if (a >= f).any(): parts.append("on/after excision")
    return " + ".join(parts)
pt["abx_course_timing"] = [course_timing(r) for r in pt.index]
pt = pt.join(base[["followup", "persistent_disease", "time_res"] + list(COMP_ITEMS)])

# ======================= FLOW =======================
flow = [("Patients with >=1 complete excision", len(pt)),
        (f"  {GA}", int(pt["group"].eq(GA).sum())),
        (f"    ...of which preop/postop abx was blank (counted as no)", int((pt["group"].eq(GA) & pt["periop_blank"]).sum())),
        (f"  {GB}", int(pt["group"].eq(GB).sum())),
        ("  Had other procedures too (incomplete excision/biopsy or observation)",
         int(pt["other_procedures"].ne("none").sum())),
        ("Excluded: followup != 1", int(pt["followup"].ne(1).sum()))]
an = pt[pt["followup"].eq(1)].copy()
flow.append(("Excluded: txfail missing on complete excision", int(an["txfail_complete_excision"].isna().sum())))
an_tx = an[an["txfail_complete_excision"].notna()].copy()
an_tx["success"] = np.nan
an_tx.loc[an_tx["txfail_complete_excision"].eq(1) | an_tx["persistent_disease"].eq(1), "success"] = 0
an_tx.loc[an_tx["txfail_complete_excision"].eq(0) & an_tx["persistent_disease"].eq(0), "success"] = 1
flow.append(("Excluded: txfail=0 but persistent_disease missing", int(an_tx["success"].isna().sum())))
for gname in [GA, GB]:
    flow.append((f"Analyzable for success - {gname}", int((an_tx["success"].notna() & an_tx["group"].eq(gname)).sum())))
flow.append(("Complications: excluded, follow-up form not filled", int(an["persistent_disease"].isna().sum())))
flow = pd.DataFrame(flow, columns=["Step", "n"])
p("\n=== COHORT ===\n" + flow.to_string(index=False))

# ======================= SUCCESS =======================
succ = pd.DataFrame([compare(an_tx, "success", "Success (txfail=0 AND persistent_disease=0)")])
p("\n=== TREATMENT SUCCESS (Fisher's exact; OR = B vs A) ===")
p(succ.drop(columns=["A n", "A N", "B n", "B N"]).to_string(index=False))
ns = an_tx[an_tx["success"].eq(0)]
reasons = pd.DataFrame([{"Reason": lbl, GA: int((ns["group"].eq(GA) & m).sum()), GB: int((ns["group"].eq(GB) & m).sum())}
    for lbl, m in [("txfail = 1 only", ns["txfail_complete_excision"].eq(1) & ~ns["persistent_disease"].eq(1)),
                   ("persistent_disease = 1 only", ~ns["txfail_complete_excision"].eq(1) & ns["persistent_disease"].eq(1)),
                   ("Both", ns["txfail_complete_excision"].eq(1) & ns["persistent_disease"].eq(1))]])
p("\nReasons for non-success:"); p(reasons.to_string(index=False))

# ======================= COMPLICATIONS =======================
cdf = an[an["persistent_disease"].notna()].copy()
for c in COMP_ITEMS: cdf[c] = cdf[c].fillna(0)
cdf["any_comp"] = (cdf[list(COMP_ITEMS)].sum(1) > 0).astype(float)
cdf["any_surg_comp"] = (cdf[["comp___2", "comp___3", "comp___4", "comp___5"]].sum(1) > 0).astype(float)
comp = pd.DataFrame([compare(cdf, c, lbl) for c, lbl in COMP.items()])
p("\n=== COMPLICATIONS (followup=1, follow-up form filled; any time during treatment) ===")
p(comp.drop(columns=["A n", "A N", "B n", "B N"]).to_string(index=False))
fn = cdf[cdf["comp___4"].eq(1)]
fn_type = num(d.set_index("record_id").loc[lambda x: x["redcap_repeat_instrument"].isna(), "comp_fnd"]
              ).reindex(fn.index).map({1: "Permanent", 2: "Transient"}).fillna("Not specified")
fn_tab = pd.crosstab(fn_type, fn["group"]) if len(fn) else pd.DataFrame()
if len(fn_tab): p("\nFacial nerve weakness type:"); p(fn_tab.to_string())

# ======================= TIME_RES =======================
xa = an.loc[an["group"].eq(GA), "time_res"].dropna(); xb = an.loc[an["group"].eq(GB), "time_res"].dropna()
p_mw = mannwhitneyu(xa, xb).pvalue if len(xa) and len(xb) else np.nan
sa = an_tx.loc[an_tx["group"].eq(GA) & an_tx["success"].eq(1), "time_res"].dropna()
sb = an_tx.loc[an_tx["group"].eq(GB) & an_tx["success"].eq(1), "time_res"].dropna()
p_mw_s = mannwhitneyu(sa, sb).pvalue if len(sa) and len(sb) else np.nan
tr = pd.DataFrame([
    {"Population": "All followup=1", GA: med_iqr(xa), GB: med_iqr(xb),
     "Mann-Whitney p": round(p_mw, 4) if pd.notna(p_mw) else np.nan},
    {"Population": "Successes only", GA: med_iqr(sa), GB: med_iqr(sb),
     "Mann-Whitney p": round(p_mw_s, 4) if pd.notna(p_mw_s) else np.nan}])
p("\n=== TIME_RES (presentation -> last known disease identification) ===\n" + tr.to_string(index=False))

# ======================= GROUP B EXPOSURE =======================
gb = an_tx[an_tx["group"].eq(GB)]
expo = (gb.groupby("abx_exposure")["success"]
        .agg(N="size", Evaluable=lambda s: int(s.notna().sum()), Success=lambda s: int(s.sum()))
        .reset_index().rename(columns={"abx_exposure": "Group B antibiotic exposure"}))
expo["Success n (%; 95% CI)"] = [fmt(k, n) for k, n in zip(expo["Success"], expo["Evaluable"])]
p("\n=== GROUP B: HOW ANTIBIOTICS WERE GIVEN (followup=1, txfail present) ===\n" + expo.to_string(index=False))
timing = gb["abx_course_timing"].replace("", "No separate course").value_counts().rename_axis(
    "Separate antibiotic course timing").reset_index(name="n")
p(timing.to_string(index=False))

# ======================= FIGURES =======================
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUTDIR, name), dpi=300); plt.close(fig); print(f"  saved {name}")

# Fig 1 cohort flow
f = flow.iloc[::-1]
fig, ax = plt.subplots(figsize=(9.5, 4.4))
ax.barh(range(len(f)), f["n"], color="#4C72B0")
for i, n in enumerate(f["n"]): ax.text(n, i, f" {n}", va="center", fontsize=9)
ax.set_yticks(range(len(f)), [s.strip() for s in f["Step"]], fontsize=8)
ax.set_xlabel("Patients (n)"); ax.set_title("Complete excision: surgery alone vs surgery + antibiotics (steps not additive)")
save(fig, "fig1_cohort_flow.png")

# Fig 2 success
s = succ.iloc[0]
fig, ax = plt.subplots(figsize=(8, 3))
for i, (gname, k, n) in enumerate([(GA, s["A n"], s["A N"]), (GB, s["B n"], s["B N"])]):
    if not n: continue
    pc = k/n*100; lo, hi = cp_ci(k, n)
    ax.barh(i, pc, color=COL[gname], height=0.5, xerr=[[pc-lo], [hi-pc]], capsize=5)
    ax.text(hi + 1, i, f"{k}/{n} ({pc:.1f}%)", va="center")
ax.set_yticks([0, 1], [GA, GB]); ax.invert_yaxis(); ax.set_xlim(0, 120)
ax.set_xlabel("Treatment success (%), exact 95% CI")
pl = f"Fisher p={s['Fisher p']:.3f}; OR (B vs A) {s['OR (B vs A)']:.2f} ({s['95% CI low']:.2f}-{s['95% CI high']:.2f})" \
    if pd.notna(s["Fisher p"]) else "not testable"
ax.set_title(f"Success after complete excision: surgery alone vs surgery + antibiotics\n{pl}", fontsize=10)
save(fig, "fig2_success_by_group.png")

# Fig 3 complications
fig, ax = plt.subplots(figsize=(9.5, 4.6)); yv = np.arange(len(comp)); w = 0.38
for j, (gname, kc, nc) in enumerate([(GA, "A n", "A N"), (GB, "B n", "B N")]):
    ks, nn = comp[kc].to_numpy(int), comp[nc].to_numpy(int)
    pcs = np.where(nn > 0, ks / np.maximum(nn, 1) * 100, 0)
    ci = np.array([cp_ci(k, n) if n else (0, 0) for k, n in zip(ks, nn)])
    ax.barh(yv + (j - .5) * w, pcs, w, color=COL[gname], label=gname,
            xerr=[np.clip(pcs - ci[:, 0], 0, None), np.clip(ci[:, 1] - pcs, 0, None)], capsize=2)
    for i in range(len(comp)):
        ax.text(ci[i, 1] + 1, i + (j - .5) * w, f"{ks[i]}/{nn[i]}", va="center", fontsize=7)
ax.set_yticks(yv, [f"{o}  (p={pv})" for o, pv in zip(comp["Outcome"], comp["Fisher p"])], fontsize=8)
ax.invert_yaxis(); ax.set_xlabel("Patients (%), exact 95% CI"); ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.set_title("Complications by group (recorded any time during treatment)")
save(fig, "fig3_complications_by_group.png")

# Fig 4 time_res
fig, ax = plt.subplots(figsize=(7, 4))
data = [xa, xb]
bp = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=False)
rng = np.random.default_rng(1)
for i, (x, gname) in enumerate(zip(data, [GA, GB]), start=1):
    bp["boxes"][i-1].set_facecolor(COL[gname]); bp["boxes"][i-1].set_alpha(.5)
    ax.scatter(i + rng.uniform(-.12, .12, len(x)), x, s=10, color=COL[gname], alpha=.7, zorder=3)
ax.set_xticks([1, 2], [f"{g_} (n={len(x)})" for g_, x in zip([GA, GB], data)])
ax.set_ylabel("time_res (months)")
ax.set_title("Duration of disease: presentation to last known disease identification"
             + (f"\nMann-Whitney p={p_mw:.3f}" if pd.notna(p_mw) else ""), fontsize=10)
save(fig, "fig4_time_res_by_group.png")

# Fig 5 Group B exposure with success
fig, ax = plt.subplots(figsize=(8.5, 3))
for i, r in expo.iterrows():
    k, n = r["Success"], r["Evaluable"]
    if not n: continue
    pc = k/n*100; lo, hi = cp_ci(k, n)
    ax.barh(i, pc, color=COL[GB], height=0.5, xerr=[[pc-lo], [hi-pc]], capsize=4)
    ax.text(hi + 1, i, f"{k}/{n} ({pc:.1f}%)", va="center", fontsize=9)
ax.set_yticks(range(len(expo)), expo["Group B antibiotic exposure"]); ax.invert_yaxis(); ax.set_xlim(0, 120)
ax.set_xlabel("Treatment success (%), exact 95% CI")
ax.set_title("Group B: success by how antibiotics were given")
save(fig, "fig5_group_b_antibiotic_exposure.png")

# ======================= SAVE =======================
plist = pt.reset_index().rename(columns={"index": "record_id"})
plist["success"] = plist["record_id"].map(an_tx["success"])
notes = pd.DataFrame({"Note": [l.strip() for l in __doc__.strip().splitlines() if l.strip()]})
with pd.ExcelWriter(os.path.join(OUTDIR, "surgery_vs_abx_results.xlsx")) as w:
    for name, df_, idx_ in [("Cohort flow", flow, False), ("Success", succ, False),
                            ("Non-success reasons", reasons, False), ("Complications", comp, False),
                            ("FN weakness type", fn_tab, True), ("time_res", tr, False),
                            ("Group B exposure", expo, False), ("Group B course timing", timing, False),
                            ("Patient list", plist, False), ("Definitions", notes, False)]:
        df_.to_excel(w, sheet_name=name[:31], index=idx_)
with open(os.path.join(OUTDIR, "surgery_vs_abx_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines))
print(f"\nAll results + 5 figures saved in: {OUTDIR}")
