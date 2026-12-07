"""
Complications analysis - pediatric cervicofacial NTM (REDCap raw export)
Run: python 05_complications_analysis.py
Outputs go to folder "05_complications_analysis" (created next to this script):
  complications_results.xlsx, complications_results.txt
  fig1_followup_status.png
  fig2_overall_complication_rates.png
  fig3_facial_nerve_type.png
  fig4_transient_FN_duration.png
  fig5_complications_by_first_intervention.png
  fig6_any_complication_by_first_intervention.png
  fig7_FN_duration_not_codable.png
"""
import re, os, textwrap
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta, fisher_exact, chi2_contingency
from statsmodels.stats.multitest import multipletests

# ===================== SETTINGS =====================
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "IncidenceGeographicD_DATA_2026-12-06_1834.csv")
EXCLUDE_NONE_OF_ABOVE = True
OUTDIR = os.path.join(HERE, "05_complications_analysis")
os.makedirs(OUTDIR, exist_ok=True)
# ====================================================

COMP = {"comp___1": "Medication side effects", "comp___2": "Fistula",
        "comp___3": "Unsatisfactory scarring", "comp___4": "Facial nerve weakness",
        "comp___5": "Frey's syndrome", "any_comp": "Any complication"}
INT = {1: "Clinical observation", 2: "Antibiotics",
       3: "Incomplete excision/biopsy", 4: "Complete excision"}

def cp_ci(k, n, a=0.05):
    if n == 0: return (np.nan, np.nan)
    lo = 0.0 if k == 0 else beta.ppf(a/2, k, n-k+1)
    hi = 1.0 if k == n else beta.ppf(1-a/2, k+1, n-k)
    return lo*100, hi*100

def fmt(k, n):
    if n == 0: return "0/0"
    lo, hi = cp_ci(k, n)
    return f"{k}/{n} ({k/n*100:.1f}%; 95% CI {lo:.1f}-{hi:.1f})"

def test(tab):
    tab = tab.loc[tab.sum(1) > 0, tab.sum(0) > 0]
    if tab.shape[0] < 2 or tab.shape[1] < 2: return np.nan, "not testable"
    if tab.shape == (2, 2):
        return fisher_exact(tab.values)[1], "Fisher's exact"
    chi2, p_, dof, exp = chi2_contingency(tab.values)
    small = (exp < 5).mean() > 0.2
    return p_, "Chi-square" + (" (>20% expected <5; interpret cautiously)" if small else "")

# ---------- duration text -> months ----------
WORDNUM = {"one":1,"two":2,"three":3,"four":4,"five":5,"six":6,"seven":7,"eight":8,"nine":9,"ten":10,
           "eleven":11,"twelve":12,"a few":3,"few":3,"several":3,"a":1,"an":1,"half":0.5,"a half":0.5}
UNIT = {"d":1/30.44,"day":1/30.44,"w":7/30.44,"wk":7/30.44,"week":7/30.44,
        "m":1,"mo":1,"mon":1,"mth":1,"month":1,"y":12,"yr":12,"year":12}
UNIT_RE = r"(days?|d|weeks?|wks?|w|months?|mos?|mons?|mths?|m|years?|yrs?|y)\b"
NUM_RE = r"(\d+(?:\.\d+)?|\.\d+|" + "|".join(sorted(map(re.escape, WORDNUM), key=len, reverse=True)) + r")"
def _num(s): return WORDNUM[s] if s in WORDNUM else float(s)
def _unit(u):
    u = "mo" if u == "mos" else u.rstrip("s")
    for k in sorted(UNIT, key=len, reverse=True):
        if u.startswith(k) or u == k: return UNIT[k]
    return None

def parse_months(s):
    """Signs ignored; days/weeks/years converted; bare number = months; else not codable."""
    if pd.isna(s) or str(s).strip() == "": return np.nan, "blank"
    t = str(s).lower().strip()
    t = re.sub(r"[<>≤≥~≈+]|approx\.?|approximately|about|around|roughly|nearly|almost|at least|up to|over|under|less than|more than|greater than", " ", t)
    t = t.replace(",", " ").replace("-", " - ")
    t = re.sub(r"\s+", " ", t).strip()
    if re.fullmatch(r"\d+(?:\.\d+)?|\.\d+", t):
        return float(t), "unitless (assumed months)"
    pat = re.compile(rf"\b{NUM_RE}\s*(?:(?:-|to)\s*{NUM_RE}\s*)?{UNIT_RE}")
    total, hits = 0.0, 0
    for m in pat.finditer(t):
        f = _unit(m.group(3))
        if f is None: continue
        v = _num(m.group(1)) if m.group(2) is None else (_num(m.group(1)) + _num(m.group(2))) / 2
        total += v * f; hits += 1
    if hits and "and a half" in t:
        total += 0.5 * _unit(list(pat.finditer(t))[-1].group(3))
    if hits:
        return total, "parsed" + (" (range midpoint)" if re.search(r"\d\s*(-|to)\s*\d", t) else "")
    return np.nan, "not codable"

out_lines = []
def p(*a):
    s = " ".join(str(x) for x in a); print(s); out_lines.append(s)

# ---------- load ----------
d = pd.read_csv(DATA, low_memory=False)
d["record_id"] = d["record_id"].astype(str)
base = d[d["redcap_repeat_instrument"].isna()].drop_duplicates("record_id").copy()
p(f"Records (non-repeating rows): {len(base)}")
if EXCLUDE_NONE_OF_ABOVE:
    inc = [c for c in base if c.startswith("inclusion_criteria___") and c != "inclusion_criteria___10"]
    only_none = (base["inclusion_criteria___10"] == 1) & (base[inc].fillna(0).sum(1) == 0)
    p(f"Excluded 'None of the above' only: {only_none.sum()}")
    base = base[~only_none]

# ---------- first intervention ----------
iv = d[(d["redcap_repeat_instrument"] == "interventionsmanagement") & d["int_type"].notna()]
first = (iv.sort_values(["record_id", "redcap_repeat_instance"])
         .drop_duplicates("record_id")[["record_id", "int_type"]]
         .rename(columns={"int_type": "first_int"}))
base = base.merge(first, on="record_id", how="left")
base["first_int_lbl"] = base["first_int"].map(INT).fillna("No intervention recorded")

# ---------- follow-up ----------
p("\n=== FOLLOW-UP STATUS ===")
fu = base["followup"].map({1: "followup=1 (had follow-up)", 0: "followup=0 (lost to follow-up)"}).fillna("followup blank")
fu_tab = fu.value_counts().rename_axis("Status").reset_index(name="n")
fu_tab["%"] = (fu_tab["n"]/len(base)*100).round(1)
p(fu_tab.to_string(index=False))

c = base[base["followup"] == 1].copy()
comps = list(COMP)[:-1]
c["any_comp"] = (c[comps].fillna(0).sum(1) > 0).astype(int)
N = len(c)
p(f"\nComplication denominator (followup=1): N = {N}")
p("Note: comp___* are recorded at last follow-up; not attributable to a specific intervention.")

# ---------- overall ----------
p("\n=== OVERALL COMPLICATION RATES (exact Clopper-Pearson 95% CI) ===")
rows = []
for v, lbl in COMP.items():
    k = int(c[v].fillna(0).sum()); lo, hi = cp_ci(k, N)
    rows.append({"Complication": lbl, "n": k, "N": N, "%": round(k/N*100, 1) if N else np.nan,
                 "95% CI low": round(lo, 1), "95% CI high": round(hi, 1), "n (%; 95% CI)": fmt(k, N)})
overall = pd.DataFrame(rows); p(overall.to_string(index=False))

# ---------- facial nerve ----------
p("\n=== FACIAL NERVE WEAKNESS: PERMANENT vs TRANSIENT ===")
fn = c[c["comp___4"] == 1].copy(); nf = len(fn)
fn["type"] = fn["comp_fnd"].map({1: "Permanent", 2: "Transient"}).fillna("Not specified (blank)")
fnd = []
for t in ["Permanent", "Transient", "Not specified (blank)"]:
    k = int((fn["type"] == t).sum())
    fnd.append({"Type": t, "n": k, "of facial nerve weakness (N)": nf, "n (%; 95% CI)": fmt(k, nf),
                f"% of whole cohort (N={N})": round(k/N*100, 1) if N else np.nan})
fnd = pd.DataFrame(fnd); p(fnd.to_string(index=False))

tr = fn[fn["comp_fnd"] == 2].copy()
parsed = tr["comp_fnd_trans"].apply(parse_months)
tr["months"] = [x[0] for x in parsed]; tr["parse_note"] = [x[1] for x in parsed]
dur_list = tr[["record_id", "first_int_lbl", "comp_fnd_trans", "months", "parse_note"]].copy()
dur_list["months"] = dur_list["months"].round(2)
p("\nTransient weakness - recorded duration (free text) and months:")
p(dur_list.to_string(index=False))
m_all = tr["months"].dropna()
m_unit = tr.loc[tr["parse_note"].str.startswith("parsed"), "months"]
def desc(x): return (f"n={len(x)}, median {x.median():.1f} mo (IQR {x.quantile(.25):.1f}-{x.quantile(.75):.1f}), "
                     f"range {x.min():.1f}-{x.max():.1f}") if len(x) else "n=0"
p(f"\nDuration, explicit units only: {desc(m_unit)}")
p(f"Duration, all codable (unitless = months): {desc(m_all)}")
p(f"Transient with no codable duration: {tr['months'].isna().sum()} of {len(tr)}")
dur_sum = pd.DataFrame([{"Set": "Explicit units only", "Summary": desc(m_unit)},
                        {"Set": "All codable (unitless = months)", "Summary": desc(m_all)},
                        {"Set": "Not codable", "Summary": f"{tr['months'].isna().sum()} of {len(tr)}"}])

# ---------- by first intervention ----------
p("\n=== COMPLICATIONS BY FIRST INTERVENTION TYPE ===")
grp_order = [INT[i] for i in INT if (c["first_int_lbl"] == INT[i]).any()]
cg = c[c["first_int_lbl"].isin(grp_order)]
if (c["first_int_lbl"] == "No intervention recorded").any():
    p(f"(Excluded: {(c['first_int_lbl']=='No intervention recorded').sum()} with no int_type recorded)")
rows = []
for v, lbl in COMP.items():
    r = {"Complication": lbl}
    for g in grp_order:
        sub = cg[cg["first_int_lbl"] == g]; r[f"{g} (N={len(sub)})"] = fmt(int(sub[v].fillna(0).sum()), len(sub))
    tab = pd.crosstab(cg["first_int_lbl"], cg[v].fillna(0).astype(int)).reindex(columns=[0, 1], fill_value=0)
    pval, tname = test(tab)
    r["p (overall)"] = round(pval, 4) if pd.notna(pval) else "NA"; r["Test"] = tname
    rows.append(r)
bygrp = pd.DataFrame(rows); p(bygrp.to_string(index=False))

p("\n=== PAIRWISE FISHER vs COMPLETE EXCISION (Holm-adjusted within each complication) ===")
pw = []; ref = "Complete excision"
if ref in grp_order and len(grp_order) > 1:
    for v, lbl in COMP.items():
        ps, recs = [], []
        for g in grp_order:
            if g == ref: continue
            s = cg[cg["first_int_lbl"].isin([g, ref])]
            tab = pd.crosstab(s["first_int_lbl"], s[v].fillna(0).astype(int)).reindex(index=[g, ref], columns=[1, 0], fill_value=0)
            orr, pval = fisher_exact(tab.values)
            ps.append(pval); recs.append({"Complication": lbl, "Comparison": f"{g} vs {ref}",
                                          "OR (Fisher)": round(orr, 2) if np.isfinite(orr) else orr, "p raw": round(pval, 4)})
        adj = multipletests(ps, method="holm")[1]
        for rr, a in zip(recs, adj): rr["p Holm"] = round(a, 4); pw.append(rr)
pw = pd.DataFrame(pw); p(pw.to_string(index=False))

p("\n=== FACIAL NERVE TYPE BY FIRST INTERVENTION ===")
fn_g = pd.crosstab(fn["first_int_lbl"], fn["type"]); p(fn_g.to_string())

# ---------- charts ----------
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUTDIR, name), dpi=300); plt.close(fig)
    print(f"  saved {name}")

# Fig 1
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.bar(range(len(fu_tab)), fu_tab["n"], color=["#4C72B0", "#C44E52", "#999999"][:len(fu_tab)])
for i, (n, pc) in enumerate(zip(fu_tab["n"], fu_tab["%"])):
    ax.text(i, n, f"{n} ({pc}%)", ha="center", va="bottom")
ax.set_ylabel("Patients (n)"); ax.set_title(f"Follow-up status (N={len(base)})")
ax.set_xticks(range(len(fu_tab))); ax.set_xticklabels([x.replace(" (", "\n(") for x in fu_tab["Status"]])
save(fig, "fig1_followup_status.png")

# Fig 2
o = overall.iloc[::-1]
fig, ax = plt.subplots(figsize=(7, 4))
cols = ["#C44E52" if x == "Any complication" else "#4C72B0" for x in o["Complication"]]
ax.barh(o["Complication"], o["%"], color=cols,
        xerr=[o["%"] - o["95% CI low"], o["95% CI high"] - o["%"]], capsize=4, ecolor="black")
for i, (pc, n, hi) in enumerate(zip(o["%"], o["n"], o["95% CI high"])):
    ax.text(hi + 0.8, i, f"{n}/{N} ({pc}%)", va="center")
ax.set_xlabel("Patients with complication (%), exact 95% CI")
ax.set_title(f"Complication rates among patients with follow-up (N={N})")
ax.set_xlim(0, o["95% CI high"].max() + 12)
save(fig, "fig2_overall_complication_rates.png")

# Fig 3
fig, ax = plt.subplots(figsize=(5.5, 3.5))
ax.bar(range(len(fnd)), fnd["n"], color=["#C44E52", "#55A868", "#999999"])
for i, n in enumerate(fnd["n"]):
    ax.text(i, n, f"{n} ({n/nf*100:.1f}%)" if nf else "0", ha="center", va="bottom")
ax.set_ylabel("Patients (n)"); ax.set_title(f"Facial nerve weakness type (n={nf})")
ax.set_xticks(range(len(fnd))); ax.set_xticklabels(["Permanent", "Transient", "Not specified"])
save(fig, "fig3_facial_nerve_type.png")

# Fig 4
dd = tr.dropna(subset=["months"]).sort_values("months").reset_index(drop=True)
fig, ax = plt.subplots(figsize=(7, 3.5))
if len(dd):
    unit = dd["parse_note"].str.startswith("parsed")
    ax.scatter(dd.index[unit], dd.loc[unit, "months"], color="#4C72B0", label="Duration with units", zorder=3)
    ax.scatter(dd.index[~unit], dd.loc[~unit, "months"], facecolors="none", edgecolors="#4C72B0",
               label="Unitless (assumed months)", zorder=3)
    ax.axhline(dd["months"].median(), ls="--", color="gray", label=f"Median {dd['months'].median():.1f} mo")
    ax.legend(frameon=False, fontsize=8)
ax.set_xticks([]); ax.set_xlabel("Individual patients (sorted)"); ax.set_ylabel("Duration (months)")
ax.set_title(f"Transient facial nerve weakness duration (n={len(dd)} codable of {len(tr)})")
save(fig, "fig4_transient_FN_duration.png")

# Fig 5
glabs = grp_order
colors = ["#8172B2", "#4C72B0", "#DD8452", "#55A868"][:len(glabs)]
fig, ax = plt.subplots(figsize=(10, 5.5))
x = np.arange(len(COMP)); w = 0.8 / max(len(glabs), 1)
for j, g in enumerate(glabs):
    sub = cg[cg["first_int_lbl"] == g]; ng = len(sub)
    ks = [int(sub[v].fillna(0).sum()) for v in COMP]
    pcs = [k/ng*100 if ng else 0 for k in ks]
    ci = [cp_ci(k, ng) for k in ks]
    err = [[pc - c_[0] for pc, c_ in zip(pcs, ci)], [c_[1] - pc for pc, c_ in zip(pcs, ci)]]
    ax.bar(x + (j - (len(glabs)-1)/2)*w, pcs, w, yerr=err, capsize=2, color=colors[j],
           label=f"{g} (n={ng})", error_kw={"elinewidth": 0.8})
for i, pv_ in enumerate(bygrp["p (overall)"]):
    if isinstance(pv_, float):
        ax.text(i, 102, f"p={pv_:.3f}" if pv_ >= 0.001 else "p<0.001", ha="center", fontsize=8)
ax.set_xticks(x); ax.set_xticklabels(list(COMP.values()), rotation=15)
ax.set_ylim(0, 108); ax.set_ylabel("Patients with complication (%), exact 95% CI")
ax.set_title("Complications by first intervention type")
ax.legend(frameon=False, fontsize=8, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.18))
save(fig, "fig5_complications_by_first_intervention.png")

# Fig 6
fig, ax = plt.subplots(figsize=(7, 3.5))
rows6 = []
for g in glabs:
    sub = cg[cg["first_int_lbl"] == g]; k = int(sub["any_comp"].sum()); ng = len(sub)
    lo, hi = cp_ci(k, ng); rows6.append((g, k, ng, k/ng*100 if ng else 0, lo, hi))
r6 = pd.DataFrame(rows6, columns=["g", "k", "n", "pc", "lo", "hi"]).iloc[::-1]
ax.barh(r6["g"], r6["pc"], color=colors[::-1][:len(r6)],
        xerr=[r6["pc"] - r6["lo"], r6["hi"] - r6["pc"]], capsize=4)
for i, (k, n, pc, hi) in enumerate(zip(r6["k"], r6["n"], r6["pc"], r6["hi"])):
    ax.text(hi + 1, i, f"{k}/{n} ({pc:.1f}%)", va="center")
ax.set_xlim(0, 110); ax.set_xlabel("Any complication (%), exact 95% CI")
p_any = bygrp.loc[bygrp["Complication"] == "Any complication", "p (overall)"].iloc[0]
ax.set_title(f"Any complication by first intervention (p={p_any})")
save(fig, "fig6_any_complication_by_first_intervention.png")

# Fig 7: transient FN responses NOT codable into months
nc = tr[tr["months"].isna()].copy()
nc["comp_fnd_trans"] = nc["comp_fnd_trans"].fillna("(blank)").astype(str)
p(f"\n=== TRANSIENT FN DURATION: NOT CODABLE INTO MONTHS (n={len(nc)} of {len(tr)}) ===")
p(nc[["record_id", "comp_fnd_trans", "parse_note"]].to_string(index=False))
fig, ax = plt.subplots(figsize=(11, 1.2 + 0.8 * max(len(nc), 1)))
ax.axis("off")
if len(nc):
    cell = [[r, textwrap.fill(txt, 90), note] for r, txt, note in
            zip(nc["record_id"], nc["comp_fnd_trans"], nc["parse_note"])]
    tb = ax.table(cellText=cell, colLabels=["Record ID", "Recorded response (comp_fnd_trans)", "Reason"],
                  colWidths=[0.1, 0.75, 0.15], loc="upper center", cellLoc="left")
    tb.auto_set_font_size(False); tb.set_fontsize(8)
    for (r_, c_), cl in tb.get_celld().items():
        cl.set_height(0.9 / (len(nc) + 1))
        if r_ == 0: cl.set_facecolor("#DDDDDD"); cl.set_text_props(weight="bold")
else:
    ax.text(0.5, 0.5, "All responses coded into months", ha="center")
ax.set_title(f"Transient facial nerve weakness: responses not codable into months (n={len(nc)} of {len(tr)})")
save(fig, "fig7_FN_duration_not_codable.png")
nc_out = nc[["record_id", "first_int_lbl", "comp_fnd_trans", "parse_note"]]

# ---------- save ----------
xl = os.path.join(OUTDIR, "complications_results.xlsx")
with pd.ExcelWriter(xl) as w:
    fu_tab.to_excel(w, sheet_name="Followup", index=False)
    overall.to_excel(w, sheet_name="Overall rates", index=False)
    fnd.to_excel(w, sheet_name="Facial nerve type", index=False)
    dur_list.to_excel(w, sheet_name="FN transient duration list", index=False)
    dur_sum.to_excel(w, sheet_name="FN duration summary", index=False)
    bygrp.to_excel(w, sheet_name="By first intervention", index=False)
    pw.to_excel(w, sheet_name="Pairwise vs excision", index=False)
    fn_g.to_excel(w, sheet_name="FN type by intervention")
    nc_out.to_excel(w, sheet_name="FN duration not codable", index=False)
open(os.path.join(OUTDIR, "complications_results.txt"), "w", encoding="utf-8").write("\n".join(out_lines))
print(f"\nAll results + 7 figures saved in: {OUTDIR}")
