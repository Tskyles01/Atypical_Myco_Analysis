"""
Treatment success: complete excision vs incision & curettage vs incision & drainage
Pediatric cervicofacial NTM (REDCap raw export)

VERSION: NO EXCLUSION FOR PREVIOUS SURGERY (all patients who had CE, I&C, or I&D)

Run (PowerShell, from the analysis folder):
    python 21_procedure_success_all_patients.py

Outputs go to folder "21_procedure_success_all_patients" (created next to this script):
    procedure_success_results.xlsx, procedure_success_results.txt
    fig1_cohort_flow.png
    fig2_success_by_procedure.png
    fig3_success_odds_ratio_forest.png
    fig4_reintervention_by_procedure.png

------------------------------------------------------------------------------------------
PROCEDURES (same codes as scripts 06 / 11 / 12)
------------------------------------------------------------------------------------------
Complete excision (CE)      : int_type = 4
Incision & curettage (I&C)  : int_type = 3 AND int_inexc_type = 2
Incision & drainage (I&D)   : int_type = 3 AND int_inexc_type = 1

OUTCOMES (judged on the INDEX procedure; same definitions as scripts 11 / 12)
Treatment success : txfail = 0 on index procedure AND persistent_disease = 0
                    (txfail = 1 OR persistent_disease = 1 -> not success;
                     txfail = 0 with persistent_disease blank -> not evaluable)
Not failed        : txfail = 0 on index procedure (ignores persistent_disease)
Re-intervention   : txfail_done = 2 on index procedure (txfail = 0 or watchful waiting -> 0;
                    txfail = 1 with txfail_done blank -> not evaluable)
Cohort            : followup = 1 AND txfail recorded on the index procedure.

GROUPS (NO patient is excluded for having a previous surgery)
PRIMARY   - first CE / I&C / I&D received: index = the patient's first instance (lowest
            redcap_repeat_instance) that is CE, I&C, or I&D. Earlier surgery of ANY type (FNA, biopsy,
            neck dissection, another I&D/I&C, etc.) is allowed. Mutually exclusive: one group per patient.
            prior_surgery = any int_type 3/4 instance before the index instance (reported per group).
SECONDARY - every procedure received: each patient enters EVERY group whose procedure they ever had
            (index = first instance of that procedure). No exclusions. Groups OVERLAP (e.g. I&D then CE
            counts in both), so tests treat overlapping patients as independent - approximate only.
NOTE      - Index CE = FIRST complete excision (script 06 sensitivity definition). Script 06's
            primary definition used txfail across ALL complete-excision instances.

TESTS
Overall (3 groups) : Monte Carlo exact test (Fisher-Freeman-Halton equivalent; permutation of the
                     chi-square statistic, 20,000 permutations) + asymptotic chi-square for reference.
Pairwise           : Fisher's exact; OR (first group vs second, odds of the outcome) with Woolf 95% CI
                     (Haldane +0.5 if a zero cell). Raw p and Holm-adjusted p (3 pairs per outcome).
Unadjusted         : procedure choice reflects disease presentation (confounding by indication);
                     these are descriptive comparisons, not causal treatment effects.
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta, fisher_exact, chi2_contingency
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")

# ===================== SETTINGS =====================
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "IncidenceGeographicD_DATA_2026-12-06_1834.csv")
EXCLUDE_NONE_OF_ABOVE = True
OUTDIR = os.path.join(HERE, "21_procedure_success_all_patients")
os.makedirs(OUTDIR, exist_ok=True)
N_PERM = 20000
SEED = 2026
# ====================================================

CE, CUR, ID = "Complete excision", "Incision & curettage", "Incision & drainage"
GROUPS = [CE, CUR, ID]
COL = {CE: "#4C72B0", CUR: "#8172B3", ID: "#C44E52"}
PAIRS = [(CUR, CE), (ID, CE), (ID, CUR)]
INEXC = {1: "I&D", 2: "Incision & curettage", 3: "FNA", 4: "Incisional biopsy",
         5: "Excisional biopsy", 6: "Core needle biopsy", 7: "Selective neck dissection"}
OUTCOMES = [("success", "Treatment success (txfail=0 AND no persistent disease)"),
            ("not_failed", "Index procedure not failed (txfail=0)"),
            ("reintervention", "Re-intervention (txfail_done=2)")]
OUT_LABEL = dict(OUTCOMES)
ANALYSES = ["Primary: first CE/I&C/I&D received", "Secondary: every procedure received (overlapping)"]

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

def ptxt(v):
    return "NA" if pd.isna(v) else ("<0.001" if v < 0.001 else f"{v:.3f}")

def or_woolf(a, b, c, d):
    corr = any(v == 0 for v in (a, b, c, d))
    if corr: a, b, c, d = a+.5, b+.5, c+.5, d+.5
    orr = (a*d)/(b*c); se = np.sqrt(1/a + 1/b + 1/c + 1/d)
    return orr, np.exp(np.log(orr) - 1.96*se), np.exp(np.log(orr) + 1.96*se), corr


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
for c in ["followup", "persistent_disease"]:
    base[c] = num(base[c])

iv = d[d["redcap_repeat_instrument"].eq("interventionsmanagement") & d["record_id"].isin(base.index)].copy()
for c in ["int_type", "int_inexc_type", "txfail", "txfail_done", "redcap_repeat_instance"]:
    iv[c] = num(iv[c])
iv = iv[iv["int_type"].isin([1, 2, 3, 4])].drop(
    columns=[c for c in ["followup", "persistent_disease"] if c in iv])
iv = iv.sort_values(["record_id", "redcap_repeat_instance"]).reset_index(drop=True)
iv["seq"] = iv.groupby("record_id").cumcount() + 1
iv["proc"] = np.select(
    [iv["int_type"].eq(4),
     iv["int_type"].eq(3) & iv["int_inexc_type"].eq(2),
     iv["int_type"].eq(3) & iv["int_inexc_type"].eq(1)],
    [CE, CUR, ID], default="")
iv["surg_label"] = np.where(iv["int_type"].eq(4), CE,
                            iv["int_inexc_type"].map(INEXC).fillna("Incomplete excision (type not recorded)"))


def patient_table(idx_rows):
    """One row per patient from the given index-procedure rows; outcomes judged on that instance."""
    t = idx_rows.set_index("record_id")[["seq", "redcap_repeat_instance", "int_dt", "proc",
                                         "txfail", "txfail_done"]].rename(columns={"proc": "group"})
    t = t.join(base[["followup", "persistent_disease"]])
    t["success"] = np.nan
    t.loc[t["txfail"].eq(1) | t["persistent_disease"].eq(1), "success"] = 0
    t.loc[t["txfail"].eq(0) & t["persistent_disease"].eq(0), "success"] = 1
    t.loc[t["txfail"].isna(), "success"] = np.nan
    t["not_failed"] = 1 - t["txfail"]
    t["reintervention"] = np.select(
        [t["txfail"].eq(0), t["txfail"].eq(1) & t["txfail_done"].eq(2), t["txfail"].eq(1) & t["txfail_done"].eq(1)],
        [0.0, 1.0, 0.0], default=np.nan)
    return t


# ======================= GROUP ASSIGNMENT =======================
flow_rows = [("Eligible patients", len(base))]

# --- Primary: first CE / I&C / I&D received; previous surgery of any type allowed ---
def prior_surgery(rows):
    """1 if the patient had any int_type 3/4 instance before the given index instance."""
    surg_seq = iv[iv["int_type"].isin([3, 4])].groupby("record_id")["seq"].min()
    return (rows["record_id"].map(surg_seq) < rows["seq"]).astype(int).to_numpy()

prim_rows = iv[iv["proc"].isin(GROUPS)].drop_duplicates("record_id").copy()
prim_rows["prior_surgery"] = prior_surgery(prim_rows)
prim_all = patient_table(prim_rows)
prim_all["prior_surgery"] = prim_rows.set_index("record_id")["prior_surgery"]
prim_fu = prim_all[prim_all["followup"].eq(1)]
prim = prim_fu[prim_fu["txfail"].notna()].copy()
flow_rows += [("PRIMARY: had >=1 CE, I&C, or I&D (one group per patient)", len(prim_all)),
              (" ...of whom had an earlier surgery (included)", int(prim_all["prior_surgery"].sum())),
              (" ...followup = 1", len(prim_fu)),
              (" Excluded: txfail missing on index procedure", int(prim_fu["txfail"].isna().sum())),
              (" Analyzable (primary)", len(prim))]
p("\nPrimary: index procedure by group, with earlier surgery of any type (all patients, before follow-up filter):")
p(prim_all.groupby("group")["prior_surgery"].agg(n="size", earlier_surgery="sum").reindex(GROUPS).to_string())

# --- Secondary: every procedure received (overlapping groups, no exclusions) ---
ids = {g: set(iv.loc[iv["proc"].eq(g), "record_id"]) for g in GROUPS}
sec_rows = pd.concat([iv[iv["proc"].eq(g)].drop_duplicates("record_id") for g in GROUPS])
sec_rows["prior_surgery"] = prior_surgery(sec_rows)
sec_all = patient_table(sec_rows)
sec_all["prior_surgery"] = sec_rows["prior_surgery"].to_numpy()
sec_fu = sec_all[sec_all["followup"].eq(1)]
sec = sec_fu[sec_fu["txfail"].notna()].copy()
multi = sum(1 for r in ids[CE] | ids[CUR] | ids[ID] if sum(r in ids[g] for g in GROUPS) > 1)
flow_rows += [("SECONDARY: patient-procedure entries (CE + I&C + I&D)", len(sec_all)),
              (" Unique patients", len(ids[CE] | ids[CUR] | ids[ID])),
              (" Patients in >1 group (counted in each)", multi),
              (" ...entries with followup = 1", len(sec_fu)),
              (" Excluded: txfail missing on index procedure", int(sec_fu["txfail"].isna().sum())),
              (" Analyzable entries (secondary)", len(sec))]
flow = pd.DataFrame(flow_rows, columns=["Step", "n"])
p("\n=== COHORT ===")
p(flow.to_string(index=False))
for nm, df_ in zip(ANALYSES, [prim, sec]):
    p(f"{nm}: " + "; ".join(f"{g} n={int(df_['group'].eq(g).sum())} "
                            f"(earlier surgery {int(df_.loc[df_['group'].eq(g), 'prior_surgery'].sum())})"
                            for g in GROUPS))
DATASETS = dict(zip(ANALYSES, [prim, sec]))


# ======================= RATES =======================
rate_rows = []
for an, df_ in DATASETS.items():
    for col, lbl in OUTCOMES:
        for g in GROUPS:
            s = df_.loc[df_["group"].eq(g), col]; ev = s.dropna()
            k, n = int(ev.sum()), len(ev); lo, hi = cp_ci(k, n)
            rate_rows.append({"Analysis": an, "Outcome": lbl, "Group": g, "Event n": k, "Evaluable": n,
                              "%": k/n*100 if n else np.nan, "95% CI low": lo, "95% CI high": hi,
                              "n (%; 95% CI)": fmt(k, n), "Not evaluable": int(s.isna().sum())})
rates = pd.DataFrame(rate_rows)


# ======================= OVERALL 3-GROUP TEST =======================
def chi_stat(table, expected):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nansum((table - expected)**2 / expected)

def overall_test(df_, col):
    s = df_[["group", col]].dropna()
    present = [g for g in GROUPS if s["group"].eq(g).any()]
    s = s[s["group"].isin(present)]
    y = s[col].astype(int).to_numpy()
    if len(present) < 2 or y.sum() in (0, len(y)):
        return np.nan, np.nan, "not testable"
    code = s["group"].map({g: i for i, g in enumerate(present)}).to_numpy()
    k = len(present)
    obs = np.bincount(code*2 + y, minlength=2*k).reshape(k, 2).astype(float)
    exp = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / obs.sum()
    stat = chi_stat(obs, exp)
    p_asym = chi2_contingency(obs, correction=False)[1]
    rng = np.random.default_rng(SEED); hits = 0
    for _ in range(N_PERM):
        yp = rng.permutation(y)
        t = np.bincount(code*2 + yp, minlength=2*k).reshape(k, 2)
        hits += chi_stat(t, exp) >= stat - 1e-9
    return (hits + 1) / (N_PERM + 1), p_asym, f"Monte Carlo exact ({N_PERM} perms)"

ov_rows = []
for an, df_ in DATASETS.items():
    for col, lbl in OUTCOMES:
        pmc, pas, test = overall_test(df_, col)
        ov_rows.append({"Analysis": an, "Outcome": lbl, "p overall (exact MC)": pmc,
                        "p overall (chi-square, reference)": pas, "Test": test})
overall = pd.DataFrame(ov_rows)


# ======================= PAIRWISE =======================
pw_rows = []
for an, df_ in DATASETS.items():
    for col, lbl in OUTCOMES:
        recs = []
        for g1, g2 in PAIRS:
            a = df_.loc[df_["group"].eq(g1), col].dropna(); b = df_.loc[df_["group"].eq(g2), col].dropna()
            ka, na, kb, nb = int(a.sum()), len(a), int(b.sum()), len(b)
            if na and nb:
                orr, lo, hi, corr = or_woolf(ka, na-ka, kb, nb-kb)
                pv = fisher_exact([[ka, na-ka], [kb, nb-kb]])[1]
            else:
                orr = lo = hi = pv = np.nan; corr = False
            recs.append({"Analysis": an, "Outcome": lbl, "Comparison": f"{g1} vs {g2}",
                         "Group 1": fmt(ka, na), "Group 2": fmt(kb, nb),
                         "k1": ka, "n1": na, "k2": kb, "n2": nb,
                         "OR": orr, "OR 95% CI low": lo, "OR 95% CI high": hi,
                         "Haldane correction": corr, "Fisher p (raw)": pv})
        ps = [r["Fisher p (raw)"] for r in recs]; ok = [i for i, v in enumerate(ps) if pd.notna(v)]
        adj = multipletests([ps[i] for i in ok], method="holm")[1] if ok else []
        for r in recs: r["Fisher p (Holm)"] = np.nan
        for i, v in zip(ok, adj): recs[i]["Fisher p (Holm)"] = v
        pw_rows += recs
pairwise = pd.DataFrame(pw_rows)


# ======================= REPORT =======================
for an in ANALYSES:
    p("\n" + "="*90 + f"\n{an.upper()}\n" + "="*90)
    for col, lbl in OUTCOMES:
        p(f"\n--- {lbl} ---")
        r = rates[rates["Analysis"].eq(an) & rates["Outcome"].eq(lbl)]
        p(r[["Group", "n (%; 95% CI)", "Not evaluable"]].to_string(index=False))
        o = overall[overall["Analysis"].eq(an) & overall["Outcome"].eq(lbl)].iloc[0]
        p(f"Overall 3-group: exact MC p={ptxt(o['p overall (exact MC)'])} "
          f"(chi-square p={ptxt(o['p overall (chi-square, reference)'])})")
        pw = pairwise[pairwise["Analysis"].eq(an) & pairwise["Outcome"].eq(lbl)]
        for _, r_ in pw.iterrows():
            orr = "NA" if pd.isna(r_["OR"]) else f"{r_['OR']:.2f} ({r_['OR 95% CI low']:.2f}-{r_['OR 95% CI high']:.2f})"
            p(f"  {r_['Comparison']}: OR {orr}{' [Haldane]' if r_['Haldane correction'] else ''}; "
              f"Fisher p={ptxt(r_['Fisher p (raw)'])} (Holm {ptxt(r_['Fisher p (Holm)'])})")

    df_ = DATASETS[an]; ns = df_[df_["success"].eq(0)]
    p("\nReasons for non-success:")
    p(pd.DataFrame([{"Group": g,
                     "txfail=1 only": int((ns["group"].eq(g) & ns["txfail"].eq(1) & ~ns["persistent_disease"].eq(1)).sum()),
                     "persistent_disease=1 only": int((ns["group"].eq(g) & ~ns["txfail"].eq(1) & ns["persistent_disease"].eq(1)).sum()),
                     "Both": int((ns["group"].eq(g) & ns["txfail"].eq(1) & ns["persistent_disease"].eq(1)).sum())}
                    for g in GROUPS]).to_string(index=False))
p("\nOR = odds of the outcome in the first group vs the second. OR < 1 for success = lower success.")
p("Comparisons are unadjusted; procedure choice reflects presentation (confounding by indication).")
p("No patients excluded for previous surgery. Secondary groups overlap; its p-values assume independence (approximate).")


# ======================= FIGURES =======================
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUTDIR, name), dpi=300, bbox_inches="tight")
    plt.close(fig); print(f" saved {name}")

# Fig 1 cohort flow
f = flow.iloc[::-1]
fig, ax = plt.subplots(figsize=(9.5, 5))
ax.barh(range(len(f)), f["n"], color=["#55A868" if "Analyzable" in s else "#4C72B0" for s in f["Step"]])
for i, n in enumerate(f["n"]): ax.text(n, i, f" {n}", va="center", fontsize=9)
ax.set_yticks(range(len(f)), [s.strip() for s in f["Step"]], fontsize=8)
ax.set_xlabel("Patients (n)"); ax.set_title("Cohort for procedure comparison (steps are not additive)")
save(fig, "fig1_cohort_flow.png")

# Fig 2 / Fig 4: outcome by procedure, primary and secondary panels
def outcome_figure(col, fname, title):
    lbl = OUT_LABEL[col]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    for ax, an in zip(axes, ANALYSES):
        r = rates[rates["Analysis"].eq(an) & rates["Outcome"].eq(lbl)].set_index("Group").reindex(GROUPS)
        pw = pairwise[pairwise["Analysis"].eq(an) & pairwise["Outcome"].eq(lbl)].set_index("Comparison")
        for i, g in enumerate(GROUPS):
            n = int(r.loc[g, "Evaluable"]); k = int(r.loc[g, "Event n"])
            if n == 0:
                ax.text(i, 3, "n=0", ha="center"); continue
            pc, lo, hi = r.loc[g, "%"], r.loc[g, "95% CI low"], r.loc[g, "95% CI high"]
            ax.bar([i], [pc], 0.6, color=COL[g], yerr=[[pc-lo], [hi-pc]], capsize=5)
            ax.text(i, hi + 2, f"{k}/{n}\n({pc:.1f}%)", ha="center", va="bottom", fontsize=9)
        ticks = [CE] + [f"{g}\nvs CE p={ptxt(pw.loc[f'{g} vs {CE}', 'Fisher p (raw)'])}" for g in [CUR, ID]]
        ax.set_xticks(range(3), ticks, fontsize=9)
        o = overall[overall["Analysis"].eq(an) & overall["Outcome"].eq(lbl)].iloc[0]
        ax.set_title(f"{an}\nOverall exact p={ptxt(o['p overall (exact MC)'])}; "
                     f"I&D vs I&C p={ptxt(pw.loc[f'{ID} vs {CUR}', 'Fisher p (raw)'])}", fontsize=10)
        ax.set_ylim(0, 120)
    axes[0].set_ylabel("Patients (%), exact 95% CI")
    fig.suptitle(title + "\n(pairwise Fisher p unadjusted; Holm-adjusted values in Excel/txt)", fontsize=11)
    save(fig, fname)

outcome_figure("success", "fig2_success_by_procedure.png",
               "Treatment success by procedure (txfail = 0 on index procedure AND no persistent disease)")
outcome_figure("reintervention", "fig4_reintervention_by_procedure.png",
               "Re-intervention after index procedure (txfail_done = 2)")

# Fig 3 forest plot: odds of success, all pairs, both analyses. Red = p<0.05 (raw), black otherwise.
fr = pairwise[pairwise["Outcome"].eq(OUT_LABEL["success"])].reset_index(drop=True)
fig, (ax, tx) = plt.subplots(1, 2, figsize=(14, 0.6*len(fr) + 2.2), sharey=True,
                             gridspec_kw={"width_ratios": [1.1, 1]})
y = np.arange(len(fr))[::-1]
finite = fr[["OR 95% CI low", "OR 95% CI high"]].replace([np.inf, -np.inf], np.nan)
has = finite.notna().any().any()
xlo = max(min(0.05, np.nanmin(finite.values) * 0.8), 1e-3) if has else 0.05
xhi = max(20, np.nanmax(finite.values) * 1.2) if has else 20
cols_x = [0.00, 0.17, 0.34, 0.72, 0.87]
for yi, (_, r) in zip(y, fr.iterrows()):
    sig = pd.notna(r["Fisher p (raw)"]) and r["Fisher p (raw)"] < 0.05
    c = "#C0392B" if sig else "black"; w = "bold" if sig else "normal"
    if pd.notna(r["OR"]):
        ax.plot([r["OR 95% CI low"], r["OR 95% CI high"]], [yi, yi], color=c, lw=1.3)
        ax.plot(r["OR"], yi, "s", color=c, ms=7)
    orr = "NA" if pd.isna(r["OR"]) else f"{r['OR']:.2f} ({r['OR 95% CI low']:.2f}-{r['OR 95% CI high']:.2f})"
    for xpos, txt in zip(cols_x, [f"{r['k1']}/{r['n1']}", f"{r['k2']}/{r['n2']}", orr,
                                  ptxt(r["Fisher p (raw)"]), ptxt(r["Fisher p (Holm)"])]):
        tx.text(xpos, yi, txt, va="center", fontsize=9, color=c, fontweight=w)
for xpos, txt in zip(cols_x, ["Group 1\nsuccess", "Group 2\nsuccess", "OR (95% CI)", "p", "p Holm"]):
    tx.text(xpos, len(fr) - .45, txt, va="bottom", fontsize=9, fontweight="bold")
tx.set_xlim(0, 1); tx.axis("off")
ax.axvline(1, ls="--", color="grey"); ax.set_xscale("log"); ax.set_xlim(xlo, xhi)
ax.set_ylim(-.7, len(fr) + .2)
ax.set_yticks(y, [f"{r['Analysis'].split(':')[0]} | {r['Comparison']}" for _, r in fr.iterrows()], fontsize=8.5)
ax.set_xlabel("Odds ratio of success, group 1 vs group 2 (log scale)\n< 1 = lower success in group 1")
fig.suptitle("Treatment success: pairwise odds ratios (red = Fisher p < 0.05, unadjusted; black = not significant)")
save(fig, "fig3_success_odds_ratio_forest.png")


# ======================= SAVE =======================
plist = pd.concat([prim_all.assign(analysis="Primary (first CE/I&C/I&D)"),
                   sec_all.assign(analysis="Secondary (every procedure, overlapping)")]).reset_index()
notes = pd.DataFrame({"Note": [l.strip() for l in __doc__.strip().splitlines() if l.strip()]})
with pd.ExcelWriter(os.path.join(OUTDIR, "procedure_success_results.xlsx")) as w:
    for name, df_ in [("Cohort flow", flow), ("Rates", rates), ("Overall tests", overall),
                      ("Pairwise", pairwise), ("Patient list", plist), ("Definitions", notes)]:
        df_.to_excel(w, sheet_name=name[:31], index=False)
with open(os.path.join(OUTDIR, "procedure_success_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines))
print(f"\nAll results + 4 figures saved in: {OUTDIR}")
