"""
Stats plan #6 - Antibiotics vs observation
Pediatric cervicofacial NTM (REDCap raw export)

Run (PowerShell):
    cd "C:\\Users\\M338087.MFAD\\Atypical Myco\\Atypical_Myco_Analysis"
    python 08_antibiotics_vs_observation.py

Outputs go to folder "08_antibiotics_vs_observation" (created next to this script):
    abx_vs_observation_results.xlsx   (all tables, one sheet each)
    abx_vs_observation_results.txt    (console printout)
    fig1_cohort_flow.png
    fig2_success_by_group.png
    fig3_odds_ratio_forest.png
    fig4_time_res_boxplot.png
    fig5_kaplan_meier.png

------------------------------------------------------------------------------------------
DEFINITIONS
------------------------------------------------------------------------------------------
First intervention : lowest redcap_repeat_instance of interventionsmanagement
                     (observation instances have no int_dt in REDCap, so dates cannot order them).
Cohort             : first intervention int_type in (1 = observation, 2 = antibiotics) AND followup = 1
Excluded           : txfail missing on the first intervention
Success (primary)  : txfail = 0 on first intervention AND persistent_disease = 0
                     (txfail = 1 OR persistent_disease = 1 -> not success;
                      txfail = 0 with persistent_disease blank -> not evaluable)
Secondary outcome  : first-intervention success alone (txfail = 0)
Covariates         : age (years, REDCap calc), priorsymp (months of symptoms before presentation),
                     fistula = lymph_appear___7 checked on the BASELINE physical exam
                     (earliest pe_dt; instance number if dates missing).
                     Sensitivity: fistula on ANY physical exam instance.
Unadjusted test    : Fisher's exact (always reported; used when any expected count < 5),
                     chi-square also reported. OR with Woolf 95% CI (Haldane +0.5 if a cell is 0).
Adjusted model     : logistic regression, success ~ antibiotics + age + priorsymp + fistula
                     (complete cases). Standard maximum likelihood is attempted; because the
                     observation group is small, FIRTH penalized logistic regression is also
                     fit (handles sparse data / separation). Report Firth if they disagree.
time_res           : months from presentation to LAST KNOWN DISEASE IDENTIFICATION
                     (not a true time-to-cure). Mann-Whitney U between groups.
Kaplan-Meier       : time = time_res; event = disease resolved at last follow-up
                     (persistent_disease = 0); censored = persistent_disease = 1.
                     Log-rank test. Interpret cautiously (see time_res definition).
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta, fisher_exact, chi2_contingency, mannwhitneyu, chi2, norm

warnings.filterwarnings("ignore")
try:
    from statsmodels.tools.sm_exceptions import ConvergenceWarning
    warnings.simplefilter("ignore", ConvergenceWarning)
except Exception:
    pass

# ===================== SETTINGS =====================
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "IncidenceGeographicD_DATA_2026-12-06_1834.csv")
EXCLUDE_NONE_OF_ABOVE = True
OUTDIR = os.path.join(HERE, "08_antibiotics_vs_observation")
os.makedirs(OUTDIR, exist_ok=True)
# ====================================================

GROUPS = {1: "Observation", 2: "Antibiotics"}
COL = {"Observation": "#CCB974", "Antibiotics": "#DD8452"}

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
    return (f"n={len(x)}, median {x.median():.1f} (IQR {x.quantile(.25):.1f}-{x.quantile(.75):.1f}), "
            f"range {x.min():.1f}-{x.max():.1f}")

def or_woolf(a, b, c, d):
    """OR for [[a,b],[c,d]] with Woolf CI; Haldane +0.5 if any cell is 0."""
    corr = any(v == 0 for v in (a, b, c, d))
    if corr: a, b, c, d = a+.5, b+.5, c+.5, d+.5
    orr = (a*d)/(b*c); se = np.sqrt(1/a + 1/b + 1/c + 1/d)
    return orr, np.exp(np.log(orr) - 1.96*se), np.exp(np.log(orr) + 1.96*se), corr

def firth_logit(X, y, maxiter=200, tol=1e-8):
    """Firth penalized logistic regression. X includes intercept column. Returns beta, se, p."""
    X = np.asarray(X, float); y = np.asarray(y, float)
    b = np.zeros(X.shape[1])
    for _ in range(maxiter):
        pr = 1 / (1 + np.exp(-X @ b)); W = pr * (1 - pr)
        info = X.T @ (X * W[:, None]); inv = np.linalg.inv(info)
        h = np.einsum("ij,jk,ik->i", X * np.sqrt(W)[:, None], inv, X * np.sqrt(W)[:, None])
        U = X.T @ (y - pr + h * (0.5 - pr))
        step = inv @ U
        mx = np.max(np.abs(step))
        if mx > 5: step = step * 5 / mx          # step limiting for stability
        b = b + step
        if np.max(np.abs(step)) < tol: break
    pr = 1 / (1 + np.exp(-X @ b)); W = pr * (1 - pr)
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ (X * W[:, None]))))
    pv = 2 * (1 - norm.cdf(np.abs(b / se)))
    return b, se, pv

def km(time, event):
    """Kaplan-Meier estimate of probability of NOT yet resolved. Returns step times, surv."""
    t = np.asarray(time, float); e = np.asarray(event, int)
    o = np.argsort(t); t, e = t[o], e[o]
    times, surv, s = [0.0], [1.0], 1.0
    for ut in np.unique(t[e == 1]):
        at_risk = (t >= ut).sum(); d = ((t == ut) & (e == 1)).sum()
        s *= 1 - d / at_risk; times.append(ut); surv.append(s)
    return np.array(times), np.array(surv)

def km_median(times, surv):
    below = np.where(surv <= 0.5)[0]
    return times[below[0]] if len(below) else np.nan

def logrank(t1, e1, t2, e2):
    t = np.r_[t1, t2]; e = np.r_[e1, e2]; g = np.r_[np.zeros(len(t1)), np.ones(len(t2))]
    O_E, V = 0.0, 0.0
    for ut in np.unique(t[e == 1]):
        r = t >= ut; n = r.sum(); n1 = (r & (g == 0)).sum()
        d = ((t == ut) & (e == 1)).sum(); d1 = ((t == ut) & (e == 1) & (g == 0)).sum()
        O_E += d1 - d * n1 / n
        if n > 1: V += d * (n1/n) * (1 - n1/n) * (n - d) / (n - 1)
    stat = O_E**2 / V if V > 0 else np.nan
    return stat, (1 - chi2.cdf(stat, 1)) if pd.notna(stat) else np.nan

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
for c in ["followup", "persistent_disease", "time_res", "age", "priorsymp"]:
    base[c] = num(base[c])

# ---------- first intervention ----------
iv = d[d["redcap_repeat_instrument"].eq("interventionsmanagement") & d["record_id"].isin(base.index)].copy()
for c in ["int_type", "txfail", "redcap_repeat_instance", "int_clinobs_length", "int_abx_length"]:
    iv[c] = num(iv[c])
iv = iv[iv["int_type"].isin([1, 2, 3, 4])].sort_values(["record_id", "redcap_repeat_instance"])
n_int = iv.groupby("record_id").size()
first = iv.drop_duplicates("record_id").set_index("record_id")
second = iv.groupby("record_id").nth(1).set_index("record_id")["int_type"] if len(iv) else pd.Series(dtype=float)

# ---------- fistula (lymph_appear___7) from physical exam ----------
pe = d[d["redcap_repeat_instrument"].eq("physical_exam") & d["record_id"].isin(base.index)].copy()
pe["pe_dt_parsed"] = pd.to_datetime(pe["pe_dt"], errors="coerce")
pe["redcap_repeat_instance"] = num(pe["redcap_repeat_instance"])
pe["lymph_appear___7"] = num(pe["lymph_appear___7"])
pe = pe.sort_values(["record_id", "pe_dt_parsed", "redcap_repeat_instance"], na_position="last")
fistula_baseline = pe.drop_duplicates("record_id").set_index("record_id")["lymph_appear___7"]
fistula_any = pe.groupby("record_id")["lymph_appear___7"].max()

# ---------- cohort ----------
c = base[["record_id", "followup", "persistent_disease", "time_res", "age", "priorsymp"]].copy()
c["first_int_type"] = first["int_type"]
c["txfail_first"] = first["txfail"]
c["n_interventions"] = n_int
c["second_int_type"] = second
c["obs_length_wk"] = first["int_clinobs_length"]
c["abx_length_mo"] = first["int_abx_length"]
c["abx_regimen"] = first["int_abx_regimen"]
c["fistula"] = fistula_baseline
c["fistula_any_pe"] = fistula_any

flow_rows = [("Eligible patients", len(base)),
             ("Patients with >=1 recorded intervention", int(c["first_int_type"].notna().sum())),
             ("First intervention = observation", int(c["first_int_type"].eq(1).sum())),
             ("First intervention = antibiotics", int(c["first_int_type"].eq(2).sum()))]
co = c[c["first_int_type"].isin([1, 2]) & c["followup"].eq(1)].copy()
co["group"] = co["first_int_type"].map(GROUPS)
co["abx"] = co["first_int_type"].eq(2).astype(int)
flow_rows += [("First obs/abx AND followup = 1", len(co)),
              ("  Observation", int(co["group"].eq("Observation").sum())),
              ("  Antibiotics", int(co["group"].eq("Antibiotics").sum())),
              ("  Excluded: txfail missing", int(co["txfail_first"].isna().sum()))]
co = co[co["txfail_first"].notna()].copy()

co["success"] = np.nan
co.loc[co["txfail_first"].eq(1) | co["persistent_disease"].eq(1), "success"] = 0
co.loc[co["txfail_first"].eq(0) & co["persistent_disease"].eq(0), "success"] = 1
co["success_txfail_only"] = 1 - co["txfail_first"]
flow_rows += [("  Excluded: txfail=0 but persistent_disease missing", int(co["success"].isna().sum())),
              ("Analyzable (primary outcome)", int(co["success"].notna().sum())),
              ("  Observation", int((co["success"].notna() & co["group"].eq("Observation")).sum())),
              ("  Antibiotics", int((co["success"].notna() & co["group"].eq("Antibiotics")).sum()))]
flow = pd.DataFrame(flow_rows, columns=["Step", "n"])
p("\n=== COHORT ===\n" + flow.to_string(index=False))
an = co[co["success"].notna()].copy()
n_obs = int(an["group"].eq("Observation").sum())
if n_obs < 10:
    p(f"\n*** WARNING: only {n_obs} observation patients are analyzable. All comparisons are "
      f"underpowered; adjusted models are exploratory. ***")

# ---------- baseline characteristics ----------
p("\n=== BASELINE CHARACTERISTICS ===")
rows = []
for lbl, col in [("Age (years)", "age"), ("Symptom duration before presentation (months)", "priorsymp")]:
    r = {"Variable": lbl}
    for gname in GROUPS.values():
        r[gname] = med_iqr(an.loc[an["group"].eq(gname), col])
    x1 = an.loc[an["group"].eq("Observation"), col].dropna(); x2 = an.loc[an["group"].eq("Antibiotics"), col].dropna()
    r["p (Mann-Whitney)"] = round(mannwhitneyu(x1, x2).pvalue, 4) if len(x1) and len(x2) else np.nan
    rows.append(r)
for lbl, col in [("Fistula, baseline PE (lymph_appear___7)", "fistula"), ("Fistula, any PE", "fistula_any_pe")]:
    r = {"Variable": lbl}
    ks = []
    for gname in GROUPS.values():
        s = an.loc[an["group"].eq(gname), col]; k = int(s.eq(1).sum()); n = int(s.notna().sum())
        r[gname] = f"{k}/{n} ({k/n*100:.1f}%)" if n else "0/0"; r[f"{gname} missing"] = int(s.isna().sum()); ks.append((k, n))
    (k1, n1), (k2, n2) = ks
    r["p (Fisher)"] = round(fisher_exact([[k1, n1-k1], [k2, n2-k2]])[1], 4) if n1 and n2 else np.nan
    rows.append(r)
r = {"Variable": "Observation length (weeks)", "Observation": med_iqr(an.loc[an["group"].eq("Observation"), "obs_length_wk"]),
     "Antibiotics": ""}
rows.append(r)
r = {"Variable": "First antibiotic course length (months)", "Observation": "",
     "Antibiotics": med_iqr(an.loc[an["group"].eq("Antibiotics"), "abx_length_mo"])}
rows.append(r)
baseline = pd.DataFrame(rows); p(baseline.to_string(index=False))

# ---------- unadjusted success ----------
p("\n=== SUCCESS BY FIRST INTERVENTION (unadjusted) ===")
succ_rows, test_rows = [], []
for out_col, out_lbl in [("success", "Primary: txfail=0 AND persistent_disease=0"),
                         ("success_txfail_only", "Secondary: first-intervention txfail=0")]:
    dd = co if out_col == "success_txfail_only" else an
    cnt = {}
    for gname in GROUPS.values():
        s = dd.loc[dd["group"].eq(gname), out_col].dropna(); k, n = int(s.sum()), len(s); lo, hi = cp_ci(k, n)
        cnt[gname] = (k, n)
        succ_rows.append({"Outcome": out_lbl, "Group": gname, "Success n": k, "N": n,
                          "Success %": round(k/n*100, 1) if n else np.nan,
                          "95% CI low": round(lo, 1) if n else np.nan, "95% CI high": round(hi, 1) if n else np.nan,
                          "n (%; 95% CI)": fmt(k, n)})
    (ka, na), (ko, no) = cnt["Antibiotics"], cnt["Observation"]
    tab = np.array([[ka, na-ka], [ko, no-ko]])
    if na and no:
        fp = fisher_exact(tab)[1]
        chi_p = chi2_contingency(tab)[1] if (tab.sum(0) > 0).all() and (tab.sum(1) > 0).all() else np.nan
        exp_min = chi2_contingency(tab)[3].min() if not np.isnan(chi_p) else np.nan
        orr, lo, hi, corr = or_woolf(*tab.ravel())
    else:
        fp = chi_p = exp_min = orr = lo = hi = np.nan; corr = False
    test_rows.append({"Outcome": out_lbl, "OR (antibiotics vs observation)": round(orr, 3),
                      "95% CI low": round(lo, 3), "95% CI high": round(hi, 3),
                      "Haldane correction": corr, "Fisher exact p": round(fp, 4),
                      "Chi-square p": round(chi_p, 4) if pd.notna(chi_p) else np.nan,
                      "Min expected count": round(exp_min, 2) if pd.notna(exp_min) else np.nan,
                      "Test to report": "Fisher" if (pd.isna(exp_min) or exp_min < 5) else "Chi-square"})
succ = pd.DataFrame(succ_rows); tests = pd.DataFrame(test_rows)
p(succ.to_string(index=False)); p(""); p(tests.to_string(index=False))

# subsequent management
p("\nNext intervention after the first observation/antibiotic intervention:")
nxt = an["second_int_type"].map({1: "Observation", 2: "Antibiotics", 3: "Incomplete excision/biopsy",
                                 4: "Complete excision"}).fillna("None recorded")
next_tab = pd.crosstab(nxt, an["group"], margins=True, margins_name="Total"); p(next_tab.to_string())

# ---------- adjusted logistic regression ----------
p("\n=== MULTIVARIABLE LOGISTIC REGRESSION: success ~ antibiotics + age + priorsymp + fistula ===")
reg_rows = []
for fist_col, fist_lbl in [("fistula", "baseline PE"), ("fistula_any_pe", "any PE (sensitivity)")]:
    m = an[["success", "abx", "age", "priorsymp", fist_col]].dropna().rename(columns={fist_col: "fistula"})
    terms = ["abx", "age", "priorsymp", "fistula"]
    p(f"\nFistula from {fist_lbl}: complete cases n={len(m)} "
      f"(observation {int((m['abx']==0).sum())}, antibiotics {int((m['abx']==1).sum())}, "
      f"successes {int(m['success'].sum())})")
    if len(m) < 10 or m["abx"].nunique() < 2 or m["success"].nunique() < 2:
        p("  Not estimable (too few cases, or no variation in group/outcome)."); continue
    X = np.column_stack([np.ones(len(m)), m[terms].to_numpy(float)])
    # standard ML
    try:
        import statsmodels.api as sm
        res = sm.Logit(m["success"].to_numpy(float), X).fit(disp=0, maxiter=200)
        ci = res.conf_int()
        ml_ok = res.mle_retvals.get("converged", True) and np.all(np.abs(res.params) < 15)
        for i, t in enumerate(terms, start=1):
            reg_rows.append({"Fistula definition": fist_lbl, "Method": "Standard ML" + ("" if ml_ok else " (UNSTABLE - separation)"),
                             "Term": t, "OR": round(np.exp(res.params[i]), 3),
                             "95% CI low": round(np.exp(ci[i, 0]), 3), "95% CI high": round(np.exp(ci[i, 1]), 3),
                             "p": round(res.pvalues[i], 4), "n": len(m)})
    except Exception as e:
        p(f"  Standard ML failed: {e}")
    # Firth
    try:
        b, se, pv = firth_logit(X, m["success"].to_numpy(float))
        for i, t in enumerate(terms, start=1):
            reg_rows.append({"Fistula definition": fist_lbl, "Method": "Firth penalized", "Term": t,
                             "OR": round(np.exp(b[i]), 3), "95% CI low": round(np.exp(b[i] - 1.96*se[i]), 3),
                             "95% CI high": round(np.exp(b[i] + 1.96*se[i]), 3), "p": round(pv[i], 4), "n": len(m)})
    except Exception as e:
        p(f"  Firth failed: {e}")
reg = pd.DataFrame(reg_rows)
if len(reg):
    reg["Term"] = reg["Term"].map({"abx": "Antibiotics (vs observation)", "age": "Age (per year)",
                                   "priorsymp": "Symptom duration (per month)", "fistula": "Fistula"})
    p(reg.to_string(index=False))
p("Note: age is REDCap-calculated (rounded down years); priorsymp missing reduces the complete-case sample.")

# ---------- time_res ----------
p("\n=== TIME_RES (presentation -> last known disease identification, months) ===")
tr_rows = []
for gname in GROUPS.values():
    s = an.loc[an["group"].eq(gname)]
    tr_rows.append({"Group": gname, "All analyzable": med_iqr(s["time_res"]),
                    "Success only": med_iqr(s.loc[s["success"].eq(1), "time_res"]),
                    "time_res missing": int(s["time_res"].isna().sum())})
x_obs = an.loc[an["group"].eq("Observation"), "time_res"].dropna()
x_abx = an.loc[an["group"].eq("Antibiotics"), "time_res"].dropna()
p_mw = mannwhitneyu(x_obs, x_abx).pvalue if len(x_obs) and len(x_abx) else np.nan
s_obs = an.loc[an["group"].eq("Observation") & an["success"].eq(1), "time_res"].dropna()
s_abx = an.loc[an["group"].eq("Antibiotics") & an["success"].eq(1), "time_res"].dropna()
p_mw_s = mannwhitneyu(s_obs, s_abx).pvalue if len(s_obs) and len(s_abx) else np.nan
tr_rows.append({"Group": "Mann-Whitney U p", "All analyzable": round(p_mw, 4) if pd.notna(p_mw) else "not testable",
                "Success only": round(p_mw_s, 4) if pd.notna(p_mw_s) else "not testable", "time_res missing": ""})
tr_tab = pd.DataFrame(tr_rows); p(tr_tab.to_string(index=False))

# Kaplan-Meier
p("\n=== KAPLAN-MEIER: time to resolution (event = persistent_disease = 0; censored = 1) ===")
kmd = an[an["time_res"].notna() & an["persistent_disease"].notna()].copy()
kmd["event"] = kmd["persistent_disease"].eq(0).astype(int)
km_rows, curves = [], {}
for gname in GROUPS.values():
    s = kmd[kmd["group"].eq(gname)]
    if len(s):
        tt, ss = km(s["time_res"], s["event"]); curves[gname] = (tt, ss, s)
        km_rows.append({"Group": gname, "N": len(s), "Resolved (events)": int(s["event"].sum()),
                        "Censored (persistent disease)": int((1 - s["event"]).sum()),
                        "KM median time to resolution (months)": round(km_median(tt, ss), 2)})
o = kmd[kmd["group"].eq("Observation")]; a_ = kmd[kmd["group"].eq("Antibiotics")]
lr_stat, lr_p = logrank(o["time_res"].to_numpy(), o["event"].to_numpy(), a_["time_res"].to_numpy(), a_["event"].to_numpy()) \
    if len(o) and len(a_) else (np.nan, np.nan)
km_tab = pd.DataFrame(km_rows)
km_tab.loc[len(km_tab)] = {"Group": "Log-rank", "N": "", "Resolved (events)": "",
                           "Censored (persistent disease)": f"chi2={lr_stat:.3f}" if pd.notna(lr_stat) else "",
                           "KM median time to resolution (months)": f"p={lr_p:.4f}" if pd.notna(lr_p) else "not testable"}
p(km_tab.to_string(index=False))

# ======================= FIGURES =======================
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUTDIR, name), dpi=300); plt.close(fig); print(f"  saved {name}")

# Fig 1 cohort flow
fig, ax = plt.subplots(figsize=(9, 4.5))
f = flow.iloc[::-1]
ax.barh(range(len(f)), f["n"], color="#4C72B0")
for i, n in enumerate(f["n"]): ax.text(n, i, f" {n}", va="center", fontsize=9)
ax.set_yticks(range(len(f)), [s.strip() for s in f["Step"]], fontsize=8)
ax.set_xlabel("Patients (n)"); ax.set_title("Antibiotics vs observation: cohort (steps are not additive)")
save(fig, "fig1_cohort_flow.png")

# Fig 2 success by group
prim = succ[succ["Outcome"].str.startswith("Primary")].reset_index(drop=True)
fp_prim = tests.iloc[0]["Fisher exact p"]
fig, ax = plt.subplots(figsize=(8, 3))
pc = prim["Success %"].fillna(0).to_numpy(); lo = prim["95% CI low"].fillna(0).to_numpy(); hi = prim["95% CI high"].fillna(0).to_numpy()
ax.barh(range(len(prim)), pc, color=[COL[g_] for g_ in prim["Group"]], height=0.5,
        xerr=[np.clip(pc - lo, 0, None), np.clip(hi - pc, 0, None)], capsize=5)
for i, r in prim.iterrows():
    ax.text(hi[i] + 1, i, f"{int(r['Success n'])}/{int(r['N'])} ({pc[i]:.1f}%)", va="center")
ax.set_yticks(range(len(prim)), [f"{g_} first" for g_ in prim["Group"]]); ax.invert_yaxis()
ax.set_xlim(0, 125); ax.set_xlabel("Treatment success (%), exact 95% CI")
ax.set_title("Success: observation vs antibiotics as first management\n"
             f"(txfail=0 AND no persistent disease; Fisher p={fp_prim:.3f})" if pd.notna(fp_prim) else "")
save(fig, "fig2_success_by_group.png")

# Fig 3 forest plot (antibiotics vs observation OR)
forest = [("Unadjusted (Woolf)", tests.iloc[0]["OR (antibiotics vs observation)"], tests.iloc[0]["95% CI low"],
           tests.iloc[0]["95% CI high"])]
if len(reg):
    for _, r in reg[reg["Term"].eq("Antibiotics (vs observation)")].iterrows():
        forest.append((f"Adjusted, {r['Method'].replace(' (UNSTABLE - separation)', ' [unstable]')}, fistula {r['Fistula definition'].split(' (')[0]}",
                       r["OR"], r["95% CI low"], r["95% CI high"]))
fdf = pd.DataFrame(forest, columns=["Model", "OR", "lo", "hi"]).dropna()
fig, ax = plt.subplots(figsize=(8.5, 0.6 * len(fdf) + 1.6))
for i, r in fdf.iterrows():
    ax.plot([r["lo"], r["hi"]], [i, i], color="black"); ax.plot(r["OR"], i, "s", color="#DD8452", ms=8)
    ax.text(1.02, i, f"{r['OR']:.2f} ({r['lo']:.2f}-{r['hi']:.2f})", transform=ax.get_yaxis_transform(), va="center", fontsize=8)
ax.axvline(1, ls="--", color="grey"); ax.set_xscale("log")
ax.set_yticks(range(len(fdf)), fdf["Model"], fontsize=8); ax.invert_yaxis()
ax.set_xlabel("Odds ratio for success, antibiotics vs observation (log scale)")
ax.set_title("Antibiotics vs observation: odds of treatment success")
save(fig, "fig3_odds_ratio_forest.png")

# Fig 4 time_res boxplot
fig, ax = plt.subplots(figsize=(7, 4))
data = [x_obs, x_abx]; names = ["Observation", "Antibiotics"]
bp = ax.boxplot(data, patch_artist=True, widths=0.5, showfliers=False)
rng = np.random.default_rng(1)
for i, (x, nm) in enumerate(zip(data, names), start=1):
    bp["boxes"][i-1].set_facecolor(COL[nm]); bp["boxes"][i-1].set_alpha(0.5)
    ax.scatter(i + rng.uniform(-.12, .12, len(x)), x, s=10, color=COL[nm], alpha=.7, zorder=3)
ax.set_xticks([1, 2], [f"{nm} first (n={len(x)})" for nm, x in zip(names, data)])
ax.set_ylabel("time_res (months)")
ax.set_title("Duration of disease: presentation to last known disease identification"
             + (f"\nMann-Whitney p={p_mw:.3f}" if pd.notna(p_mw) else ""), fontsize=10)
save(fig, "fig4_time_res_boxplot.png")

# Fig 5 Kaplan-Meier
fig, ax = plt.subplots(figsize=(7.5, 4.5))
for gname, (tt, ss, s) in curves.items():
    ax.step(tt, ss, where="post", color=COL[gname], lw=2, label=f"{gname} first (n={len(s)}, events={int(s['event'].sum())})")
    cens = s.loc[s["event"].eq(0), "time_res"].to_numpy()
    if len(cens):
        ax.plot(cens, [ss[np.searchsorted(tt, c_, side="right") - 1] for c_ in cens], "|", color=COL[gname], ms=10, mew=2)
ax.set_xlabel("time_res (months from presentation)"); ax.set_ylabel("Proportion with unresolved disease")
ax.set_ylim(0, 1.05); ax.legend(frameon=False, fontsize=8)
ax.set_title("Kaplan-Meier: time to disease resolution"
             + (f"\nlog-rank p={lr_p:.3f}" if pd.notna(lr_p) else ""), fontsize=10)
save(fig, "fig5_kaplan_meier.png")

# ======================= SAVE =======================
patient_list = co[["record_id", "group", "txfail_first", "persistent_disease", "success", "success_txfail_only",
                   "age", "priorsymp", "fistula", "fistula_any_pe", "time_res", "n_interventions",
                   "second_int_type", "obs_length_wk", "abx_length_mo", "abx_regimen"]]
notes = pd.DataFrame({"Note": [l.strip() for l in __doc__.strip().splitlines() if l.strip()]})
with pd.ExcelWriter(os.path.join(OUTDIR, "abx_vs_observation_results.xlsx")) as w:
    for name, df_, idx_ in [("Cohort flow", flow, False), ("Baseline", baseline, False),
                            ("Success", succ, False), ("Tests & OR", tests, False),
                            ("Next intervention", next_tab, True), ("Logistic regression", reg, False),
                            ("time_res", tr_tab, False), ("Kaplan-Meier", km_tab, False),
                            ("Patient list", patient_list, False), ("Definitions", notes, False)]:
        df_.to_excel(w, sheet_name=name[:31], index=idx_)
with open(os.path.join(OUTDIR, "abx_vs_observation_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines))
print(f"\nAll results + 5 figures saved in: {OUTDIR}")
