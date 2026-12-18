# 15_time_to_excision.py
# Does time from symptom onset to complete excision affect outcomes?
#
# Cohort: patients with a complete excision (int_type=4) and int_dt, physpresent_dt, priorsymp all present.
# If a patient has >1 complete excision, the FIRST (earliest int_dt) is used.
# Intervals < 0 (excision dated before presentation) are flagged and excluded as date errors.
# Interval (months) = priorsymp + (int_dt - physpresent_dt) / 30.4
# Outcomes:
# Any complication = any comp___1-5 checked (patient-level; requires followup=1)
# Treatment failure = txfail on that complete-excision instance (blank = excluded, not "no")
# Persistent/recurrent disease = persistent_disease (requires followup=1)
# Tests: logistic regression (per month, and per log2 month as sensitivity), Mann-Whitney U,
# Spearman's rho of interval vs time_res.
# ADDED: duration of disease (time_res) vs disease severity (skin and/or fistula involvement),
# Figs 15e-15f; see section at the end of the script.


import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["axes.grid"] = False
from scipy.stats import mannwhitneyu, spearmanr
import statsmodels.api as sm


DATA_FILE = "IncidenceGeographicD_DATA_2026-12-06_1834.csv"
OUT_DIR = "15_time_to_excision"
os.makedirs(OUT_DIR, exist_ok=True)


df = pd.read_csv(DATA_FILE, low_memory=False)
num_cols = ["int_type", "txfail", "followup", "persistent_disease", "priorsymp", "time_res",
            "inclusion_criteria___10"] + [f"comp___{i}" for i in range(1, 6)]
for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")
for c in ["int_dt", "physpresent_dt"]:
    df[c] = pd.to_datetime(df[c], errors="coerce")


# ---------------- PATIENT-LEVEL ----------------
base = df[df["redcap_repeat_instrument"].isna()].copy()
base = base[base["inclusion_criteria___10"] != 1]
comp_cols = [f"comp___{i}" for i in range(1, 6)]
base["any_comp"] = np.where(base["followup"] == 1, (base[comp_cols].fillna(0).max(axis=1) == 1).astype(float), np.nan)
base["persist"] = np.where(base["followup"] == 1, base["persistent_disease"], np.nan)
base = base[["record_id", "physpresent_dt", "priorsymp", "time_res", "followup", "any_comp", "persist"]]


# ---------------- FIRST COMPLETE EXCISION ----------------
iv = df[(df["redcap_repeat_instrument"] == "interventionsmanagement") & (df["int_type"] == 4)]
flow = [("Patients with a complete excision", iv["record_id"].nunique())]
ce = iv[iv["int_dt"].notna()].sort_values(["record_id", "int_dt"]).groupby("record_id").first().reset_index()
ce = ce[["record_id", "int_dt", "txfail"]].merge(base, on="record_id", how="inner")
flow.append((" ...with int_dt", len(ce)))
ce = ce[ce["physpresent_dt"].notna()]; flow.append((" ...and physpresent_dt", len(ce)))
ce = ce[ce["priorsymp"].notna()]; flow.append((" ...and priorsymp", len(ce)))


ce["interval_mo"] = ce["priorsymp"] + (ce["int_dt"] - ce["physpresent_dt"]).dt.days / 30.4
neg = ce[ce["interval_mo"] < 0]
neg[["record_id", "physpresent_dt", "int_dt", "priorsymp", "interval_mo"]].to_csv(
    os.path.join(OUT_DIR, "15_flag_negative_intervals.csv"), index=False)
ce = ce[ce["interval_mo"] >= 0]
flow.append((" ...excluding negative intervals (date errors) -> FINAL COHORT", len(ce)))
flow = pd.DataFrame(flow, columns=["Step", "N"])
flow.to_csv(os.path.join(OUT_DIR, "15_cohort_flow.csv"), index=False)
ce.to_csv(os.path.join(OUT_DIR, "15_patient_level_data.csv"), index=False)


# ---------------- TESTS ----------------
OUTCOMES = {"any_comp": "Any complication", "txfail": "Treatment failure", "persist": "Persistent/recurrent disease"}


def logit(y, x):
    X = sm.add_constant(x)
    try:
        m = sm.Logit(y, X).fit(disp=0)
        OR = np.exp(m.params.iloc[1]); lo, hi = np.exp(m.conf_int().iloc[1])
        return OR, lo, hi, m.pvalues.iloc[1]
    except Exception:
        return np.nan, np.nan, np.nan, np.nan


rows = []
for col, lab in OUTCOMES.items():
    d = ce[ce[col].notna()]
    y = d[col].astype(int); x = d["interval_mo"]
    yes, no = x[y == 1], x[y == 0]
    OR, lo, hi, p = logit(y, x)
    OR2, lo2, hi2, p2 = logit(y, np.log2(x + 1))
    mw_p = mannwhitneyu(yes, no, alternative="two-sided").pvalue if len(yes) and len(no) else np.nan
    rows.append({"Outcome": lab, "N": len(d), "Events": int(y.sum()),
                 "Median interval if YES (IQR)": f"{yes.median():.1f} ({yes.quantile(.25):.1f}-{yes.quantile(.75):.1f})" if len(yes) else "NA",
                 "Median interval if NO (IQR)": f"{no.median():.1f} ({no.quantile(.25):.1f}-{no.quantile(.75):.1f})" if len(no) else "NA",
                 "Mann-Whitney p": mw_p,
                 "OR per month": OR, "OR 95% CI": f"{lo:.2f}-{hi:.2f}", "Logistic p": p,
                 "OR per doubling (log2)": OR2, "OR log2 95% CI": f"{lo2:.2f}-{hi2:.2f}", "Logistic log2 p": p2})
res = pd.DataFrame(rows)
if (res["Events"] < 10).any():
    res["Note"] = np.where(res["Events"] < 10, "<10 events: logistic estimate unstable", "")
res.to_csv(os.path.join(OUT_DIR, "15_outcomes_vs_interval.csv"), index=False)


# Spearman: interval vs time_res
d = ce[ce["time_res"].notna()]
rho, sp_p = spearmanr(d["interval_mo"], d["time_res"])
sp = pd.DataFrame([{"N": len(d), "Spearman rho": rho, "p": sp_p}])
sp.to_csv(os.path.join(OUT_DIR, "15_spearman_interval_vs_time_res.csv"), index=False)


# Descriptives
desc = ce["interval_mo"].describe(percentiles=[.25, .5, .75]).to_frame("Interval (months)")
desc.to_csv(os.path.join(OUT_DIR, "15_interval_descriptives.csv"))


def fmt_p(p):
    return "p=NA" if pd.isna(p) else ("p<0.001" if p < 0.001 else f"p={p:.3f}")


# ---------------- FIGURES ----------------
# Fig 15a: distribution of interval
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.hist(ce["interval_mo"], bins=30, color="#4C72B0", edgecolor="white")
ax.axvline(ce["interval_mo"].median(), color="k", ls="--", label=f"Median {ce['interval_mo'].median():.1f} mo")
ax.set_xlabel("Months from symptom onset to complete excision"); ax.set_ylabel("Patients")
ax.set_title(f"Fig 15a. Time from symptom onset to complete excision (n={len(ce)})", fontsize=10)
ax.legend(); plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "Fig15a_interval_distribution.png"), dpi=300); plt.close()


# Fig 15b: boxplots interval by outcome yes/no (log scale)
fig, axes = plt.subplots(1, 3, figsize=(12, 4.8), sharey=True)
for ax, (col, lab) in zip(axes, OUTCOMES.items()):
    d = ce[ce[col].notna()]
    no, yes = d.loc[d[col] == 0, "interval_mo"], d.loc[d[col] == 1, "interval_mo"]
    ax.boxplot([no + 0.1, yes + 0.1], widths=0.5, showfliers=False)
    ax.set_xticks([1, 2]); ax.set_xticklabels([f"No\n(n={len(no)})", f"Yes\n(n={len(yes)})"])
    for i, v in enumerate([no, yes], start=1):
        ax.scatter(np.random.normal(i, 0.06, len(v)), v + 0.1, s=8, alpha=0.4, color="#4C72B0")
    ax.set_yscale("log"); ax.set_title(lab, fontsize=10)
    p = res.set_index("Outcome").loc[lab, "Mann-Whitney p"]
    ax.text(0.5, 0.97, f"Mann-Whitney {fmt_p(p)}", transform=ax.transAxes, ha="center", va="top", fontsize=9)
axes[0].set_ylabel("Months from symptom onset to excision (+0.1, log scale)")
fig.suptitle("Fig 15b. Time to excision by outcome", fontsize=11)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "Fig15b_interval_by_outcome.png"), dpi=300); plt.close()


# Fig 15c: outcome rate by interval tertile/category
bins = [-0.01, 1, 3, 6, np.inf]; labels = ["<=1 mo", ">1-3 mo", ">3-6 mo", ">6 mo"]
np.random.seed(1)
ce["interval_cat"] = pd.cut(ce["interval_mo"], bins=bins, labels=labels)
fig, ax = plt.subplots(figsize=(8, 5)); w = 0.26; x = np.arange(len(labels))
cat_rows = []
for i, (col, lab) in enumerate(OUTCOMES.items()):
    d = ce[ce[col].notna()]
    g = d.groupby("interval_cat", observed=False)[col].agg(["sum", "count"])
    pct = 100 * g["sum"] / g["count"].replace(0, np.nan)
    bars = ax.bar(x + (i - 1) * w, pct.fillna(0), w, label=lab)
    for b, k, n in zip(bars, g["sum"], g["count"]):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.8, f"{int(k)}/{int(n)}", ha="center", fontsize=7)
    for c_, k, n in zip(labels, g["sum"], g["count"]):
        cat_rows.append({"Outcome": lab, "Interval": c_, "Events": int(k), "N": int(n),
                         "%": round(100 * k / n, 1) if n else np.nan})
pd.DataFrame(cat_rows).to_csv(os.path.join(OUT_DIR, "15_outcomes_by_interval_category.csv"), index=False)
ax.set_xticks(x); ax.set_xticklabels(labels); ax.set_ylabel("Patients with outcome (%)")
ax.set_xlabel("Months from symptom onset to complete excision")
ax.set_title("Fig 15c. Outcome rates by time to excision (descriptive)", fontsize=10)
ax.legend(fontsize=8); plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, "Fig15c_outcomes_by_interval_category.png"), dpi=300); plt.close()


# Fig 15d: scatter interval vs time_res
d = ce[ce["time_res"].notna()]
fig, ax = plt.subplots(figsize=(6.5, 5))
ax.scatter(d["interval_mo"], d["time_res"], s=14, alpha=0.6, color="#4C72B0")
ax.set_xlabel("Months from symptom onset to complete excision")
ax.set_ylabel("Duration of disease, time_res (months)")
ax.set_title(f"Fig 15d. Time to excision vs duration of disease (n={len(d)})\n"
             f"Spearman rho={rho:.2f}, {fmt_p(sp_p)}", fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "Fig15d_interval_vs_time_res.png"), dpi=300); plt.close()


# ---------------- PRINT ----------------
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print("\nCOHORT FLOW\n", flow.to_string(index=False))
print(f"\nInterval: median {ce['interval_mo'].median():.1f} mo "
      f"(IQR {ce['interval_mo'].quantile(.25):.1f}-{ce['interval_mo'].quantile(.75):.1f}), "
      f"range {ce['interval_mo'].min():.1f}-{ce['interval_mo'].max():.1f}")
print("\nOUTCOMES VS INTERVAL\n", res.to_string(index=False))
print("\nSPEARMAN (interval vs time_res)\n", sp.to_string(index=False))


# =====================================================================
# DURATION OF DISEASE (time_res) vs DISEASE SEVERITY (skin / fistula involvement)
# =====================================================================
# Severity definition = SAME AS 06 / 19:
#   skin_fistula = symptoms___4 (fistula) or symptoms___6 (skin color change) at ORIGINAL presentation
#                  (medical-history form), OR lymph_appear___6/7/8 (erythematous / fistula / violaceous)
#                  on ANY physical-exam instance. Imaging and exc_skin are NOT used.
#                  Missing only if every source is blank.
# Breakdown (same sources, split by type):
#   fistula = symptoms___4 or lymph_appear___7
#   skin    = symptoms___6 or lymph_appear___6 or lymph_appear___8
#   -> Neither / Skin only / Fistula only / Skin + fistula
# Outcome: time_res = months from presentation to last known disease identification (patient level).
# Cohorts:
#   A = this script's final cohort (first complete excision, valid interval) with time_res
#   B = all eligible patients (this script's inclusion rule) with time_res, regardless of treatment
# Tests: Mann-Whitney U (any vs none), Kruskal-Wallis (4 groups), pairwise Mann-Whitney vs "Neither"
#        (raw + Holm), Spearman trend across number of features (0 / 1 / 2).
# Caveat: exam findings can be recorded at any visit, so severity may partly reflect the disease course.
from scipy.stats import kruskal
from statsmodels.stats.multitest import multipletests

SF_HX = ["symptoms___4", "symptoms___6"]
SF_PE = ["lymph_appear___6", "lymph_appear___7", "lymph_appear___8"]
FISTULA_SRC = ["symptoms___4", "lymph_appear___7"]
SKIN_SRC = ["symptoms___6", "lymph_appear___6", "lymph_appear___8"]
SEV4 = ["Neither", "Skin only", "Fistula only", "Skin + fistula"]
SEV2 = ["No skin/fistula documented", "Skin and/or fistula"]

# ---- build severity per patient
df["record_id"] = df["record_id"].astype(str)
hx_src = (df[df["redcap_repeat_instrument"].isna()].drop_duplicates("record_id")
          .set_index("record_id")[SF_HX].apply(pd.to_numeric, errors="coerce"))
pe_src = df[df["redcap_repeat_instrument"] == "physical_exam"][["record_id"] + SF_PE].copy()
pe_src[SF_PE] = pe_src[SF_PE].apply(pd.to_numeric, errors="coerce")
pe_src = pe_src.groupby("record_id")[SF_PE].max()
src = hx_src.join(pe_src, how="left")
all_blank = src.isna().all(axis=1)
sev = pd.DataFrame(index=src.index)
sev["fistula"] = src[FISTULA_SRC].eq(1).any(axis=1).astype(float)
sev["skin"] = src[SKIN_SRC].eq(1).any(axis=1).astype(float)
sev["skin_fistula"] = ((sev["fistula"] == 1) | (sev["skin"] == 1)).astype(float)
sev["n_features"] = sev["fistula"] + sev["skin"]
sev["sev4"] = np.select([sev["n_features"].eq(0), sev["skin"].eq(1) & sev["fistula"].eq(0),
                         sev["skin"].eq(0) & sev["fistula"].eq(1)], SEV4[:3], SEV4[3])
sev.loc[all_blank, ["fistula", "skin", "skin_fistula", "n_features", "sev4"]] = np.nan
sev["sev2"] = sev["skin_fistula"].map({0.0: SEV2[0], 1.0: SEV2[1]})
sev = sev.join(src.eq(1).astype(int).add_prefix("src_"))


def fmt_iqr(x):
    x = pd.Series(x).dropna()
    if not len(x): return "n=0"
    return f"n={len(x)}; median {x.median():.1f} (IQR {x.quantile(.25):.1f}-{x.quantile(.75):.1f}); range {x.min():.1f}-{x.max():.1f}"


def severity_analysis(frame, name):
    f = frame[["record_id", "time_res"]].copy()
    f["record_id"] = f["record_id"].astype(str)
    f = f.merge(sev, left_on="record_id", right_index=True, how="left")
    n_start = len(f)
    f = f[f["time_res"].notna() & f["sev2"].notna()].copy()
    flow_s = pd.DataFrame([{"Cohort": name, "Patients": n_start,
                            "With time_res and severity": len(f),
                            "Excluded: time_res blank": int(frame["time_res"].isna().sum()),
                            "Excluded: all severity sources blank": n_start - len(f) - int(frame["time_res"].isna().sum())}])
    rows = []
    # binary
    a = f.loc[f["sev2"] == SEV2[1], "time_res"]; b = f.loc[f["sev2"] == SEV2[0], "time_res"]
    p2 = mannwhitneyu(a, b, alternative="two-sided").pvalue if len(a) and len(b) else np.nan
    for g, x in [(SEV2[0], b), (SEV2[1], a)]:
        rows.append({"Cohort": name, "Comparison": "Any vs none", "Group": g, "N": len(x),
                     "Median months": x.median(), "Q1": x.quantile(.25), "Q3": x.quantile(.75),
                     "Summary": fmt_iqr(x), "p": p2 if g == SEV2[1] else np.nan,
                     "Test": "Mann-Whitney U" if g == SEV2[1] else ""})
    # 4 groups
    grp = {g: f.loc[f["sev4"] == g, "time_res"] for g in SEV4}
    nonempty = [x for x in grp.values() if len(x)]
    p4 = kruskal(*nonempty).pvalue if len(nonempty) >= 2 else np.nan
    raw, recs = [], []
    for g in SEV4:
        x = grp[g]
        pv = (mannwhitneyu(x, grp["Neither"], alternative="two-sided").pvalue
              if g != "Neither" and len(x) and len(grp["Neither"]) else np.nan)
        recs.append({"Cohort": name, "Comparison": "4 groups", "Group": g, "N": len(x),
                     "Median months": x.median(), "Q1": x.quantile(.25), "Q3": x.quantile(.75),
                     "Summary": fmt_iqr(x), "p vs Neither (raw)": pv,
                     "p (Kruskal-Wallis, 4 groups)": p4 if g == "Neither" else np.nan})
        raw.append(pv)
    ok = [i for i, v in enumerate(raw) if pd.notna(v)]
    if ok:
        adj = multipletests([raw[i] for i in ok], method="holm")[1]
        for i, v in zip(ok, adj): recs[i]["p vs Neither (Holm)"] = v
    rows += recs
    rho, p_tr = spearmanr(f["n_features"], f["time_res"]) if f["n_features"].nunique() > 1 else (np.nan, np.nan)
    trend = pd.DataFrame([{"Cohort": name, "N": len(f), "Spearman rho (0/1/2 features vs time_res)": rho, "p": p_tr}])
    return f, flow_s, pd.DataFrame(rows), trend, p2, p4


cohorts_sev = {"A. Complete-excision cohort (this script)": ce,
               "B. All eligible patients": df[df["redcap_repeat_instrument"].isna()
                                             & (df["inclusion_criteria___10"] != 1)]
                                           .drop_duplicates("record_id")}
sev_out = {}
for nm, fr in cohorts_sev.items():
    sev_out[nm] = severity_analysis(fr, nm)
sev_flow = pd.concat([v[1] for v in sev_out.values()], ignore_index=True)
sev_tab = pd.concat([v[2] for v in sev_out.values()], ignore_index=True)
sev_trend = pd.concat([v[3] for v in sev_out.values()], ignore_index=True)
sev_flow.to_csv(os.path.join(OUT_DIR, "15_severity_cohort_flow.csv"), index=False)
sev_tab.to_csv(os.path.join(OUT_DIR, "15_duration_by_severity.csv"), index=False)
sev_trend.to_csv(os.path.join(OUT_DIR, "15_duration_severity_trend.csv"), index=False)
pd.concat([v[0].assign(cohort=k) for k, v in sev_out.items()]).to_csv(
    os.path.join(OUT_DIR, "15_severity_patient_level.csv"), index=False)

# ---- Fig 15e: any skin/fistula vs none; Fig 15f: 4 categories (both cohorts, log scale)
COL2 = ["#999999", "#DD8452"]; COL4 = ["#999999", "#4C72B0", "#C44E52", "#8172B3"]
for fname, groups, cols, pkey, title in [
        ("Fig15e_duration_by_skin_fistula.png", SEV2, COL2, "binary",
         "Fig 15e. Duration of disease by skin/fistula involvement"),
        ("Fig15f_duration_by_severity_category.png", SEV4, COL4, "four",
         "Fig 15f. Duration of disease by type of skin/fistula involvement")]:
    fig, axes = plt.subplots(1, 2, figsize=(13 if pkey == "four" else 11, 5.2), sharey=True)
    for ax, (nm, (f, _, _, _, p2, p4)) in zip(axes, sev_out.items()):
        col = "sev2" if pkey == "binary" else "sev4"
        data = [f.loc[f[col] == g, "time_res"] for g in groups]
        plot = [x.to_numpy() + 0.1 if len(x) else np.array([np.nan]) for x in data]
        bp = ax.boxplot(plot, patch_artist=True, widths=0.5, showfliers=False,
                        medianprops={"color": "black", "linewidth": 2})
        for patch, c_ in zip(bp["boxes"], cols): patch.set_facecolor(c_); patch.set_alpha(0.45)
        rng_ = np.random.default_rng(7)
        for i, (x, c_) in enumerate(zip(data, cols), start=1):
            ax.scatter(i + rng_.uniform(-0.12, 0.12, len(x)), x + 0.1, s=9, alpha=0.5, color=c_, zorder=3)
        ax.set_xticks(range(1, len(groups) + 1),
                      [f"{g.replace('No skin/fistula documented', 'None documented')}\n(n={len(x)}"
                       + (f"; median {x.median():.1f})" if len(x) else ")") for g, x in zip(groups, data)],
                      fontsize=8.5)
        ptest = (f"Mann-Whitney {fmt_p(p2)}" if pkey == "binary" else f"Kruskal-Wallis {fmt_p(p4)}")
        ax.set_title(f"{nm}\n{ptest}", fontsize=10)
        ax.set_yscale("log")
    axes[0].set_ylabel("Duration of disease, time_res (months, +0.1, log scale)")
    fig.suptitle(title + "\n(skin/fistula: presentation symptoms or any physical exam; same definition as 06/19)",
                 fontsize=11)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, fname), dpi=300); plt.close()

print("\nDURATION OF DISEASE vs SEVERITY - COHORT\n", sev_flow.to_string(index=False))
print("\nSeverity sources (patients with box checked, all eligible):\n", src.eq(1).sum().to_string())
print("\nDURATION OF DISEASE (time_res) BY SEVERITY\n",
      sev_tab[["Cohort", "Comparison", "Group", "Summary", "p", "p (Kruskal-Wallis, 4 groups)",
               "p vs Neither (raw)", "p vs Neither (Holm)"]].to_string(index=False))
print("\nTREND (number of features 0/1/2 vs time_res)\n", sev_trend.to_string(index=False))
print("Note: time_res spans the whole treatment course; severity findings may be recorded at any visit.")

print(f"\nOutputs saved to: {os.path.abspath(OUT_DIR)}")
