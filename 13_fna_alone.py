# 13_fna_alone.py
# How effective is FNA alone? Compared with complete excision (#4).
# PART A (stats plan, patient level): FNA (int_type=3 & int_inexc_type=3) is the ONLY intervention
#   instance, followup=1, txfail documented. Comparator = complete excision ONLY (same rules).
# PART B (instance level): every FNA instance vs every complete-excision instance whose txfail is
#   documented (patients with followup=1). Fistula is NOT used here because comp___2 is patient-level.
# Success = txfail=0 | Re-intervention = txfail_done=2 | Fistula = comp___2=1
# Exact (Clopper-Pearson) 95% CI | Fisher's exact test

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import binomtest, fisher_exact

DATA_FILE = "IncidenceGeographicD_DATA_2026-12-06_1834.csv"
OUT_DIR = "13_fna_alone"
os.makedirs(OUT_DIR, exist_ok=True)

df = pd.read_csv(DATA_FILE, low_memory=False)
for c in ["int_type", "int_inexc_type", "txfail", "txfail_done", "followup", "comp___2",
          "inclusion_criteria___10", "redcap_repeat_instance"]:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# Patient-level (non-repeating) row; drop "None of the above" inclusion
base = df[df["redcap_repeat_instrument"].isna()][["record_id", "followup", "comp___2", "inclusion_criteria___10"]]
base = base[base["inclusion_criteria___10"] != 1].rename(columns={"comp___2": "fistula"})

# Intervention instances (row with blank int_type is dropped)
iv = df[(df["redcap_repeat_instrument"] == "interventionsmanagement") & df["int_type"].notna()].copy()
iv = iv[iv["record_id"].isin(base["record_id"])]
iv["n_instances"] = iv.groupby("record_id")["int_type"].transform("size")
iv = iv.drop(columns=["followup", "comp___2"]).merge(base[["record_id", "followup", "fistula"]], on="record_id", how="left")

iv["is_fna"] = (iv["int_type"] == 3) & (iv["int_inexc_type"] == 3)
iv["is_ce"] = iv["int_type"] == 4

def exact_ci(k, n):
    if n == 0:
        return np.nan, np.nan
    ci = binomtest(int(k), int(n)).proportion_ci(confidence_level=0.95, method="exact")
    return 100 * ci.low, 100 * ci.high

def summarize(g, label, outcomes):
    rows = []
    n = len(g)
    for oname, mask in outcomes.items():
        k = int(mask(g).sum())
        lo, hi = exact_ci(k, n)
        rows.append({"Group": label, "Outcome": oname, "k": k, "N": n,
                     "Percent": round(100 * k / n, 1) if n else np.nan,
                     "CI_low_%": round(lo, 1) if n else np.nan,
                     "CI_high_%": round(hi, 1) if n else np.nan})
    return rows

def fisher_rows(s, g1, g2, label):
    out = []
    for o in s["Outcome"].unique():
        a = s[(s.Group == g1) & (s.Outcome == o)].iloc[0]
        b = s[(s.Group == g2) & (s.Outcome == o)].iloc[0]
        if a.N > 0 and b.N > 0:
            OR, p = fisher_exact([[a.k, a.N - a.k], [b.k, b.N - b.k]])
        else:
            OR, p = np.nan, np.nan
        out.append({"Analysis": label, "Outcome": o, f"{g1} k/N": f"{a.k}/{a.N}",
                    f"{g2} k/N": f"{b.k}/{b.N}", "Odds ratio": OR,
                    "Fisher p": p})
    return pd.DataFrame(out)

def plot(s, tests, g1, g2, title, fname):
    outs = list(s["Outcome"].unique())
    x = np.arange(len(outs)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 5))
    for i, (g, col) in enumerate([(g1, "#4C72B0"), (g2, "#DD8452")]):
        d = s[s.Group == g].set_index("Outcome").loc[outs]
        pct = d["Percent"].fillna(0).values
        err = np.vstack([pct - d["CI_low_%"].fillna(0).values, d["CI_high_%"].fillna(0).values - pct])
        bars = ax.bar(x + (i - 0.5) * w, pct, w, yerr=err, capsize=4, color=col,
                      label=f"{g} (n={int(d['N'].iloc[0])})")
        for b, k, n in zip(bars, d["k"], d["N"]):
            ax.text(b.get_x() + b.get_width() / 2, pct[list(bars).index(b)] + 1.5, f"{k}/{n}",
                    ha="center", fontsize=8)
    for xi, o in zip(x, outs):
        p = tests.set_index("Outcome").loc[o, "Fisher p"]
        ax.text(xi, 106, ("p<0.001" if p < 0.001 else f"p={p:.3f}") if pd.notna(p) else "p=NA", ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels(outs)
    ax.set_ylim(0, 115); ax.set_ylabel("Percent")
    ax.set_title(title + "\nError bars = exact 95% CI; p = Fisher's exact", fontsize=10)
    ax.legend(loc="center right", fontsize=9)
    plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, fname), dpi=300); plt.close()

# ---------------- PART A: patient level, per stats plan ----------------
flow = [("Patients with any FNA instance", iv.loc[iv.is_fna, "record_id"].nunique())]
fa = iv[iv.is_fna & (iv.n_instances == 1)]
flow.append(("FNA is the ONLY intervention instance", len(fa)))
fa = fa[fa.followup == 1]; flow.append(("  ...and followup = 1", len(fa)))
fa = fa[fa.txfail.notna()]; flow.append(("  ...and txfail documented  -> FNA-alone cohort", len(fa)))
ce = iv[iv.is_ce & (iv.n_instances == 1) & (iv.followup == 1) & iv.txfail.notna()]
flow.append(("Complete excision ONLY, followup=1, txfail documented", len(ce)))

pt_out = {"Cured (txfail=0)": lambda g: g.txfail == 0,
          "Re-intervention (txfail_done=2)": lambda g: g.txfail_done == 2,
          "Fistula (comp___2)": lambda g: g.fistula == 1}
sA = pd.DataFrame(summarize(fa, "FNA alone", pt_out) + summarize(ce, "Complete excision only", pt_out))
tA = fisher_rows(sA, "FNA alone", "Complete excision only", "A: patient level")
plot(sA, tA, "FNA alone", "Complete excision only",
     "Fig 13a. FNA as the only intervention vs complete excision only (patients)",
     "Fig13a_FNA_alone_vs_CE_only_patients.png")
fa[["record_id", "txfail", "txfail_done", "fistula"]].to_csv(
    os.path.join(OUT_DIR, "13a_fna_alone_patient_list.csv"), index=False)

# ---------------- PART B: instance level ----------------
inst = iv[(iv.followup == 1) & iv.txfail.notna()]
fi = inst[inst.is_fna]; ci_ = inst[inst.is_ce]
flow.append(("FNA instances (followup=1, txfail documented)", len(fi)))
flow.append(("  from N patients", fi.record_id.nunique()))
flow.append(("Complete-excision instances (followup=1, txfail documented)", len(ci_)))
flow.append(("  from N patients", ci_.record_id.nunique()))
inst_out = {"Success (txfail=0)": lambda g: g.txfail == 0,
            "Re-intervention (txfail_done=2)": lambda g: g.txfail_done == 2}
sB = pd.DataFrame(summarize(fi, "FNA instances", inst_out) + summarize(ci_, "Complete excision instances", inst_out))
tB = fisher_rows(sB, "FNA instances", "Complete excision instances", "B: instance level")
plot(sB, tB, "FNA instances", "Complete excision instances",
     "Fig 13b. Outcome of each FNA vs each complete excision (instances)",
     "Fig13b_FNA_vs_CE_instances.png")

# ---------------- SAVE + PRINT ----------------
flow = pd.DataFrame(flow, columns=["Step", "N"])
flow.to_csv(os.path.join(OUT_DIR, "13_cohort_flow.csv"), index=False)
pd.concat([sA.assign(Analysis="A: patient level"), sB.assign(Analysis="B: instance level")]).to_csv(
    os.path.join(OUT_DIR, "13_outcomes_exactCI.csv"), index=False)
pd.concat([tA, tB]).to_csv(os.path.join(OUT_DIR, "13_fisher_tests.csv"), index=False)

pd.set_option("display.width", 200)
print("\nCOHORT FLOW\n", flow.to_string(index=False))
print("\nPART A - PATIENT LEVEL\n", sA.to_string(index=False), "\n", tA.to_string(index=False))
print("\nPART B - INSTANCE LEVEL\n", sB.to_string(index=False), "\n", tB.to_string(index=False))
if len(fa) < 5:
    print(f"\nWARNING: only {len(fa)} FNA-alone patients. Part A is descriptive only; use Part B.")
print(f"\nOutputs saved to: {os.path.abspath(OUT_DIR)}")
