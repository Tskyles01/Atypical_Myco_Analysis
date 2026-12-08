# 14_lymph_node_analysis.py
# Which lymph node levels are most often infected (from PATHOLOGY READS), and with what symptoms?
#
# Infected node level (primary definition) = that level's pathology read is checked for
#   necrotizing/caseating granulomas (___1) OR AFB+ (___4)   [matches inclusion criterion 2]
# Sensitivity definition = any granulomatous finding: ___1, ___2 (non-necrotizing), ___3 (giant cells), ___4
# Level counted once per patient (infected if positive in ANY intervention instance).
# Denominator for "% infected" = patients with >=1 pathology read checked at any level.
# Symptoms = symptoms at presentation (symptoms___0-6) and exam findings ever recorded (lymph_appear___1-8).
# Fisher's exact: symptom in patients WITH vs WITHOUT that infected level.

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["axes.grid"] = False
from scipy.stats import binomtest, fisher_exact

DATA_FILE = "IncidenceGeographicD_DATA_2026-12-06_1834.csv"
OUT_DIR = "14_lymph_node_analysis"
os.makedirs(OUT_DIR, exist_ok=True)

LEVELS = {  # pathology-read suffix : label
    "lvl1a": "Level Ia", "lvl1b": "Level Ib", "lvl2a": "Level IIa", "lvl2b": "Level IIb",
    "lvl3": "Level III", "lvl4": "Level IV", "lvl5a": "Level Va", "lvl5b": "Level Vb",
    "lvl6": "Level VI", "pot": "Parotid", "pph": "Parapharyngeal", "smg": "Submandibular gland",
    "oth": "Other specimen"}
FINDINGS = {"1": "Necrotizing granulomas", "2": "Non-necrotizing granulomas", "3": "Giant cells",
            "4": "AFB+", "5": "Granulation tissue", "6": "Reactive lymphadenopathy",
            "7": "Salivary gland tissue", "9": "Benign"}
SYMPTOMS = {"symptoms___0": "Asymptomatic", "symptoms___1": "Fever", "symptoms___2": "Malaise",
            "symptoms___3": "Tenderness", "symptoms___4": "Fistula", "symptoms___5": "Non-tender swelling",
            "symptoms___6": "Non-tender skin color change"}
EXAM = {"lymph_appear___1": "Exam: nontender", "lymph_appear___2": "Exam: tender",
        "lymph_appear___3": "Exam: fluctuant", "lymph_appear___4": "Exam: soft",
        "lymph_appear___5": "Exam: firm", "lymph_appear___6": "Exam: erythematous",
        "lymph_appear___7": "Exam: fistula", "lymph_appear___8": "Exam: violaceous"}

def fcol(lvl, code):
    # "other specimen" uses ___8 for benign instead of ___9
    if lvl == "oth" and code == "9":
        code = "8"
    return f"biop_pathread_{lvl}___{code}"

df = pd.read_csv(DATA_FILE, low_memory=False)
path_cols = [c for c in df.columns if c.startswith("biop_pathread_") and "___" in c]
for c in path_cols + list(SYMPTOMS) + list(EXAM) + ["inclusion_criteria___10"]:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

base = df[df["redcap_repeat_instrument"].isna()].copy()
base = base[base["inclusion_criteria___10"] != 1]
keep_ids = set(base["record_id"])

# ---------------- PATHOLOGY: patient x level ----------------
iv = df[(df["redcap_repeat_instrument"] == "interventionsmanagement") & df["record_id"].isin(keep_ids)]
pt_path = iv.groupby("record_id")[path_cols].max().fillna(0)   # 1 if checked in any instance

def level_flag(codes):
    out = pd.DataFrame(index=pt_path.index)
    for lvl, lab in LEVELS.items():
        cols = [fcol(lvl, c) for c in codes if fcol(lvl, c) in pt_path.columns]
        out[lab] = (pt_path[cols].max(axis=1) == 1).astype(int) if cols else 0
    return out

read_any = level_flag(list(FINDINGS))            # level had any pathology read checked
inf_primary = level_flag(["1", "4"])             # necrotizing granulomas or AFB+
inf_sens = level_flag(["1", "2", "3", "4"])      # any granulomatous finding

has_read = read_any.max(axis=1) == 1
cohort = read_any.index[has_read]
N = len(cohort)

def ci(k, n):
    c = binomtest(int(k), int(n)).proportion_ci(method="exact")
    return round(100 * c.low, 1), round(100 * c.high, 1)

# ---------------- TABLE 1: frequency of infected levels ----------------
rows = []
for lab in LEVELS.values():
    k1 = int(inf_primary.loc[cohort, lab].sum()); k2 = int(inf_sens.loc[cohort, lab].sum())
    kr = int(read_any.loc[cohort, lab].sum())
    lo, hi = ci(k1, N)
    rows.append({"Level": lab, "Patients with path read at level": kr,
                 "Infected (necrotizing gran. or AFB+)": k1, "% of cohort": round(100 * k1 / N, 1),
                 "95% CI low": lo, "95% CI high": hi,
                 "% of reads at that level positive": round(100 * k1 / kr, 1) if kr else np.nan,
                 "Infected (any granulomatous)": k2, "% of cohort (any granulomatous)": round(100 * k2 / N, 1)})
# Anatomical order (Level I -> VI, then non-level sites); used for ALL tables and figures
ANAT_ORDER = list(LEVELS.values())
t1 = pd.DataFrame(rows).set_index("Level").loc[ANAT_ORDER].reset_index()
t1.to_csv(os.path.join(OUT_DIR, "14a_infected_levels_frequency.csv"), index=False)

n_levels = inf_primary.loc[cohort].sum(axis=1)
multi = n_levels.value_counts().sort_index().rename_axis("Number of infected levels").reset_index(name="Patients")
multi.to_csv(os.path.join(OUT_DIR, "14b_number_of_infected_levels_per_patient.csv"), index=False)

# ---------------- TABLE 2: pathology findings by level ----------------
rows = []
for lvl, lab in LEVELS.items():
    kr = int(read_any.loc[cohort, lab].sum())
    r = {"Level": lab, "N patients with read": kr}
    for code, fname in FINDINGS.items():
        c = fcol(lvl, code)
        k = int(pt_path.loc[cohort, c].sum()) if c in pt_path.columns else 0
        r[fname] = f"{k} ({100*k/kr:.0f}%)" if kr else "0"
        r[fname + "_pct"] = 100 * k / kr if kr else np.nan
    rows.append(r)
t2 = pd.DataFrame(rows)
t2[[c for c in t2.columns if not c.endswith("_pct")]].to_csv(
    os.path.join(OUT_DIR, "14c_pathology_findings_by_level.csv"), index=False)

# ---------------- TABLE 3: symptoms by infected level ----------------
sym = base.set_index("record_id").loc[cohort, list(SYMPTOMS)].fillna(0)
pe = df[(df["redcap_repeat_instrument"] == "physical_exam") & df["record_id"].isin(cohort)]
exam = pe.groupby("record_id")[list(EXAM)].max().reindex(cohort).fillna(0)
feat = pd.concat([sym.rename(columns=SYMPTOMS), exam.rename(columns=EXAM)], axis=1)

top_levels = [l for l in ANAT_ORDER if t1.set_index("Level").loc[l, "Infected (necrotizing gran. or AFB+)"] >= 5]
rows, heat = [], pd.DataFrame(index=feat.columns)
overall = {f: feat[f].mean() * 100 for f in feat.columns}
heat["All patients (n=%d)" % N] = pd.Series(overall)
for lab in top_levels:
    pos = inf_primary.loc[cohort, lab] == 1
    npos, nneg = int(pos.sum()), int((~pos).sum())
    col = []
    for f in feat.columns:
        a = int(feat.loc[pos, f].sum()); c_ = int(feat.loc[~pos, f].sum())
        OR, p = fisher_exact([[a, npos - a], [c_, nneg - c_]])
        rows.append({"Level": lab, "Symptom/finding": f,
                     "With infected level k/N": f"{a}/{npos}", "% with": round(100 * a / npos, 1),
                     "Without level k/N": f"{c_}/{nneg}", "% without": round(100 * c_ / nneg, 1) if nneg else np.nan,
                     "Odds ratio": round(OR, 2) if np.isfinite(OR) else OR, "Fisher p": p})
        col.append(100 * a / npos)
    heat[f"{lab} (n={npos})"] = col
t3 = pd.DataFrame(rows)
t3.to_csv(os.path.join(OUT_DIR, "14d_symptoms_by_infected_level_fisher.csv"), index=False)

# ---------------- FIGURES ----------------
# Fig 14a: frequency of infected levels
d = t1.copy()  # anatomical order, top of chart = Level Ia
fig, ax = plt.subplots(figsize=(8, 6))
err = np.vstack([d["% of cohort"] - d["95% CI low"], d["95% CI high"] - d["% of cohort"]])
ax.barh(d["Level"], d["% of cohort"], xerr=err, capsize=3, color="#4C72B0")
for i, (hi, k) in enumerate(zip(d["95% CI high"], d["Infected (necrotizing gran. or AFB+)"])):
    ax.text(hi + 1, i, f"{k}/{N}", va="center", fontsize=8)
ax.invert_yaxis()
ax.set_xlabel("Patients with infected level (%)")
ax.set_title(f"Fig 14a. Infected lymph node levels on pathology (n={N})\n"
             "Necrotizing granulomas or AFB+; error bars = exact 95% CI", fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "Fig14a_infected_levels.png"), dpi=300); plt.close()

# Fig 14b: pathology findings heatmap
h = t2.set_index("Level")[[f + "_pct" for f in FINDINGS.values()]]
h = h[t2.set_index("Level")["N patients with read"] > 0]
h.columns = list(FINDINGS.values())
fig, ax = plt.subplots(figsize=(10, 6))
im = ax.imshow(h.values, cmap="Blues", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(h.shape[1])); ax.set_xticklabels(h.columns, rotation=35, ha="right")
nlab = t2.set_index("Level").loc[h.index, "N patients with read"]
ax.set_yticks(range(h.shape[0])); ax.set_yticklabels([f"{l} (n={n})" for l, n in zip(h.index, nlab)])
for i in range(h.shape[0]):
    for j in range(h.shape[1]):
        v = h.values[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 60 else "black")
plt.colorbar(im, label="% of patients with a read at that level")
ax.set_title("Fig 14b. Pathology findings by lymph node level", fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "Fig14b_pathology_findings_by_level.png"), dpi=300); plt.close()

# Fig 14c: symptoms heatmap by infected level (* = Fisher p<0.05 vs patients without that level)
fig, ax = plt.subplots(figsize=(1.4 * heat.shape[1] + 4, 7))
im = ax.imshow(heat.values, cmap="Oranges", vmin=0, vmax=100, aspect="auto")
ax.set_xticks(range(heat.shape[1])); ax.set_xticklabels(heat.columns, rotation=35, ha="right")
ax.set_yticks(range(heat.shape[0])); ax.set_yticklabels(heat.index)
for i, f in enumerate(heat.index):
    for j, colname in enumerate(heat.columns):
        v = heat.iloc[i, j]; star = ""
        if j > 0:
            lab = top_levels[j - 1]
            p = t3[(t3.Level == lab) & (t3["Symptom/finding"] == f)]["Fisher p"].iloc[0]
            star = "*" if p < 0.05 else ""
        ax.text(j, i, f"{v:.0f}{star}", ha="center", va="center", fontsize=8,
                color="white" if v > 60 else "black")
plt.colorbar(im, label="% of patients")
ax.set_title("Fig 14c. Symptoms and exam findings by infected level (levels with >=5 patients)\n"
             "* Fisher p<0.05 vs patients without that level infected", fontsize=10)
plt.tight_layout(); plt.savefig(os.path.join(OUT_DIR, "Fig14c_symptoms_by_infected_level.png"), dpi=300); plt.close()

# ---------------- PRINT ----------------
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
print(f"\nCohort: {N} patients with >=1 pathology read; "
      f"{int((n_levels > 0).sum())} with >=1 infected level (necrotizing granulomas or AFB+)")
print("\nINFECTED LEVELS (anatomical order)\n", t1[["Level", "Patients with path read at level", "Infected (necrotizing gran. or AFB+)",
                                "% of cohort", "95% CI low", "95% CI high", "% of reads at that level positive"]].to_string(index=False))
print("\nINFECTED LEVELS PER PATIENT\n", multi.to_string(index=False))
sig = t3[t3["Fisher p"] < 0.05]
print("\nSIGNIFICANT SYMPTOM ASSOCIATIONS (p<0.05)\n", sig.to_string(index=False) if len(sig) else "None")
print(f"\nOutputs saved to: {os.path.abspath(OUT_DIR)}")
