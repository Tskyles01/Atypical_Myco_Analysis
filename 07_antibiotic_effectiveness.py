"""
Stats plan #5 (v3) - How effective are antibiotics?
Pediatric cervicofacial NTM (REDCap raw export)

Run (PowerShell):
    cd "C:\\Users\\M338087.MFAD\\OneDrive - Mayo Clinic\\Atypical_Myco_Analysis"
    py 07_antibiotic_effectiveness.py

Outputs go to folder "07_antibiotic_effectiveness" (created next to this script):
    antibiotic_effectiveness_results.xlsx (all tables, one sheet each)
    antibiotic_effectiveness_results.txt (console printout)
    regimen_classification_review.csv (every antibiotic instance + assigned class, for manual checking)
    fig01 ... fig12 PNG files + fig03b_success_all_antibiotics.png

------------------------------------------------------------------------------------------
DEFINITIONS
------------------------------------------------------------------------------------------
Intervention order : redcap_repeat_instance of the interventionsmanagement form (1 = first).
Before / after     : "later surgery" and "prior surgery" use int_dt when BOTH dates exist
                     (surgery on the same day as antibiotics = prior/concurrent, not later);
                     instance order is used only when a date is missing.
Antibiotic course  : one interventionsmanagement instance with int_type = 2.
Regimen class      : keyword classification of free-text int_abx_regimen
                       NTM-directed   : ONLY NTM-active drugs (macrolide, rifamycin, ethambutol,
                                        INH, PZA, amikacin, fluoroquinolone, linezolid,
                                        tigecycline, imipenem, clofazimine)
                       Empiric        : ONLY non-NTM antibacterials (amoxicillin, augmentin,
                                        cephalosporins, clindamycin, TMP-SMX, etc.)
                       Mixed          : both
                       Unclassifiable : blank or no recognized drug name
                     Sensitivity: azithromycin monotherapy re-classified as Empiric.
                     Manual corrections: put "regimen_class_overrides.csv" next to the script
                     with columns record_id, redcap_repeat_instance, regimen_class.

PATIENT-LEVEL ANALYSES (persistent_disease requires followup = 1)
  P1 First-line antibiotics : first intervention int_type=2 AND followup=1.
       Course success = txfail = 0 on first course
       Composite      = txfail = 0 on first course AND persistent_disease = 0
       txfail missing -> excluded. Stratified by regimen class of first course.
  P2 Second antibiotic course: patients with >=2 antibiotic courses; txfail of course #2.
  P3 Antibiotic-only modality: ALL interventions are int_type = 2 (any # courses), followup=1.
       Success = txfail = 0 on LAST course AND persistent_disease = 0.
  P4 NTM-directed antibiotics: index = first NTM-directed or mixed course.
       Index course success = txfail = 0; later surgery = int_type 3/4 after index;
       Cured without later surgery = no later int_type 3/4 AND followup=1 AND persistent_disease=0.
  P5 Antibiotics followed by surgery: first intervention = antibiotics; % with later 3/4.

INSTANCE-LEVEL ANALYSES (every antibiotic course among eligible patients)
  Instance success = txfail = 0 for that course (txfail missing -> excluded).
  CIs: exact Clopper-Pearson (ignores clustering) AND patient-cluster bootstrap 95% CI.
  Model: GEE logistic regression (exchangeable, clustered by record_id).
  Fig 3b: course success for all antibiotic courses, each regimen class, and each drug.
  Fig 12: instance success by intervention type, with antibiotics split into
          NTM-directed/mixed vs empiric/unclassifiable courses.

comp___1 (medication side effects) is recorded at last follow-up for ANY time during
treatment and cannot be attributed to a specific course.
"""
import os
import re
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta, chi2_contingency, kruskal

warnings.filterwarnings("ignore")

# ===================== SETTINGS =====================
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "IncidenceGeographicD_DATA_2026-12-06_1834.csv")
OVERRIDES = os.path.join(HERE, "regimen_class_overrides.csv")
EXCLUDE_NONE_OF_ABOVE = True
N_BOOT = 2000
OUTDIR = os.path.join(HERE, "07_antibiotic_effectiveness")
os.makedirs(OUTDIR, exist_ok=True)
# ====================================================

CLASSES = ["Empiric", "NTM-directed", "Mixed", "Unclassifiable"]
NTM_CLASSES = ["NTM-directed", "Mixed"]          # used for the Fig 12 antibiotic split
CLASS_COL = {"Empiric": "#DD8452", "NTM-directed": "#4C72B0", "Mixed": "#8172B3",
             "Unclassifiable": "#999999", "All": "#55A868"}
INT_LABEL = {1: "Observation", 2: "Antibiotics", 3: "Incomplete excision/biopsy",
             4: "Complete excision"}

NTM_DRUGS = {
    "clarithromycin": r"clarith|biaxin|klacid",
    "azithromycin": r"azith|azyth|zithromax",
    "rifamycin": r"rifamp|rifadin|rifabut|rifampicin",
    "ethambutol": r"ethambutol|myambutol",
    "isoniazid": r"isoniazid|\binh\b",
    "pyrazinamide": r"pyrazinamide",
    "amikacin": r"amikacin",
    "fluoroquinolone": r"cipro|levoflox|moxiflox",
    "linezolid": r"linezolid",
    "tigecycline": r"tigecycl",
    "imipenem": r"imipenem",
    "clofazimine": r"clofazim",
}
EMPIRIC_DRUGS = {
    "amoxicillin/augmentin": r"amox|augmentin|clavul|clavulin|amoxil",
    "ampicillin/unasyn": r"ampicillin|unasyn|sulbactam",
    "penicillin": r"penicillin|cloxacil",
    "cephalosporin": r"ceph|cef|keflex|omnicef|rocephin|cefzil",
    "clindamycin": r"clinda|cleocin",
    "TMP-SMX": r"bactrim|septra|tmp|smx|sulfameth|cotrimox|trimethoprim",
    "vancomycin": r"vancomycin",
    "carbapenem (non-imipenem)": r"meropenem",
    "metronidazole": r"metronidazole",
    "doxycycline": r"doxycycl",
}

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

def med_iqr(x, unit="mo"):
    x = pd.Series(x).dropna()
    if not len(x): return "n=0"
    return (f"n={len(x)}, median {x.median():.2f} {unit} (IQR {x.quantile(.25):.2f}-"
            f"{x.quantile(.75):.2f}), range {x.min():.2f}-{x.max():.2f}")

def rate_row(label, s):
    s = pd.Series(s); ev = s.dropna(); k, n = int(ev.sum()), len(ev); lo, hi = cp_ci(k, n)
    return {"Group": label, "Total": len(s), "Evaluable": n, "Success n": k,
            "Success %": round(k/n*100, 1) if n else np.nan,
            "95% CI low": round(lo, 1) if n else np.nan, "95% CI high": round(hi, 1) if n else np.nan,
            "n (%; 95% CI)": fmt(k, n), "Not evaluable": int(s.isna().sum())}

rng_boot = np.random.default_rng(2026)
def cluster_boot_ci(df, ycol="inst_success", idcol="record_id", B=N_BOOT):
    d0 = df[[idcol, ycol]].dropna()
    if d0.empty: return (np.nan, np.nan)
    agg = d0.groupby(idcol)[ycol].agg(["sum", "count"])
    s, c = agg["sum"].to_numpy(), agg["count"].to_numpy(); m = len(agg)
    if m < 2: return (np.nan, np.nan)
    idx = rng_boot.integers(0, m, size=(B, m))
    props = s[idx].sum(axis=1) / c[idx].sum(axis=1)
    return np.percentile(props, 2.5)*100, np.percentile(props, 97.5)*100

def inst_rate_row(label, df):
    ev = df[df["inst_success"].notna()]; k, n = int(ev["inst_success"].sum()), len(ev)
    lo, hi = cp_ci(k, n); blo, bhi = cluster_boot_ci(ev)
    return {"Group": label, "Courses": len(df), "Patients": df["record_id"].nunique(),
            "Evaluable courses": n, "Success n": k,
            "Success %": round(k/n*100, 1) if n else np.nan,
            "Exact CI low": round(lo, 1) if n else np.nan, "Exact CI high": round(hi, 1) if n else np.nan,
            "Cluster-bootstrap CI low": round(blo, 1) if pd.notna(blo) else np.nan,
            "Cluster-bootstrap CI high": round(bhi, 1) if pd.notna(bhi) else np.nan,
            "txfail missing": int(df["inst_success"].isna().sum())}

def classify(text):
    if pd.isna(text) or not str(text).strip(): return "Unclassifiable", "", ""
    t = str(text).lower()
    ntm = [k for k, pat in NTM_DRUGS.items() if re.search(pat, t)]
    emp = [k for k, pat in EMPIRIC_DRUGS.items() if re.search(pat, t)]
    if ntm and emp: c = "Mixed"
    elif ntm: c = "NTM-directed"
    elif emp: c = "Empiric"
    else: c = "Unclassifiable"
    return c, "; ".join(ntm), "; ".join(emp)

STOP_CATS = [
    ("Adverse effect / intolerance", r"side effect|reaction|rash|diarr|vomit|nause|intoleran|allerg|adverse|hepat|toxic"),
    ("Lack of response", r"lack|no improv|not improv|without improv|response|worse|progress|fail|persist"),
    ("Surgery / hospital admission", r"surg|excis|admit|admission|hospital|operat|i&d|drain"),
    ("Adherence / administration", r"would not take|refus|adheren|complian|could not give|unable to take|taste"),
    ("Lost to follow-up", r"lost to follow|ltfu"),
    ("Regimen change (other/unspecified reason)", r"switch|chang|swap|exchang|increas|decreas|dose|strep|culture"),
]
def stop_cat(text):
    if pd.isna(text) or not str(text).strip(): return "Not documented"
    t = str(text).lower()
    for lbl, pat in STOP_CATS:
        if re.search(pat, t): return lbl
    return "Other"


# ======================= LOAD =======================
d = pd.read_csv(DATA, low_memory=False)
d["record_id"] = d["record_id"].astype(str)
base = d[d["redcap_repeat_instrument"].isna()].drop_duplicates("record_id").copy()
n_all = len(base)
if EXCLUDE_NONE_OF_ABOVE:
    inc = [c for c in base if c.startswith("inclusion_criteria___") and c != "inclusion_criteria___10"]
    only_none = num(base["inclusion_criteria___10"]).eq(1) & base[inc].apply(num).fillna(0).sum(axis=1).eq(0)
    base = base[~only_none].copy()
for c in ["followup", "persistent_disease", "comp___1", "time_res"]:
    base[c] = num(base[c])
base = base.set_index("record_id", drop=False)
p(f"Records: {n_all}; eligible after 'None of the above' exclusion: {len(base)}")

iv = d[d["redcap_repeat_instrument"].eq("interventionsmanagement") & d["record_id"].isin(base.index)].copy()
for c in ["int_type", "txfail", "redcap_repeat_instance", "int_abx_length", "int_abx_complete", "txfail_done"]:
    iv[c] = num(iv[c])
iv = iv[iv["int_type"].isin([1, 2, 3, 4])].copy()
# patient-level fields live on the non-repeating row; drop the blank copies on intervention rows
iv = iv.drop(columns=[c for c in ["followup", "persistent_disease", "comp___1", "time_res"] if c in iv])
iv["int_dt_parsed"] = pd.to_datetime(iv["int_dt"], errors="coerce")
iv = iv.sort_values(["record_id", "redcap_repeat_instance"]).reset_index(drop=True)
iv["seq"] = iv.groupby("record_id").cumcount() + 1
iv["is_abx"] = iv["int_type"].eq(2)
iv["abx_course_no"] = np.where(iv["is_abx"], iv.groupby("record_id")["is_abx"].cumsum(), np.nan)
iv["inst_success"] = iv["txfail"].map({0: 1.0, 1: 0.0})

def date_discordant(g):
    x = g["int_dt_parsed"].dropna()
    return bool((x.diff().dt.days < 0).any())
n_disc = int(iv.groupby("record_id").apply(date_discordant).sum())
p(f"Patients whose int_dt order disagrees with instance order: {n_disc} "
  f"(dates used for before/after surgery when available)")

# ---------- regimen classification ----------
cls = iv["int_abx_regimen"].apply(classify)
iv["regimen_class"] = [c[0] if t == 2 else np.nan for c, t in zip(cls, iv["int_type"])]
iv["ntm_drugs_found"] = [c[1] if t == 2 else "" for c, t in zip(cls, iv["int_type"])]
iv["empiric_drugs_found"] = [c[2] if t == 2 else "" for c, t in zip(cls, iv["int_type"])]
iv["azithro_mono"] = iv["ntm_drugs_found"].eq("azithromycin") & iv["empiric_drugs_found"].eq("")
iv["regimen_class_sens"] = np.where(iv["is_abx"] & iv["azithro_mono"], "Empiric", iv["regimen_class"])
iv["class_source"] = np.where(iv["is_abx"], "keyword", "")
if os.path.exists(OVERRIDES):
    ov = pd.read_csv(OVERRIDES); ov["record_id"] = ov["record_id"].astype(str)
    ov["redcap_repeat_instance"] = num(ov["redcap_repeat_instance"])
    key = pd.MultiIndex.from_arrays([iv["record_id"], iv["redcap_repeat_instance"]])
    omap = ov.set_index(["record_id", "redcap_repeat_instance"])["regimen_class"]
    hit = key.isin(omap.index)
    iv.loc[hit, "regimen_class"] = omap.reindex(key[hit]).to_numpy()
    iv.loc[hit, "regimen_class_sens"] = iv.loc[hit, "regimen_class"]
    iv.loc[hit, "class_source"] = "manual override"
    p(f"Applied {int(hit.sum())} manual regimen-class overrides")
iv["stop_category"] = np.where(iv["is_abx"] & iv["int_abx_complete"].eq(0),
                               iv["int_abx_stop"].apply(stop_cat), "")

def _after(r, types=(3, 4)):
    """Surgery AFTER this course: strictly later int_dt when both dates exist; else later instance."""
    o = iv[(iv["record_id"] == r["record_id"]) & iv["int_type"].isin(types) & (iv["seq"] != r["seq"])]
    d0 = r["int_dt_parsed"]
    by_date = pd.notna(d0) & o["int_dt_parsed"].notna()
    later = (by_date & (o["int_dt_parsed"] > d0)) | (~by_date & (o["seq"] > r["seq"]))
    return bool(later.any())

def _before(r, types=(3, 4)):
    """Surgery BEFORE or ON THE SAME DAY as this course (same day = concurrent/adjuvant)."""
    o = iv[(iv["record_id"] == r["record_id"]) & iv["int_type"].isin(types) & (iv["seq"] != r["seq"])]
    d0 = r["int_dt_parsed"]
    by_date = pd.notna(d0) & o["int_dt_parsed"].notna()
    before = (by_date & (o["int_dt_parsed"] <= d0)) | (~by_date & (o["seq"] < r["seq"]))
    return bool(before.any())

abx = iv[iv["is_abx"]].copy()
abx["prior_surgery"] = abx.apply(_before, axis=1)
abx["later_surgery"] = abx.apply(_after, axis=1)
nxt = iv.groupby("record_id")["int_type"].shift(-1)
iv["next_int"] = nxt.map(INT_LABEL).fillna("No further intervention recorded")
abx["next_int"] = iv.loc[abx.index, "next_int"]
p(f"Antibiotic courses: {len(abx)} in {abx['record_id'].nunique()} patients")
p("Regimen class (all courses): " + str(abx["regimen_class"].value_counts().to_dict()))

# ---------- patient summary ----------
g = iv.groupby("record_id")
pt = pd.DataFrame({
    "n_interventions": g.size(),
    "n_abx_courses": g["is_abx"].sum(),
    "all_abx": g["int_type"].apply(lambda s: s.eq(2).all()),
    "any_surgery": g["int_type"].apply(lambda s: s.isin([3, 4]).any()),
    "any_complete_excision": g["int_type"].apply(lambda s: s.eq(4).any()),
})
first = iv[iv["seq"].eq(1)].set_index("record_id")
pt["first_int_type"] = first["int_type"]
pt = pt.join(base[["followup", "persistent_disease", "comp___1", "time_res"]], how="left")

def composite(tx, pdz):
    out = pd.Series(np.nan, index=tx.index)
    out[(tx == 1) | (pdz == 1)] = 0
    out[(tx == 0) & (pdz == 0)] = 1
    out[tx.isna()] = np.nan
    return out

flow_rows = [("Eligible patients", len(base)),
             ("Patients with >=1 recorded intervention", len(pt)),
             ("Patients with >=1 antibiotic course", int((pt["n_abx_courses"] > 0).sum())),
             ("Total antibiotic courses (instances)", len(abx))]

# ======================= P1 FIRST-LINE =======================
p("\n" + "="*80 + "\nP1. FIRST-LINE ANTIBIOTICS (first intervention = antibiotics)\n" + "="*80)
fa = abx[abx["seq"].eq(1)].set_index("record_id").join(
    pt[["followup", "persistent_disease", "comp___1", "n_interventions", "any_surgery"]])
flow_rows += [("First intervention = antibiotics", len(fa)),
              ("   ...with followup = 1", int(fa["followup"].eq(1).sum()))]
fa_fu = fa[fa["followup"].eq(1)].copy()
fa_fu["course_success"] = fa_fu["txfail"].map({0: 1.0, 1: 0.0})
fa_fu["composite_success"] = composite(fa_fu["txfail"], fa_fu["persistent_disease"])
rows = []
for col, lbl in [("course_success", "Course success (txfail=0)"),
                 ("composite_success", "Composite (txfail=0 AND persistent_disease=0)")]:
    rows.append(rate_row(f"All first-line | {lbl}", fa_fu[col]))
    for c in CLASSES:
        sub = fa_fu[fa_fu["regimen_class"].eq(c)]
        if len(sub): rows.append(rate_row(f"{c} | {lbl}", sub[col]))
p1 = pd.DataFrame(rows); p(p1.to_string(index=False))
tab = pd.crosstab(fa_fu.loc[fa_fu["regimen_class"].isin(["Empiric", "NTM-directed", "Mixed"]), "regimen_class"],
                  fa_fu["course_success"])
p1_p = chi2_contingency(tab)[1] if tab.shape == (3, 2) else np.nan
p(f"Course success across Empiric/NTM-directed/Mixed (chi-square): p={p1_p:.4f}" if pd.notna(p1_p) else "not testable")

# ======================= P2 SECOND COURSE =======================
p("\n" + "="*80 + "\nP2. SECOND ANTIBIOTIC COURSE (patients with >=2 courses)\n" + "="*80)
sc = abx[abx["abx_course_no"].eq(2)].copy()
rows = [rate_row("All second courses", sc["inst_success"])]
for c in CLASSES:
    sub = sc[sc["regimen_class"].eq(c)]
    if len(sub): rows.append(rate_row(c, sub["inst_success"]))
fc = abx[abx["abx_course_no"].eq(1)].set_index("record_id")["regimen_class"]
sc["first_course_class"] = sc["record_id"].map(fc)
sc["switch"] = sc["first_course_class"] + " -> " + sc["regimen_class"]
p2 = pd.DataFrame(rows); p(p2.to_string(index=False))
p2_switch = pd.crosstab(sc["switch"], sc["inst_success"].map({1: "Success", 0: "Failure"}).fillna("txfail missing"))
p("\nFirst -> second course class transitions:"); p(p2_switch.to_string())

# ======================= P3 ANTIBIOTIC-ONLY MODALITY =======================
p("\n" + "="*80 + "\nP3. ANTIBIOTIC-ONLY TREATMENT (all interventions = antibiotics, any # courses)\n" + "="*80)
last_abx = abx.sort_values("seq").groupby("record_id").tail(1).set_index("record_id")
ao = pt[pt["all_abx"]].copy()
ao["last_txfail"] = last_abx["txfail"]
ao["ever_ntm"] = abx.groupby("record_id")["regimen_class"].apply(lambda s: s.isin(["NTM-directed", "Mixed"]).any())
flow_rows += [("Antibiotic-only treatment (all interventions abx)", len(ao)),
              ("   ...with followup = 1", int(ao["followup"].eq(1).sum()))]
ao_fu = ao[ao["followup"].eq(1)].copy()
ao_fu["success"] = composite(ao_fu["last_txfail"], ao_fu["persistent_disease"])
rows = [rate_row("All antibiotic-only patients", ao_fu["success"]),
        rate_row("  1 course", ao_fu.loc[ao_fu["n_abx_courses"].eq(1), "success"]),
        rate_row("  >=2 courses", ao_fu.loc[ao_fu["n_abx_courses"].ge(2), "success"]),
        rate_row("  Ever received NTM-directed/mixed", ao_fu.loc[ao_fu["ever_ntm"].eq(True), "success"]),
        rate_row("  Empiric/unclassifiable only", ao_fu.loc[ao_fu["ever_ntm"].ne(True), "success"])]
p3 = pd.DataFrame(rows); p(p3.to_string(index=False))
p(f"Antibiotic-only patients WITHOUT follow-up (outcome unknown): {int(ao['followup'].ne(1).sum())}")

# ======================= P4 NTM-DIRECTED =======================
p("\n" + "="*80 + "\nP4. NTM-DIRECTED ANTIBIOTICS (index = first NTM-directed or mixed course)\n" + "="*80)
ntm_inst = abx[abx["regimen_class"].isin(["NTM-directed", "Mixed"])]
idx_rows = ntm_inst.sort_values("seq").groupby("record_id").head(1)
nt = idx_rows.set_index("record_id")[["seq", "abx_course_no", "regimen_class", "txfail", "inst_success",
                                       "int_abx_length", "int_abx_complete", "prior_surgery", "later_surgery"]].join(
    pt[["followup", "persistent_disease", "comp___1", "n_interventions"]])
nt["later_complete_excision"] = idx_rows.set_index("record_id").apply(lambda r: _after(
    pd.Series({**r.to_dict(), "record_id": r.name}), types=(4,)), axis=1)
nt["cured_no_later_surgery"] = np.where(nt["followup"].ne(1) | nt["persistent_disease"].isna(), np.nan,
                                        (~nt["later_surgery"] & nt["persistent_disease"].eq(0)).astype(float))
nt.loc[nt["later_surgery"] & nt["followup"].eq(1), "cured_no_later_surgery"] = 0.0
flow_rows += [("Patients with >=1 NTM-directed/mixed course", len(nt))]
rows = []
for lbl, sub in [("All NTM-directed/mixed", nt),
                 ("  NTM-directed only regimen", nt[nt["regimen_class"].eq("NTM-directed")]),
                 ("  Mixed regimen", nt[nt["regimen_class"].eq("Mixed")]),
                 ("  Index course was 1st intervention", nt[nt["seq"].eq(1)]),
                 ("  Index course after prior intervention(s)", nt[nt["seq"].gt(1)]),
                 ("  No surgery before index", nt[~nt["prior_surgery"]]),
                 ("  Surgery before index", nt[nt["prior_surgery"]])]:
    if not len(sub): continue
    rows.append(rate_row(f"{lbl} | index course success (txfail=0)", sub["inst_success"]))
    rows.append(rate_row(f"{lbl} | cured without later surgery (followup=1)", sub["cured_no_later_surgery"]))
    rows.append(rate_row(f"{lbl} | later surgery (int_type 3/4)", sub["later_surgery"].astype(float)))
p4 = pd.DataFrame(rows); p("('Success n' = number with the event in each row)"); p(p4.to_string(index=False))
p("\nIndex NTM-directed course duration: " + med_iqr(nt["int_abx_length"]))
p(f"Index course completed: {int(nt['int_abx_complete'].eq(1).sum())}; stopped early: "
  f"{int(nt['int_abx_complete'].eq(0).sum())}; not documented: {int(nt['int_abx_complete'].isna().sum())}")

# ======================= P5 ABX THEN SURGERY =======================
p("\n" + "="*80 + "\nP5. ANTIBIOTICS FOLLOWED BY SURGERY (first intervention = antibiotics)\n" + "="*80)
fa_all = abx[abx["seq"].eq(1)].copy()
fa_all["later_ce"] = fa_all.apply(lambda r: _after(r, types=(4,)), axis=1)
rows = []
for lbl, sub in [("All first-line antibiotics", fa_all)] + [(c, fa_all[fa_all["regimen_class"].eq(c)]) for c in CLASSES]:
    if not len(sub): continue
    n = len(sub); k_any = int(sub["later_surgery"].sum()); k_ce = int(sub["later_ce"].sum())
    k_none = int(sub["record_id"].map(pt["n_interventions"]).eq(1).sum())
    lo, hi = cp_ci(k_any, n)
    rows.append({"First-course class": lbl, "N": n, "Later surgery (3/4) n": k_any,
                 "Later surgery %": round(k_any/n*100, 1), "95% CI low": round(lo, 1), "95% CI high": round(hi, 1),
                 "Later complete excision n": k_ce, "Later complete excision %": round(k_ce/n*100, 1),
                 "No further intervention n": k_none})
p5 = pd.DataFrame(rows); p(p5.to_string(index=False))
t5 = pd.crosstab(fa_all.loc[fa_all["regimen_class"].isin(["Empiric", "NTM-directed", "Mixed"]), "regimen_class"],
                 fa_all["later_surgery"])
p5_p = chi2_contingency(t5)[1] if t5.shape == (3, 2) else np.nan
if pd.notna(p5_p): p(f"Later surgery across Empiric/NTM-directed/Mixed (chi-square): p={p5_p:.4f}")

# ======================= DESCRIPTIVES =======================
p("\n" + "="*80 + "\nDESCRIPTIVES: duration, completion, stop reasons, side effects\n" + "="*80)
rows = []
for lbl, sub in [("All courses", abx)] + [(c, abx[abx["regimen_class"].eq(c)]) for c in CLASSES] + \
                [("First-line courses", abx[abx["seq"].eq(1)]), ("Index NTM-directed/mixed course", idx_rows)]:
    n = len(sub)
    rows.append({"Group": lbl, "Courses": n, "Duration (months)": med_iqr(sub["int_abx_length"]),
                 "Median days": round(sub["int_abx_length"].median()*30.44, 0) if sub["int_abx_length"].notna().any() else np.nan,
                 "Completed n (%)": f"{int(sub['int_abx_complete'].eq(1).sum())} ({sub['int_abx_complete'].eq(1).mean()*100:.1f}%)" if n else "",
                 "Stopped early n (%)": f"{int(sub['int_abx_complete'].eq(0).sum())} ({sub['int_abx_complete'].eq(0).mean()*100:.1f}%)" if n else "",
                 "Completion not documented n": int(sub["int_abx_complete"].isna().sum())})
desc = pd.DataFrame(rows); p(desc.to_string(index=False))
dur_groups = [abx.loc[abx["regimen_class"].eq(c), "int_abx_length"].dropna() for c in ["Empiric", "NTM-directed", "Mixed"]]
kw_p = kruskal(*dur_groups).pvalue if all(len(x) for x in dur_groups) else np.nan
p(f"Duration across classes (Kruskal-Wallis, courses treated as independent): p={kw_p:.4g}")

stops = abx[abx["int_abx_complete"].eq(0)]
stop_tab = pd.crosstab(stops["stop_category"], stops["regimen_class"], margins=True, margins_name="Total")
p("\nReasons for stopping early (keyword-categorized; verify against verbatim text):"); p(stop_tab.to_string())
stop_verbatim = stops[["record_id", "redcap_repeat_instance", "regimen_class", "int_abx_regimen",
                       "int_abx_stop", "stop_category"]]

rows = []
for lbl, ids in [("First-line antibiotic patients (followup=1)", fa_fu.index),
                 ("Antibiotic-only patients (followup=1)", ao_fu.index),
                 ("NTM-directed/mixed patients (followup=1)", nt.index[nt["followup"].eq(1)])]:
    s = pt.loc[pt.index.isin(ids), "comp___1"]; k = int(s.eq(1).sum()); n = len(s)
    rows.append({"Group": lbl, "N": n, "Medication side effects n": k, "n (%; 95% CI)": fmt(k, n)})
k = int(stops["stop_category"].eq("Adverse effect / intolerance").sum())
rows.append({"Group": "Courses stopped early for adverse effect (course-attributable)", "N": len(abx),
             "Medication side effects n": k, "n (%; 95% CI)": fmt(k, len(abx))})
se_tab = pd.DataFrame(rows); p("\nSide effects (comp___1 is patient-level, any time):"); p(se_tab.to_string(index=False))

reg_counts = (abx.assign(drug=abx["ntm_drugs_found"] + ";" + abx["empiric_drugs_found"])["drug"]
              .str.split(";").explode().str.strip().replace("", np.nan).dropna().value_counts()
              .rename_axis("Drug/class mentioned").reset_index(name="Courses"))
reg_counts["% of courses"] = (reg_counts["Courses"] / len(abx) * 100).round(1)
p("\nDrugs mentioned across all antibiotic courses:"); p(reg_counts.to_string(index=False))

# ======================= INSTANCE-LEVEL =======================
p("\n" + "="*80 + "\nINSTANCE-LEVEL ANALYSIS (each antibiotic course = one observation)\n" + "="*80)
abx["course_no_cat"] = abx["abx_course_no"].map(lambda x: "1st course" if x == 1 else ("2nd course" if x == 2 else "3rd+ course"))
abx["line_cat"] = abx["seq"].map(lambda x: "1st intervention" if x == 1 else ("2nd intervention" if x == 2 else "3rd+ intervention"))
abx["completion"] = abx["int_abx_complete"].map({1: "Completed", 0: "Stopped early"}).fillna("Not documented")
rows = [inst_rate_row("All antibiotic courses", abx)]
for c in CLASSES:
    rows.append(inst_rate_row(f"Class: {c}", abx[abx["regimen_class"].eq(c)]))
for c in ["Empiric", "NTM-directed"]:
    rows.append(inst_rate_row(f"Sensitivity (azithro mono = empiric): {c}", abx[abx["regimen_class_sens"].eq(c)]))
for c in ["1st course", "2nd course", "3rd+ course"]:
    rows.append(inst_rate_row(f"Antibiotic {c}", abx[abx["course_no_cat"].eq(c)]))
for c in ["1st intervention", "2nd intervention", "3rd+ intervention"]:
    rows.append(inst_rate_row(f"Given as {c}", abx[abx["line_cat"].eq(c)]))
for c in ["Completed", "Stopped early", "Not documented"]:
    rows.append(inst_rate_row(c, abx[abx["completion"].eq(c)]))
rows.append(inst_rate_row("No prior surgery", abx[~abx["prior_surgery"]]))
rows.append(inst_rate_row("After prior/same-day surgery", abx[abx["prior_surgery"]]))
for c in ["Empiric", "NTM-directed", "Mixed"]:
    for cn in ["1st course", "2nd course", "3rd+ course"]:
        sub = abx[abx["regimen_class"].eq(c) & abx["course_no_cat"].eq(cn)]
        if len(sub): rows.append(inst_rate_row(f"{c} x {cn}", sub))
inst = pd.DataFrame(rows); p(inst.to_string(index=False))

gee_tab = pd.DataFrame()
try:
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    m = abx[abx["inst_success"].notna() & abx["regimen_class"].isin(["Empiric", "NTM-directed", "Mixed"])].copy()
    m["later_course"] = (m["abx_course_no"] > 1).astype(int)
    m["prior_surg"] = m["prior_surgery"].astype(int)
    m["regimen_class"] = pd.Categorical(m["regimen_class"], ["Empiric", "NTM-directed", "Mixed"])
    out = []
    for name, f in [("Unadjusted", "inst_success ~ C(regimen_class)"),
                    ("Adjusted", "inst_success ~ C(regimen_class) + later_course + prior_surg")]:
        res = smf.gee(f, "record_id", m, family=sm.families.Binomial(),
                      cov_struct=sm.cov_struct.Exchangeable()).fit()
        ci = res.conf_int()
        for term in res.params.index:
            if term == "Intercept": continue
            out.append({"Model": name, "Term": term.replace("C(regimen_class)[T.", "Class: ").replace("]", ""),
                        "OR": round(np.exp(res.params[term]), 2),
                        "95% CI low": round(np.exp(ci.loc[term, 0]), 2), "95% CI high": round(np.exp(ci.loc[term, 1]), 2),
                        "p": round(res.pvalues[term], 4), "Courses": int(res.nobs), "Patients": m["record_id"].nunique()})
    gee_tab = pd.DataFrame(out)
    p("\nGEE logistic regression, course success (reference = Empiric; clustered by patient):")
    p(gee_tab.to_string(index=False))
except Exception as e:
    p(f"GEE not run (install statsmodels): {e}")

failed = abx[abx["txfail"].eq(1)].copy()
after_fail = pd.crosstab(failed["regimen_class"], failed["next_int"], margins=True, margins_name="Total")
p("\nNext recorded intervention (by instance order) after a FAILED antibiotic course:"); p(after_fail.to_string())
okc = abx[abx["txfail"].eq(0)]
after_succ = pd.crosstab(okc["regimen_class"], okc["next_int"], margins=True, margins_name="Total")
p("\nNext recorded intervention after a SUCCESSFUL (txfail=0) antibiotic course:"); p(after_succ.to_string())

spec_cols = {"txfail_spec___1": "Progression of LAD size", "txfail_spec___2": "Progression of fistula",
             "txfail_spec___3": "Progression of discoloration", "txfail_spec___4": "Overall lack of improvement",
             "txfail_spec___5": "New LAD", "txfail_spec___99": "Other"}
rows = []
for c, lbl in spec_cols.items():
    if c not in failed: continue
    k = int(num(failed[c]).eq(1).sum())
    rows.append({"Failure type (check all)": lbl, "Failed courses n": k, "N failed": len(failed),
                 "%": round(k/len(failed)*100, 1) if len(failed) else np.nan})
fail_spec = pd.DataFrame(rows); p("\nFailure types among failed antibiotic courses:"); p(fail_spec.to_string(index=False))

# ---- ALL INTERVENTION TYPES (Fig 12): antibiotics split into NTM-directed/mixed vs other ----
ABX_NTM_LBL = "Antibiotics: NTM-directed/mixed"
ABX_OTH_LBL = "Antibiotics: empiric/unclassifiable"
rows = []
for t, lbl in INT_LABEL.items():
    if t == 2:
        a_ = iv[iv["int_type"].eq(2)]
        rows.append(inst_rate_row(ABX_NTM_LBL, a_[a_["regimen_class"].isin(NTM_CLASSES)]))
        rows.append(inst_rate_row(ABX_OTH_LBL, a_[~a_["regimen_class"].isin(NTM_CLASSES)]))
    else:
        rows.append(inst_rate_row(lbl, iv[iv["int_type"].eq(t)]))
all_types = pd.DataFrame(rows)
all_types_abx_total = inst_rate_row("Antibiotics: all courses (reference)", iv[iv["int_type"].eq(2)])
p("\nInstance-level success (txfail=0) for ALL intervention types (antibiotics split by regimen class):")
p(all_types.to_string(index=False))
p("Antibiotics combined (not plotted in Fig 12): " +
  f"{all_types_abx_total['Success n']}/{all_types_abx_total['Evaluable courses']} ({all_types_abx_total['Success %']}%)")

# ======================= FIG 3b TABLES =======================
p("\n" + "="*80 + "\nFIG 3b. COURSE SUCCESS (txfail=0) FOR ALL ANTIBIOTIC TYPES\n" + "="*80)
MIN_COURSES = 5   # drugs with fewer evaluable courses are in Excel but not plotted
fig3b_class = pd.DataFrame([inst_rate_row("All antibiotic courses", abx)] +
                           [inst_rate_row(c, abx[abx["regimen_class"].eq(c)]) for c in CLASSES])
drug_rows = []
for drug in list(NTM_DRUGS) + list(EMPIRIC_DRUGS):
    has = abx["ntm_drugs_found"].str.split("; ").apply(lambda L: drug in L) | \
          abx["empiric_drugs_found"].str.split("; ").apply(lambda L: drug in L)
    sub = abx[has]
    if not len(sub): continue
    r = inst_rate_row(drug, sub)
    r["Drug type"] = "NTM-directed" if drug in NTM_DRUGS else "Empiric"
    r["Monotherapy courses"] = int((has & ((abx["ntm_drugs_found"] + abx["empiric_drugs_found"]).str.strip() == drug)).sum())
    drug_rows.append(r)
fig3b_drug = pd.DataFrame(drug_rows).sort_values("Success %", ascending=False)
p(fig3b_class.to_string(index=False))
p("\nBy individual drug (combination courses counted under each drug they contain):")
p(fig3b_drug.to_string(index=False))

flow = pd.DataFrame(flow_rows, columns=["Step", "n"])
p("\n=== COHORT COUNTS ===\n" + flow.to_string(index=False))

# ======================= FIGURES =======================
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
def save(fig, name):
    fig.tight_layout(); fig.savefig(os.path.join(OUTDIR, name), dpi=300); plt.close(fig); print(f" saved {name}")

def bar_ci(ax, labels, pcts, lows, highs, ks, ns, colors, xlabel):
    labels = list(labels); y = np.arange(len(labels))
    pcts, lows, highs = [np.nan_to_num(np.asarray(v, float)) for v in (pcts, lows, highs)]
    ax.barh(y, pcts, color=colors, height=0.55,
            xerr=[np.clip(pcts - lows, 0, None), np.clip(highs - pcts, 0, None)], capsize=4)
    for i, (k, n, hi, pc) in enumerate(zip(ks, ns, highs, pcts)):
        ax.text(hi + 1, i, f"{int(k)}/{int(n)} ({pc:.1f}%)" if n else "n=0", va="center", fontsize=9)
    ax.set_yticks(y, labels); ax.invert_yaxis(); ax.set_xlim(0, 125); ax.set_xlabel(xlabel)

# Fig 1
fig, ax = plt.subplots(figsize=(9, 4.5))
f = flow.iloc[::-1]
ax.barh(range(len(f)), f["n"], color="#4C72B0")
for i, n in enumerate(f["n"]): ax.text(n, i, f" {n}", va="center", fontsize=9)
ax.set_yticks(range(len(f)), [s.strip() for s in f["Step"]], fontsize=8)
ax.set_xlabel("n"); ax.set_title("Antibiotic analysis: cohort counts (steps are not additive)")
save(fig, "fig01_cohort_counts.png")

# Fig 2
sub = p1[p1["Group"].str.contains(r"\| Course success")].copy()
labs = [s.split(" | ")[0] for s in sub["Group"]]
fig, ax = plt.subplots(figsize=(8, 3.6))
bar_ci(ax, labs, sub["Success %"], sub["95% CI low"], sub["95% CI high"], sub["Success n"], sub["Evaluable"],
       [CLASS_COL.get(l.replace("All first-line", "All"), "#55A868") for l in labs],
       "Course success (txfail=0), %, exact 95% CI")
ax.set_title("First-line antibiotic course success by regimen class" + (f"\nchi-square p={p1_p:.3f}" if pd.notna(p1_p) else ""))
save(fig, "fig02_first_line_success_by_class.png")

# Fig 3
fig, ax = plt.subplots(figsize=(8, 3.4))
bar_ci(ax, [g_.strip() for g_ in p3["Group"]], p3["Success %"], p3["95% CI low"], p3["95% CI high"],
       p3["Success n"], p3["Evaluable"], ["#55A868", "#8FBC8F", "#8FBC8F", "#4C72B0", "#DD8452"],
       "Success (last course txfail=0 AND no persistent disease), %")
ax.set_title("Antibiotic-only treatment (no surgery or observation), followup=1")
save(fig, "fig03_antibiotic_only_success.png")

# Fig 3b: total success rate for all kinds of antibiotics (course level)
plot_drug = fig3b_drug[fig3b_drug["Evaluable courses"] >= MIN_COURSES]
fig, (axA, axB) = plt.subplots(2, 1, figsize=(9.5, 2.5 + 0.42 * (len(fig3b_class) + len(plot_drug))),
                               gridspec_kw={"height_ratios": [len(fig3b_class), max(len(plot_drug), 1)]})
labsA = list(fig3b_class["Group"])
bar_ci(axA, labsA, fig3b_class["Success %"], fig3b_class["Cluster-bootstrap CI low"],
       fig3b_class["Cluster-bootstrap CI high"], fig3b_class["Success n"], fig3b_class["Evaluable courses"],
       [CLASS_COL.get(l, "#55A868") for l in labsA], "")
axA.set_title("A. All antibiotic courses and by regimen class", loc="left", fontsize=10, fontweight="bold")
bar_ci(axB, plot_drug["Group"], plot_drug["Success %"], plot_drug["Cluster-bootstrap CI low"],
       plot_drug["Cluster-bootstrap CI high"], plot_drug["Success n"], plot_drug["Evaluable courses"],
       [CLASS_COL[t] for t in plot_drug["Drug type"]],
       "Course success (txfail = 0), %, patient-cluster bootstrap 95% CI")
axB.set_title(f"B. By drug (any course containing the drug; >= {MIN_COURSES} courses)   "
              "blue = NTM-directed, orange = empiric", loc="left", fontsize=9, fontweight="bold")
fig.suptitle("Success rate of every antibiotic course, all antibiotic types", fontsize=11)
save(fig, "fig03b_success_all_antibiotics.png")

# Fig 4
sub = p4[p4["Group"].str.startswith("All NTM-directed/mixed")]
fig, ax = plt.subplots(figsize=(8, 3))
bar_ci(ax, ["Index course success", "Cured without later surgery", "Later surgery"],
       sub["Success %"], sub["95% CI low"], sub["95% CI high"], sub["Success n"], sub["Evaluable"],
       ["#4C72B0", "#55A868", "#C44E52"], "%, exact 95% CI")
ax.set_title(f"NTM-directed or mixed antibiotic regimens (N={len(nt)} patients)")
save(fig, "fig04_ntm_directed_outcomes.png")

# Fig 5
fig, ax = plt.subplots(figsize=(8, 3.6))
bar_ci(ax, p5["First-course class"], p5["Later surgery %"], p5["95% CI low"], p5["95% CI high"],
       p5["Later surgery (3/4) n"], p5["N"], [CLASS_COL.get(c, "#55A868") for c in p5["First-course class"]],
       "Patients with later surgery (int_type 3/4), %")
ax.set_title("Surgery after first-line antibiotics, by regimen class" + (f"\nchi-square p={p5_p:.3f}" if pd.notna(p5_p) else ""))
save(fig, "fig05_surgery_after_first_line.png")

# Fig 6
sub = inst[inst["Group"].str.startswith("Class:") | inst["Group"].eq("All antibiotic courses")]
labs = [s.replace("Class: ", "") for s in sub["Group"]]
fig, ax = plt.subplots(figsize=(8.5, 3.6))
bar_ci(ax, labs, sub["Success %"], sub["Cluster-bootstrap CI low"], sub["Cluster-bootstrap CI high"],
       sub["Success n"], sub["Evaluable courses"], [CLASS_COL.get(l, "#55A868") for l in labs],
       "Course success (txfail=0), %, patient-cluster bootstrap 95% CI")
ax.set_title("Instance level: success of every antibiotic course, by regimen class")
save(fig, "fig06_instance_success_by_class.png")

# Fig 7
fig, ax = plt.subplots(figsize=(8.5, 4.2))
cn_list = ["1st course", "2nd course", "3rd+ course"]; w = 0.26
for j, c in enumerate(["Empiric", "NTM-directed", "Mixed"]):
    vals, ns = [], []
    for cn in cn_list:
        s = abx[abx["regimen_class"].eq(c) & abx["course_no_cat"].eq(cn)]["inst_success"].dropna()
        vals.append(s.mean()*100 if len(s) else 0); ns.append(len(s))
    xs = np.arange(3) + (j-1)*w
    ax.bar(xs, vals, w, color=CLASS_COL[c], label=c)
    for x, v, n in zip(xs, vals, ns): ax.text(x, v + 1, f"n={n}", ha="center", fontsize=7)
ax.set_xticks(range(3), cn_list); ax.set_ylabel("Course success (%)"); ax.legend(frameon=False)
ax.set_title("Instance level: course success by regimen class and antibiotic course number")
save(fig, "fig07_instance_success_by_course_number.png")

# Fig 8
af = pd.crosstab(failed["regimen_class"], failed["next_int"], normalize="index") * 100
af = af.reindex([c for c in CLASSES if c in af.index])
fig, ax = plt.subplots(figsize=(9, 3.8)); left = np.zeros(len(af))
pal = {"Antibiotics": "#DD8452", "Incomplete excision/biopsy": "#8172B3", "Complete excision": "#4C72B0",
       "Observation": "#CCB974", "No further intervention recorded": "#BBBBBB"}
for col in af.columns:
    ax.barh(af.index, af[col], left=left, color=pal.get(col, "#777777"), label=col); left += af[col].to_numpy()
ns = failed["regimen_class"].value_counts()
ax.set_yticks(range(len(af)), [f"{c} (n={ns.get(c, 0)})" for c in af.index]); ax.invert_yaxis()
ax.set_xlabel("% of failed courses"); ax.legend(fontsize=8, bbox_to_anchor=(1.01, 1), loc="upper left", frameon=False)
ax.set_title("Next recorded intervention after a failed antibiotic course")
save(fig, "fig08_next_step_after_failed_course.png")

# Fig 9
fig, ax = plt.subplots(figsize=(7.5, 4.2))
cl3 = ["Empiric", "NTM-directed", "Mixed"]
dl = [abx.loc[abx["regimen_class"].eq(c), "int_abx_length"].dropna() for c in cl3]
bp = ax.boxplot(dl, patch_artist=True, showfliers=False, widths=0.5)
rng = np.random.default_rng(1)
for i, (x, c) in enumerate(zip(dl, cl3), start=1):
    bp["boxes"][i-1].set_facecolor(CLASS_COL[c]); bp["boxes"][i-1].set_alpha(0.5)
    ax.scatter(i + rng.uniform(-.12, .12, len(x)), x, s=8, color=CLASS_COL[c], alpha=.6, zorder=3)
ax.set_xticks([1, 2, 3], [f"{c}\n(n={len(x)})" for c, x in zip(cl3, dl)])
ax.set_ylabel("int_abx_length (months)")
ax.set_title("Antibiotic course duration by regimen class" + (f"\nKruskal-Wallis p={kw_p:.3g}" if pd.notna(kw_p) else ""))
save(fig, "fig09_duration_by_class.png")

# Fig 10
ct = pd.crosstab(abx["regimen_class"], abx["completion"], normalize="index").reindex(CLASSES).fillna(0) * 100
ct = ct.reindex(columns=["Completed", "Stopped early", "Not documented"], fill_value=0)
fig, ax = plt.subplots(figsize=(8, 3.6)); left = np.zeros(len(ct))
for col, colr in zip(ct.columns, ["#55A868", "#C44E52", "#BBBBBB"]):
    ax.barh(ct.index, ct[col], left=left, color=colr, label=col); left += ct[col].to_numpy()
nc = abx["regimen_class"].value_counts()
ax.set_yticks(range(len(ct)), [f"{c} (n={nc.get(c, 0)})" for c in ct.index]); ax.invert_yaxis()
ax.set_xlabel("% of courses"); ax.legend(fontsize=8, frameon=False, bbox_to_anchor=(1.01, 1), loc="upper left")
ax.set_title("Antibiotic course completion by regimen class")
save(fig, "fig10_completion_by_class.png")

# Fig 11
sc_ = stops["stop_category"].value_counts().iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.barh(sc_.index, sc_.values, color="#C44E52")
for i, v in enumerate(sc_.values): ax.text(v, i, f" {v}", va="center")
ax.set_xlabel("Courses stopped early (n)"); ax.set_title(f"Reasons antibiotics were stopped early (N={len(stops)} courses)")
save(fig, "fig11_stop_reasons.png")

# Fig 12: every intervention type, antibiotics split into NTM-directed/mixed vs empiric/unclassifiable
FIG12_COL = {"Observation": "#CCB974", ABX_NTM_LBL: CLASS_COL["NTM-directed"], ABX_OTH_LBL: CLASS_COL["Empiric"],
             "Incomplete excision/biopsy": "#8172B3", "Complete excision": "#55A868"}
fig, ax = plt.subplots(figsize=(8.5, 3.6))
bar_ci(ax, all_types["Group"], all_types["Success %"], all_types["Cluster-bootstrap CI low"],
       all_types["Cluster-bootstrap CI high"], all_types["Success n"], all_types["Evaluable courses"],
       [FIG12_COL.get(gr, "#777777") for gr in all_types["Group"]],
       "Instance success (txfail=0), %, cluster-bootstrap 95% CI")
ax.set_title("Instance level: success of every intervention, by intervention type\n"
             "(antibiotics split by regimen class; mixed regimens counted as NTM-directed)")
save(fig, "fig12_instance_success_all_types.png")

# ======================= SAVE =======================
review = abx[["record_id", "redcap_repeat_instance", "seq", "abx_course_no", "int_dt", "int_abx_regimen",
              "ntm_drugs_found", "empiric_drugs_found", "regimen_class", "regimen_class_sens", "class_source",
              "int_abx_length", "int_abx_complete", "int_abx_stop", "stop_category", "txfail", "inst_success",
              "prior_surgery", "later_surgery", "next_int"]]
review.to_csv(os.path.join(OUTDIR, "regimen_classification_review.csv"), index=False)

patient_list = pt.copy()
patient_list["first_course_class"] = abx[abx["seq"].eq(1)].set_index("record_id")["regimen_class"]
patient_list["in_first_line_cohort"] = patient_list.index.isin(fa_fu.index)
patient_list["first_line_composite_success"] = fa_fu["composite_success"]
patient_list["antibiotic_only_success"] = ao_fu["success"]
patient_list["ntm_index_course_success"] = nt["inst_success"]
patient_list["ntm_cured_no_later_surgery"] = nt["cured_no_later_surgery"]

all_types_xlsx = pd.concat([all_types, pd.DataFrame([all_types_abx_total])], ignore_index=True)
notes = pd.DataFrame({"Note": [l.strip() for l in __doc__.strip().splitlines() if l.strip()]})
with pd.ExcelWriter(os.path.join(OUTDIR, "antibiotic_effectiveness_results.xlsx")) as w:
    for name, df_, idx_ in [
        ("Cohort counts", flow, False), ("P1 First-line", p1, False), ("P2 Second course", p2, False),
        ("P2 Class switches", p2_switch, True), ("P3 Antibiotic-only", p3, False),
        ("Fig3b by class", fig3b_class, False), ("Fig3b by drug", fig3b_drug, False),
        ("P4 NTM-directed", p4, False), ("P5 Abx then surgery", p5, False),
        ("Duration & completion", desc, False), ("Stop reasons", stop_tab, True),
        ("Stop reasons verbatim", stop_verbatim, False), ("Side effects", se_tab, False),
        ("Drugs mentioned", reg_counts, False), ("Instance success", inst, False),
        ("Instance GEE", gee_tab, False), ("After failed course", after_fail, True),
        ("After successful course", after_succ, True), ("Failure types", fail_spec, False),
        ("All intervention types", all_types_xlsx, False), ("Regimen review", review, False),
        ("Patient list", patient_list.reset_index(), False), ("Definitions", notes, False)]:
        df_.to_excel(w, sheet_name=name[:31], index=idx_)
with open(os.path.join(OUTDIR, "antibiotic_effectiveness_results.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(out_lines))
print(f"\nAll results + 13 figures saved in: {OUTDIR}")
