"""Pediatric cervicofacial NTM: complications after COMPLETE EXCISION, by treatment BEFORE excision.

Question: Complications were more frequent after prior biopsy or antibiotics, which may reflect the
procedure, more advanced disease, or both. Do adjusted analyses show that earlier definitive excision
(i.e., excision without prior biopsy/antibiotics, or with less delay) reduces complications?

ADJUSTMENT SET: parotid involvement, symptom duration, age, skin/fistula involvement, sex
(symptom duration can be switched off with INCLUDE_SYMPTOM_MONTHS = False in SETTINGS)
 - parotid_first_exam  lymph___6 on the earliest physical exam (by pe_dt, then instance)
 - age_years           `age` (REDCap auto-calc at original presentation), whole years
 - skin_fistula        SAME DEFINITION AS 06_complete_excision_effectiveness.py:
                       symptoms___4 (fistula) or symptoms___6 (skin color change) at ORIGINAL presentation
                       (medical-history form), OR lymph_appear___6/7/8 (erythematous / fistula / violaceous)
                       on ANY physical-exam instance. Imaging and exc_skin are NOT used.
                       Missing only if every source is blank.
                       CAVEAT: exam findings may post-date a prior biopsy/antibiotics, so adjusting for this
                       covariate may absorb part of the exposure effect.
 - male                sex coded M/F in the codebook (1/0, Male/Female also accepted)
 - symptom_months      priorsymp (months of symptoms before original presentation, 0-24).
                       NOTE: time_res (presentation -> last known disease) is NOT used; it spans the
                       treatment period and would be affected by the exposures and outcomes.

COHORT = EXACTLY THE COHORT USED IN 05_complications_analysis.py (Analyses 2 and 3)
 1. Patient records = non-repeating rows; exclude patients whose ONLY inclusion criterion is "None of the above".
 2. Complication denominator = followup == 1 ; any_comp = any of comp___1..5 (last follow-up, patient level).
 3. Complete-excision patients = >=1 intervention instance with int_type 4 (all interventions, not filtered).
 4. Chronology comes from int_dt only. Exposure is judged against the FIRST complete excision DATE with
    05's exposure_before() rule:
      Prior exposure | No recorded exposure | No prior exposure (later only)
      Same-day; order unknown | Timing indeterminate (a missing date)
    "Same-day" and "Timing indeterminate" are NOT assumed prior or not prior -> excluded from that exposure's
    comparison (as in 05), and counted in the cohort-flow table.
 5. Each exposure keeps 05's own cohort:
      Prior biopsy analysis      = 05 Analysis 2 cohort (biopsy timing known)
      Prior antibiotics analysis = 05 Analysis 3 cohort (antibiotic timing known)
      Any-prior-treatment: prior=1 if either exposure is a known prior; prior=0 if BOTH are known non-prior;
      otherwise excluded.
 6. Crude rates use Clopper-Pearson exact CIs and the same Fisher / chi-square test() helper as 05.

Models (complete-case on the covariates; Firth penalized logistic when events per variable are low)
 - each exposure vs none, unadjusted and adjusted
 - mutually adjusted biopsy + antibiotics (both timings known)
 - 4 pathways vs primary excision
 - time from presentation to first complete excision (per 30 days)
 - prior treatment + time together
 - sensitivity: also count pre-operative antibiotics recorded on the index excision

At the end the script reconciles its cohort with 05's output workbook (if 05 has been run).

Place this file beside IncidenceGeographicD_DATA_2026-12-06_1834.csv.
Run: python 19_complications_prior_treatment.py   (Mac: python3 ...; Windows: py ...)
Outputs: 19_prior_treatment_analysis/ (CSVs, one Excel workbook, text log, PNG figures 19a-19d)
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import beta, fisher_exact, chi2_contingency, chi2, norm, spearmanr
from scipy.special import expit
import statsmodels.api as sm

warnings.filterwarnings('ignore')

# ===================== SETTINGS =====================
HERE = Path(__file__).resolve().parent
DATA = HERE / 'IncidenceGeographicD_DATA_2026-12-06_1834.csv'
R05 = HERE / '05_complications_analysis' / 'complications_results.xlsx'  # optional, for reconciliation
OUTDIR = HERE / '19_prior_treatment_analysis'
OUTDIR.mkdir(exist_ok=True)
EXCLUDE_NONE_OF_ABOVE = True     # same as 05
EPV_FIRTH_BELOW = 10             # Firth when min(events, non-events) per predictor < this
INCLUDE_SYMPTOM_MONTHS = True    # priorsymp (symptom_months) in the adjustment set; False -> drop it
SF_HX = ['symptoms___4', 'symptoms___6']                              # medical history (presentation)
SF_PE = ['lymph_appear___6', 'lymph_appear___7', 'lymph_appear___8']  # any physical exam
# ====================================================

COMP = {'any_comp': 'Any complication',
        'comp___1': 'Medication side effects',
        'comp___2': 'Fistula',
        'comp___3': 'Unsatisfactory scarring',
        'comp___4': 'Facial nerve weakness',
        'comp___5': "Frey's syndrome"}
SHORT = {'any_comp': 'Any', 'comp___1': 'Med side\neffects', 'comp___2': 'Fistula',
         'comp___3': 'Scarring', 'comp___4': 'Facial nerve', 'comp___5': "Frey's"}
PATHWAYS = ['Primary excision', 'Prior biopsy/incomplete excision only',
            'Prior antibiotics only', 'Prior biopsy + antibiotics']
NONE_SET = {'No recorded exposure', 'No prior exposure (later only)'}
COVARS = ['parotid_first_exam', 'male', 'age_years', 'skin_fistula']
if INCLUDE_SYMPTOM_MONTHS:
    COVARS.append('symptom_months')
COVAR_TEXT = ('parotid involvement, sex, age, skin/fistula (presentation or exam)'
              + (', symptom duration' if INCLUDE_SYMPTOM_MONTHS else ''))
COMP_COLS = ['comp___1', 'comp___2', 'comp___3', 'comp___4', 'comp___5']

log = []
def report(*args):
    s = ' '.join(map(str, args)); print(s); log.append(s)


# ------------------------------------------------------------------ helpers (identical to 05)
def cp_ci(k, n):
    if not n: return np.nan, np.nan
    return (0 if k == 0 else beta.ppf(.025, k, n - k + 1) * 100,
            100 if k == n else beta.ppf(.975, k + 1, n - k) * 100)


def fmt(k, n):
    if not n: return '0/0'
    lo, hi = cp_ci(k, n)
    return f'{k}/{n} ({k / n * 100:.1f}%; 95% CI {lo:.1f}-{hi:.1f})'


def test(tab):
    tab = tab.loc[tab.sum(axis=1) > 0, tab.sum(axis=0) > 0]
    if min(tab.shape) < 2: return np.nan, 'Not testable'
    if tab.shape == (2, 2): return fisher_exact(tab.to_numpy())[1], "Fisher's exact"
    _, p, _, exp = chi2_contingency(tab.to_numpy())
    return p, 'Chi-square' + (' (sparse expected counts; interpret cautiously)' if (exp < 5).mean() > .2 else '')


def pfmt(p):
    return '' if pd.isna(p) else ('<0.001' if p < .001 else f'{p:.3f}')


# ------------------------------------------------------------------ Firth penalized logistic
def firth_logit(X, y, maxit=300, tol=1e-8):
    X = np.asarray(X, float); y = np.asarray(y, float); k = X.shape[1]

    def pll(b):
        eta = X @ b; p = expit(eta); W = p * (1 - p)
        I = (X * W[:, None]).T @ X
        sign, ld = np.linalg.slogdet(I)
        ll = np.sum(y * eta - np.logaddexp(0, eta))
        return ll + 0.5 * ld if sign > 0 else -np.inf

    b = np.zeros(k); cur = pll(b)
    for _ in range(maxit):
        eta = X @ b; p = expit(eta); W = p * (1 - p)
        I = (X * W[:, None]).T @ X; Iinv = np.linalg.pinv(I)
        XW = X * np.sqrt(W)[:, None]
        h = np.einsum('ij,jk,ik->i', XW, Iinv, XW)
        step = Iinv @ (X.T @ (y - p + h * (0.5 - p)))
        m = np.max(np.abs(step))
        if m > 5: step = step * 5 / m
        t = 1.0
        while t > 1e-8:
            new = b + t * step; val = pll(new)
            if np.isfinite(val) and val >= cur - 1e-10: break
            t /= 2
        b_new = b + t * step
        done = np.max(np.abs(b_new - b)) < tol
        b, cur = b_new, pll(b_new)
        if done: break
    eta = X @ b; p = expit(eta); W = p * (1 - p)
    cov = np.linalg.pinv((X * W[:, None]).T @ X)
    return b, cov, cur


def fit_logit(frame, y, terms, n_exp=1):
    """Ordinary logistic, or Firth when events-per-variable is low / fit fails.
    The first n_exp terms are the exposures; covariates with no variation are dropped."""
    sub = frame[[y] + terms].dropna()
    n = len(sub); ev = int(sub[y].sum())
    if n == 0 or ev == 0 or ev == n: return None
    keep = [t for t in terms if sub[t].nunique() > 1]
    dropped = [t for t in terms if t not in keep]
    if not any(t in keep for t in terms[:n_exp]): return None
    terms = keep
    X = sm.add_constant(sub[terms].astype(float), has_constant='add')
    names = list(X.columns); yv = sub[y].astype(float).to_numpy()
    epv = min(ev, n - ev) / len(terms)
    method, b, cov, pw, plr = None, None, None, None, {}
    if epv >= EPV_FIRTH_BELOW:
        try:
            res = sm.Logit(yv, X.to_numpy()).fit(disp=0, maxiter=300)
            if res.mle_retvals.get('converged', False) and np.all(np.isfinite(res.bse)) and res.bse.max() < 50:
                b, cov, pw, method = np.asarray(res.params), np.asarray(res.cov_params()), np.asarray(res.pvalues), 'Logistic'
        except Exception:
            pass
    if b is None:
        b, cov, full_pll = firth_logit(X.to_numpy(), yv)
        se_ = np.sqrt(np.diag(cov)); pw = 2 * norm.sf(np.abs(b / se_)); method = 'Firth penalized logistic'
        for j in range(1, len(names)):
            _, _, red_pll = firth_logit(np.delete(X.to_numpy(), j, axis=1), yv)
            plr[names[j]] = chi2.sf(max(0, 2 * (full_pll - red_pll)), 1)
    se = np.sqrt(np.diag(cov))
    return dict(n=n, events=ev, epv=epv, method=method, names=names, b=np.asarray(b), cov=np.asarray(cov),
                se=se, p=np.asarray(pw), plr=plr, X=X, dropped=dropped)


def model_rows(frame, label, y, terms, n_exp=1):
    info = fit_logit(frame, y, terms, n_exp)
    start = frame[[y] + terms[:n_exp]].dropna().shape[0]
    if info is None:
        return [{'Model': label, 'Outcome': COMP.get(y, y), 'Term': terms[0], 'N': start, 'Events': np.nan,
                 'Method': '', 'Status': 'not estimable (no events / all events / no exposure variation)'}], None
    rows = []
    for j, nm in enumerate(info['names']):
        if nm == 'const': continue
        rows.append({'Model': label, 'Outcome': COMP.get(y, y), 'Term': nm, 'N': info['n'], 'Events': info['events'],
                     'Events per variable': round(info['epv'], 1), 'Method': info['method'],
                     'OR': np.exp(info['b'][j]),
                     'CI low': np.exp(info['b'][j] - 1.959964 * info['se'][j]),
                     'CI high': np.exp(info['b'][j] + 1.959964 * info['se'][j]),
                     'p': info['p'][j], 'p (penalized LR; Firth only)': info['plr'].get(nm, np.nan),
                     'Dropped for missing data': start - info['n'],
                     'Covariates dropped (no variation)': ', '.join(info['dropped']), 'Status': 'fit'})
    return rows, info


# ================================================================== COHORT (identical to 05)
if not DATA.exists(): raise FileNotFoundError(f'CSV not found: {DATA}')
d = pd.read_csv(DATA, low_memory=False)
d['record_id'] = d['record_id'].astype(str)

base = d[d['redcap_repeat_instrument'].isna()].drop_duplicates('record_id').copy()
flow = [['Patient records (non-repeating rows)', len(base)]]
report('Non-repeating patient records:', len(base))
if EXCLUDE_NONE_OF_ABOVE:
    inc = [col for col in base if col.startswith('inclusion_criteria___') and col != 'inclusion_criteria___10']
    none = pd.to_numeric(base['inclusion_criteria___10'], errors='coerce').eq(1)
    others = base[inc].apply(pd.to_numeric, errors='coerce').fillna(0).sum(axis=1).eq(0)
    report('Excluded: only None of the above inclusion criterion:', int((none & others).sum()))
    base = base.loc[~(none & others)].copy()
flow.append(['After excluding "none of the above" only', len(base)])

# Follow-up patients = complication denominator (05)
c = base.loc[pd.to_numeric(base['followup'], errors='coerce').eq(1)].copy()
flow.append(['With documented last follow-up (followup = 1)', len(c)])
for v in COMP_COLS: c[v] = pd.to_numeric(c[v], errors='coerce')
c['any_comp'] = (c[COMP_COLS].fillna(0).sum(axis=1) > 0).astype(int)
for v in COMP_COLS: c[v] = c[v].fillna(0).eq(1).astype(int)

# ALL intervention instances (not restricted to the analysis cohort), chronology by int_dt (05)
iv_cols = ['record_id', 'redcap_repeat_instance', 'int_type', 'int_dt'] + [x for x in ['preop_ab'] if x in d.columns]
full_iv = d.loc[d['redcap_repeat_instrument'].eq('interventionsmanagement'), iv_cols].copy()
full_iv['int_type'] = pd.to_numeric(full_iv['int_type'], errors='coerce')
full_iv = full_iv[full_iv['int_type'].isin([1, 2, 3, 4])].drop_duplicates(['record_id', 'redcap_repeat_instance']).copy()
full_iv['int_dt_parsed'] = pd.to_datetime(full_iv['int_dt'], errors='coerce')
full_iv['inst'] = pd.to_numeric(full_iv['redcap_repeat_instance'], errors='coerce')

exc = full_iv.loc[full_iv['int_type'].eq(4)].copy()
first_exc = exc.groupby('record_id')['int_dt_parsed'].min()
biopsy_dates = full_iv.loc[full_iv['int_type'].eq(3)].groupby('record_id')['int_dt_parsed'].agg(list)
abx_dates = full_iv.loc[full_iv['int_type'].eq(2)].groupby('record_id')['int_dt_parsed'].agg(list)


def exposure_before(rid, dates_by_id):  # verbatim from 05
    if rid not in dates_by_id.index: return 'No recorded exposure'
    exdate = first_exc.get(rid, pd.NaT)
    dates = dates_by_id.get(rid, [])
    if pd.isna(exdate) or any(pd.isna(v) for v in dates):
        return 'Timing indeterminate'
    if any(v < exdate for v in dates): return 'Prior exposure'
    if any(v == exdate for v in dates): return 'Same-day; order unknown'
    return 'No prior exposure (later only)'


# Complete-excision patients with follow-up (05's exc_c)
c = c.loc[c['record_id'].isin(exc['record_id'])].copy()
flow.append(['...with >=1 complete excision = 05 complication cohort (exc_c)', len(c)])
report('\nComplete-excision patients with follow-up (05 cohort):', len(c))

c['status_biopsy'] = c['record_id'].map(lambda r: exposure_before(r, biopsy_dates))
c['status_abx'] = c['record_id'].map(lambda r: exposure_before(r, abx_dates))


def one(s):  # 1 = known prior, 0 = known not prior, NaN = same-day / indeterminate
    return 1.0 if s == 'Prior exposure' else (0.0 if s in NONE_SET else np.nan)


c['prior_biopsy'] = c['status_biopsy'].map(one)  # = 05 Analysis 2 groups
c['prior_abx'] = c['status_abx'].map(one)        # = 05 Analysis 3 groups


def any_prior_f(sb, sa):
    if sb == 'Prior exposure' or sa == 'Prior exposure': return 1.0
    if sb in NONE_SET and sa in NONE_SET: return 0.0
    return np.nan


c['any_prior'] = [any_prior_f(a, b) for a, b in zip(c['status_biopsy'], c['status_abx'])]


def pathway_f(pb, pa):
    if pd.isna(pb) or pd.isna(pa): return 'Timing indeterminate'
    return {(0, 0): PATHWAYS[0], (1, 0): PATHWAYS[1], (0, 1): PATHWAYS[2], (1, 1): PATHWAYS[3]}[(int(pb), int(pa))]


c['pathway'] = [pathway_f(a, b) for a, b in zip(c['prior_biopsy'], c['prior_abx'])]
for nm, lab in [('cat_biopsy_only', PATHWAYS[1]), ('cat_abx_only', PATHWAYS[2]), ('cat_both', PATHWAYS[3])]:
    c[nm] = np.where(c['pathway'].eq('Timing indeterminate'), np.nan, c['pathway'].eq(lab).astype(float))

# Sensitivity S1: pre-operative antibiotics recorded on the index (earliest) complete excision
if 'preop_ab' in exc.columns:
    idx = exc.sort_values(['int_dt_parsed', 'inst'], na_position='last').drop_duplicates('record_id').set_index('record_id')
    c['preop_ab_index'] = c['record_id'].map(pd.to_numeric(idx['preop_ab'], errors='coerce'))
else:
    c['preop_ab_index'] = np.nan
c['any_prior_incl_preop_ab'] = np.where(c['any_prior'].eq(1) | c['preop_ab_index'].eq(1), 1.0,
                                        np.where(c['any_prior'].eq(0), 0.0, np.nan))

# ---- covariates
# age: REDCap auto-calculated age at original presentation (whole years)
c['age_years'] = np.floor(pd.to_numeric(c['age'], errors='coerce'))
# sex: codebook is M / F (also accepts 1/0 or Male/Female); anything else -> missing
c['male'] = c['sex'].astype(str).str.strip().str.upper().map(
    {'M': 1.0, 'MALE': 1.0, '1': 1.0, '1.0': 1.0, 'F': 0.0, 'FEMALE': 0.0, '0': 0.0, '0.0': 0.0})
# symptom duration before original presentation, months (priorsymp, 0-24) - used only if INCLUDE_SYMPTOM_MONTHS
c['symptom_months'] = pd.to_numeric(c['priorsymp'], errors='coerce')

# skin/fistula involvement (SAME DEFINITION AS 06):
#   symptoms___4 / symptoms___6 at original presentation (medical history), OR
#   lymph_appear___6/7/8 on ANY physical-exam instance. Imaging and exc_skin NOT used.
#   Missing only if every source is blank.
hx = c[SF_HX].apply(pd.to_numeric, errors='coerce')
pe_sf = d.loc[d['redcap_repeat_instrument'].eq('physical_exam'), ['record_id'] + SF_PE].copy()
pe_sf[SF_PE] = pe_sf[SF_PE].apply(pd.to_numeric, errors='coerce')
pe_sf = pe_sf.groupby('record_id')[SF_PE].max()
pe_c = pe_sf.reindex(c['record_id']).set_axis(c.index)
sf_all = pd.concat([hx, pe_c], axis=1)
c['skin_fistula'] = np.where(sf_all.isna().all(axis=1), np.nan, sf_all.eq(1).any(axis=1).astype(float))
sf_src = sf_all.eq(1).sum()
report('\nSkin/fistula sources (patients with box checked):\n' + sf_src.to_string())
report('Skin/fistula involved:', int(c['skin_fistula'].eq(1).sum()), 'of', len(c),
       '| missing (all sources blank):', int(c['skin_fistula'].isna().sum()))

# parotid involvement: lymph___6 on the EARLIEST physical exam (by pe_dt, then instance), non-intervention rows
pe = d.loc[~d['redcap_repeat_instrument'].eq('interventionsmanagement') & d['lymph___6'].notna(),
           ['record_id', 'redcap_repeat_instance', 'pe_dt', 'lymph___6']].copy()
pe['inst'] = pd.to_numeric(pe['redcap_repeat_instance'], errors='coerce').fillna(0)
pe['pe_dt_parsed'] = pd.to_datetime(pe['pe_dt'], errors='coerce')
pe = pe.sort_values(['record_id', 'pe_dt_parsed', 'inst'], na_position='last').drop_duplicates('record_id').set_index('record_id')
c['parotid_first_exam'] = c['record_id'].map(pd.to_numeric(pe['lymph___6'], errors='coerce'))

# time presentation -> first complete excision (05: negative values set to missing)
c['first_excision_date'] = c['record_id'].map(first_exc)
c['presentation_date'] = pd.to_datetime(c['physpresent_dt'], errors='coerce')
c['delay_days'] = (c['first_excision_date'] - c['presentation_date']).dt.days
c['date_conflict'] = c['delay_days'] < 0
c.loc[c['delay_days'] < 0, 'delay_days'] = np.nan
c['delay_30d'] = c['delay_days'] / 30.0

# ---- cohort flow
cc_all = lambda x: int(c[['any_comp'] + x].dropna().shape[0])
flow += [
    ['Prior-BIOPSY analysis cohort (05 Analysis 2: biopsy timing known)', int(c['prior_biopsy'].notna().sum())],
    ['   prior biopsy', int(c['prior_biopsy'].eq(1).sum())],
    ['   no prior biopsy', int(c['prior_biopsy'].eq(0).sum())],
    ['   excluded: same-day / timing indeterminate', int(c['prior_biopsy'].isna().sum())],
    ['Prior-ANTIBIOTIC analysis cohort (05 Analysis 3: antibiotic timing known)', int(c['prior_abx'].notna().sum())],
    ['   prior antibiotics', int(c['prior_abx'].eq(1).sum())],
    ['   no prior antibiotics', int(c['prior_abx'].eq(0).sum())],
    ['   excluded: same-day / timing indeterminate', int(c['prior_abx'].isna().sum())],
    ['ANY-prior-treatment cohort', int(c['any_prior'].notna().sum())],
    ['   any prior treatment', int(c['any_prior'].eq(1).sum())],
    ['   no prior treatment', int(c['any_prior'].eq(0).sum())],
    ['   excluded: indeterminate', int(c['any_prior'].isna().sum())],
    ['4-pathway cohort (both timings known)', int(c['pathway'].isin(PATHWAYS).sum())],
    ['Adjusted models, complete-case on covariates: prior biopsy', cc_all(['prior_biopsy'] + COVARS)],
    ['Adjusted models, complete-case on covariates: prior antibiotics', cc_all(['prior_abx'] + COVARS)],
    ['Adjusted models, complete-case on covariates: any prior treatment', cc_all(['any_prior'] + COVARS)],
    ['Adjusted models, complete-case: time to excision', cc_all(['delay_30d'] + COVARS)],
]
flow = pd.DataFrame(flow, columns=['Step', 'Patients'])
report('\n=== COHORT FLOW ===\n' + flow.to_string(index=False))
report('\nStatus counts (biopsy):\n' + c['status_biopsy'].value_counts().to_string())
report('\nStatus counts (antibiotics):\n' + c['status_abx'].value_counts().to_string())
report('\nPathway counts:\n' + c['pathway'].value_counts().to_string())
report('\nAdjustment set:', ', '.join(COVARS))
report('\nCovariate missingness (n missing of', len(c), '):\n' + c[COVARS + ['delay_30d']].isna().sum().to_string())
report('\nCovariate summary (mean = proportion for 0/1 variables):\n' +
       c[COVARS].describe().T[['count', 'mean', 'min', 'max']].round(2).to_string())
report('\nPatients with ALL', len(COVARS), 'covariates:', int(c[COVARS].dropna().shape[0]), 'of', len(c))


# ================================================================== CRUDE RATES (05 helpers)
EXPOSURES = [('prior_biopsy', 'Prior biopsy/incomplete excision', 'No prior biopsy', 'Prior biopsy'),
             ('prior_abx', 'Prior antibiotics', 'No prior antibiotics', 'Prior antibiotics'),
             ('any_prior', 'Any prior treatment', 'No prior treatment', 'Any prior treatment')]
crude_rows = []
for col, elabel, nolab, yeslab in EXPOSURES:
    cohort = c[c[col].notna()]
    for v, label in COMP.items():
        a = cohort[cohort[col].eq(1)]; b = cohort[cohort[col].eq(0)]
        ka, kb = int(a[v].sum()), int(b[v].sum())
        tab = pd.DataFrame({1: [ka, kb], 0: [len(a) - ka, len(b) - kb]})
        p, m = test(tab)
        try: orr = fisher_exact(tab.to_numpy())[0]
        except Exception: orr = np.nan
        crude_rows.append({'Exposure': elabel, 'Outcome': label,
                           f'{yeslab} (N={len(a)})': fmt(ka, len(a)), f'{nolab} (N={len(b)})': fmt(kb, len(b)),
                           'Exposed events': ka, 'Exposed N': len(a), 'Unexposed events': kb, 'Unexposed N': len(b),
                           'Fisher OR (crude)': orr, 'p': p, 'Test': m})
crude = pd.DataFrame(crude_rows)
report('\n=== CRUDE COMPARISONS (05 cohort rules) ===')
for col, elabel, nolab, yeslab in EXPOSURES:
    sub = crude[crude['Exposure'].eq(elabel)]
    report(f'\n-- {elabel} --')
    for _, r in sub.iterrows():
        report(' ', r['Outcome'][:42].ljust(44), f"exposed {int(r['Exposed events'])}/{int(r['Exposed N'])}",
               f"| unexposed {int(r['Unexposed events'])}/{int(r['Unexposed N'])}", f"| Fisher p={pfmt(r['p'])}")

known4 = c[c['pathway'].isin(PATHWAYS)].copy()
prow = []
for v, label in COMP.items():
    r = {'Outcome': label}
    for g in PATHWAYS:
        sub = known4[known4['pathway'].eq(g)]
        r[f'{g} (N={len(sub)})'] = fmt(int(sub[v].sum()), len(sub))
    tab = pd.crosstab(known4['pathway'], known4[v]).reindex(index=PATHWAYS, columns=[0, 1], fill_value=0)
    r['p (4 pathways)'], r['Test'] = test(tab)
    prow.append(r)
crude4 = pd.DataFrame(prow)
report('\n=== CRUDE BY 4 PATHWAYS ===\n' + crude4.to_string(index=False))


# ================================================================== MODELS
mrows = []; fits = {}
for col, elabel, nolab, yeslab in EXPOSURES:
    for v in COMP:
        r, _ = model_rows(c, f'Unadjusted: {elabel}', v, [col]); mrows += r
        r, _ = model_rows(c, f'Adjusted: {elabel}', v, [col] + COVARS); mrows += r
for v in ['any_comp']:
    r, _ = model_rows(c, 'Adjusted: biopsy + antibiotics together', v, ['prior_biopsy', 'prior_abx'] + COVARS, n_exp=2); mrows += r
    r, _ = model_rows(c, 'Adjusted: pathway vs primary excision', v, ['cat_biopsy_only', 'cat_abx_only', 'cat_both'] + COVARS, n_exp=3); mrows += r
    r, info = model_rows(c, 'Adjusted: time to first complete excision (per 30 days)', v, ['delay_30d'] + COVARS); mrows += r
    fits[('delay', v)] = info
    r, _ = model_rows(c, 'Adjusted: any prior treatment + time to excision', v, ['any_prior', 'delay_30d'] + COVARS, n_exp=2); mrows += r
cc = c[['delay_30d', 'any_prior']].dropna()
if len(cc) > 2 and cc['any_prior'].nunique() > 1 and cc['delay_30d'].nunique() > 1:
    rho, pr = spearmanr(cc['delay_30d'], cc['any_prior'])
    mrows.append({'Model': 'Collinearity check', 'Outcome': 'Spearman: time to excision vs any prior treatment',
                  'Term': 'rho', 'N': len(cc), 'OR': rho, 'p': pr, 'Status': 'info'})
models = pd.DataFrame(mrows)
report('\n=== MODELS: exposure terms only (OR >1 = more complications) ===')
exp_terms = ['prior_biopsy', 'prior_abx', 'any_prior', 'cat_biopsy_only', 'cat_abx_only', 'cat_both', 'delay_30d', 'rho']
show = models[models['Term'].isin(exp_terms)]
cols_show = [x for x in ['Model', 'Outcome', 'Term', 'N', 'Events', 'Method', 'OR', 'CI low', 'CI high', 'p'] if x in show.columns]
report(show[cols_show].round(4).to_string(index=False))

# covariate effects in the primary adjusted model (any complication, any prior treatment)
cov_show = models[(models['Model'].eq('Adjusted: Any prior treatment')) & (models['Outcome'].eq(COMP['any_comp']))]
if len(cov_show) and 'OR' in cov_show.columns:
    report('\n=== ADJUSTED MODEL, ANY COMPLICATION: ALL TERMS ===\n' +
           cov_show[['Term', 'N', 'Events', 'Method', 'OR', 'CI low', 'CI high', 'p']].round(4).to_string(index=False))

# ---- sensitivity (adjusted any-complication, any prior treatment)
srows = []
def sens(label, col):
    f = c.copy(); f['any_prior_s'] = f[col]
    r, _ = model_rows(f, label, 'any_comp', ['any_prior_s'] + COVARS)
    for x in r:
        if x.get('Term') == 'any_prior_s':
            x['Term'] = 'any_prior'; srows.append(x)

sens('Primary (05 rules; indeterminate/same-day excluded)', 'any_prior')
if c['preop_ab_index'].notna().any():
    sens('S1: also count pre-operative antibiotics at the index excision', 'any_prior_incl_preop_ab')
sens_df = pd.DataFrame(srows)
if len(sens_df):
    report('\n=== SENSITIVITY ===\n' + sens_df[[x for x in ['Model', 'N', 'Events', 'Method', 'OR', 'CI low', 'CI high', 'p'] if x in sens_df.columns]].round(4).to_string(index=False))


# ================================================================== AUDIT + RECONCILIATION WITH 05
audit_cols = (['record_id', 'first_excision_date', 'status_biopsy', 'status_abx', 'prior_biopsy', 'prior_abx', 'any_prior',
               'pathway', 'preop_ab_index', 'delay_days', 'date_conflict'] + COMP_COLS + ['any_comp']
              + COVARS + [x for x in ['symptom_months'] if x not in COVARS])
audit = c[audit_cols].copy()
audit = pd.concat([audit, sf_all.eq(1).astype(int).add_prefix('sf_src_')], axis=1)  # skin/fistula source flags
recon = None
report('\n=== RECONCILIATION WITH 05 ===')
if R05.exists():
    try:
        h = pd.read_excel(R05, sheet_name='Complete excision histories')
        h['record_id'] = h['record_id'].astype(str)
        m = h[['record_id', 'prior_biopsy_status', 'prior_antibiotic_status']].merge(
            audit[['record_id', 'status_biopsy', 'status_abx']], on='record_id', how='outer', indicator=True)
        both = m[m['_merge'].eq('both')]
        bad_b = both['prior_biopsy_status'].ne(both['status_biopsy'])
        bad_a = both['prior_antibiotic_status'].ne(both['status_abx'])
        report('Patients in 05 complete-excision/follow-up cohort:', len(h), '| in this script:', len(audit))
        report('Only in 05:', int(m['_merge'].eq('left_only').sum()), '| only in 19:', int(m['_merge'].eq('right_only').sum()))
        report('Biopsy-status mismatches:', int(bad_b.sum()), '| antibiotic-status mismatches:', int(bad_a.sum()))
        recon = m[(m['_merge'] != 'both') | m.index.isin(both.index[bad_b | bad_a])]
        report('RESULT:', 'cohort reproduces 05 exactly.' if recon.empty else 'MISMATCH - see 19_reconciliation_with_05.csv')
    except Exception as e:
        report('Could not read 05 workbook (sheet "Complete excision histories"):', e)
else:
    report('05 workbook not found at', R05, '- run 05 first to enable this check.')


# ================================================================== WRITE TABLES
flow.to_csv(OUTDIR / '19_cohort_flow.csv', index=False)
crude.to_csv(OUTDIR / '19_crude_by_exposure.csv', index=False)
crude4.to_csv(OUTDIR / '19_crude_by_pathway.csv', index=False)
models.to_csv(OUTDIR / '19_models.csv', index=False)
sens_df.to_csv(OUTDIR / '19_sensitivity.csv', index=False)
audit.to_csv(OUTDIR / '19_patient_audit.csv', index=False)
if recon is not None: recon.to_csv(OUTDIR / '19_reconciliation_with_05.csv', index=False)
with pd.ExcelWriter(OUTDIR / '19_results.xlsx', engine='openpyxl') as w:
    flow.to_excel(w, sheet_name='Cohort flow', index=False)
    crude.to_excel(w, sheet_name='Crude by exposure', index=False)
    crude4.to_excel(w, sheet_name='Crude by pathway', index=False)
    models.to_excel(w, sheet_name='Models', index=False)
    sens_df.to_excel(w, sheet_name='Sensitivity', index=False)
    audit.to_excel(w, sheet_name='Patient audit', index=False)
    if recon is not None: recon.to_excel(w, sheet_name='Reconciliation vs 05', index=False)


# ================================================================== FIGURES
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
def save(fig, name):
    fig.tight_layout(); fig.savefig(OUTDIR / name, dpi=300, bbox_inches='tight'); plt.close(fig)
    report('Saved:', name)

# 19a: crude rates, exposed vs unexposed, one panel per exposure (05 style: exact CI + p)
fig, axes = plt.subplots(1, 3, figsize=(20, 6), sharey=True)
outs = list(COMP)
for ax, (col, elabel, nolab, yeslab) in zip(axes, EXPOSURES):
    cohort = c[c[col].notna()]; x = np.arange(len(outs)); w = .38
    for j, (val, nm, colr) in enumerate([(0, nolab, '#4C72B0'), (1, yeslab, '#DD8452')]):
        sub = cohort[cohort[col].eq(val)]; n = len(sub)
        ks = [int(sub[v].sum()) for v in outs]
        pc = np.array([100 * k / n if n else 0 for k in ks])
        bnd = [cp_ci(k, n) for k in ks]
        lo = np.array([0 if (not n) else b_[0] for b_ in bnd]); hi = np.array([0 if (not n) else b_[1] for b_ in bnd])
        ax.bar(x + (j - .5) * w, pc, w, yerr=[np.maximum(0, pc - lo), np.maximum(0, hi - pc)], capsize=2,
               color=colr, label=f'{nm} (n={n})', error_kw={'elinewidth': .8})
    ps = crude[crude['Exposure'].eq(elabel)].set_index('Outcome')['p']
    for i, v in enumerate(outs):
        pv = ps.get(COMP[v], np.nan)
        if pd.notna(pv): ax.text(i, 103, 'p<0.001' if pv < .001 else f'p={pv:.3f}', ha='center', fontsize=8)
    ax.set_xticks(x, [SHORT[v] for v in outs]); ax.set_ylim(0, 110)
    ax.set_title(elabel); ax.legend(frameon=False, fontsize=8, loc='upper center', bbox_to_anchor=(.5, -.15), ncol=1)
axes[0].set_ylabel('Patients with complication (%), exact 95% CI')
fig.suptitle('Fig 19a. Complications after complete excision, by treatment before excision (05 cohort)')
save(fig, 'Fig19a_crude_complications_by_prior_treatment.png')

# 19b / 19c: forest plots
def forest(specs, fname, title):
    fig, ax = plt.subplots(figsize=(11, max(4, 0.45 * len(specs) + 2))); yt, yl = [], []
    for i, (model, outcome, term, lab, colr) in enumerate(specs):
        yt.append(-i); yl.append(lab)
        r = models[(models['Model'].eq(model)) & (models['Outcome'].eq(COMP[outcome])) & (models['Term'].eq(term)) & (models['Status'].eq('fit'))]
        if r.empty: continue
        r = r.iloc[0]
        ax.errorbar(r['OR'], -i, xerr=[[r['OR'] - r['CI low']], [r['CI high'] - r['OR']]], fmt='o', color=colr, capsize=3)
        ax.text(1.02, -i, f"{r['OR']:.2f} ({r['CI low']:.2f}-{r['CI high']:.2f}); p={r['p']:.3g}; n={int(r['N'])}",
                transform=ax.get_yaxis_transform(), va='center', fontsize=8)
    ax.axvline(1, ls='--', color='gray'); ax.set_xscale('log'); ax.set_yticks(yt, yl)
    ax.set_xlabel('Odds ratio (log scale); >1 = more complications'); ax.set_title(title)
    save(fig, fname)

specs = []
for col, elabel, nolab, yeslab in EXPOSURES:
    specs.append((f'Unadjusted: {elabel}', 'any_comp', col, f'{elabel} - unadjusted', '#999999'))
    specs.append((f'Adjusted: {elabel}', 'any_comp', col, f'{elabel} - adjusted', '#4C72B0'))
forest(specs, 'Fig19b_forest_prior_treatment.png',
       'Fig 19b. Any complication: prior treatment vs no prior treatment before complete excision\nunadjusted (grey) vs adjusted (blue)\n'
       f'Adjusted for {COVAR_TEXT}')

specs = [('Adjusted: pathway vs primary excision', 'any_comp', term, tl, '#C4647A')
         for term, tl in [('cat_biopsy_only', 'Prior biopsy only'), ('cat_abx_only', 'Prior antibiotics only'),
                          ('cat_both', 'Biopsy + antibiotics')]]
forest(specs, 'Fig19c_forest_pathways.png',
       f'Fig 19c. Any complication: adjusted odds ratios by pathway (reference = primary excision)\nAdjusted for {COVAR_TEXT}')

# 19d: adjusted probability vs time to excision
fig, ax0 = plt.subplots(figsize=(8, 5)); axes = [ax0]
for ax, v in zip(axes, ['any_comp']):
    info = fits.get(('delay', v))
    if info is None or 'delay_30d' not in info['names']: ax.set_axis_off(); continue
    names = info['names']; X = info['X']; means = X.mean(axis=0).to_numpy()
    xmax = float(np.nanpercentile(c['delay_30d'].dropna(), 95)); grid = np.linspace(0, xmax, 60)
    jd = names.index('delay_30d'); G = np.tile(means, (len(grid), 1)); G[:, jd] = grid
    eta = G @ info['b']; se = np.sqrt(np.einsum('ij,jk,ik->i', G, info['cov'], G))
    pr, lo, hi = expit(eta) * 100, expit(eta - 1.96 * se) * 100, expit(eta + 1.96 * se) * 100
    mo = grid * 30 / 30.4375
    ax.plot(mo, pr, color='#4C72B0'); ax.fill_between(mo, lo, hi, color='#4C72B0', alpha=.2)
    dd = c['delay_days'].dropna() / 30.4375
    ax.plot(dd, np.full(len(dd), -1.5), '|', color='gray', alpha=.5, ms=8)
    pdv = models[(models['Model'].str.startswith('Adjusted: time')) & (models['Outcome'].eq(COMP[v])) & (models['Term'].eq('delay_30d'))]['p']
    ax.set_title(f"Any complication\nadjusted trend p={pdv.iloc[0]:.3f}; n={info['n']}")
    ax.set_ylim(-3, 100); ax.set_xlabel('Months from first presentation to first complete excision')
axes[0].set_ylabel('Adjusted predicted probability (%)')
fig.suptitle('Fig 19d. Adjusted probability of complication vs time to complete excision (covariates at sample mean)')
save(fig, 'Fig19d_timing_to_excision.png')

(OUTDIR / '19_results.txt').write_text('\n'.join(log), encoding='utf-8')
report('\nDONE. Results:', OUTDIR)
