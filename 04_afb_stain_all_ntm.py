#!/usr/bin/env python3
"""Question 5: Does acid-fast bacillus (AFB) staining accurately diagnose NTM?
        ALL NTM patients (NOT limited to culture- or PCR-confirmed).

Reads the RAW-coded REDCap CSV export (never modifies it) and writes everything
to a folder named 04_afb_stain_all_ntm next to the CSV.

POPULATION   = every patient in the export except those who checked "None of the above"
               (inclusion_criteria___10). Culture/PCR confirmation is NOT required.
               Lab-confirmed (culture criterion and/or positive PCR in biop_pcr_results)
               vs clinical/other (neither) is shown as a subgroup only.
PATHOLOGY READ AVAILABLE = an intervention instance with int_type in (3, 4)
               AND any biop_loc___* = 1 AND at least one biop_pathread_*___* checked.
               Patients are counted once (any qualifying instance).
AFB+         = any biop_pathread_*___4 = 1  (lvl1a, lvl1b, lvl2a, lvl2b, lvl3, lvl4, lvl5a,
               lvl5b, lvl6, pot, pph, smg, oth)
Necrotizing granulomas = any biop_pathread_*___1 = 1
AFB vs culture = exact McNemar test.

Run (no arguments, if the CSV is in the same folder as this script):
    python 04_afb_stain_all_ntm.py
Or with a path:
    python 04_afb_stain_all_ntm.py "C:\\path\\to\\IncidenceGeographicD_DATA_2026-12-06_1834.csv"

Needs: pandas, numpy, scipy, matplotlib
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT_NAME = '04_afb_stain_all_ntm'
NEEDED = ['record_id', 'redcap_repeat_instrument', 'int_type', 'biop_mbculture',
          'inclusion_criteria___1', 'inclusion_criteria___10', 'biop_pcr_results']
LOC_RE = re.compile(r'^biop_loc___\d+$')
PATH_RE = re.compile(r'^biop_pathread_(lvl1a|lvl1b|lvl2a|lvl2b|lvl3|lvl4|lvl5a|lvl5b|lvl6|pot|pph|smg|oth)___(\d+)$')
G_LAB, G_CLIN = 'Lab-confirmed', 'Clinical / other'

# ---------------- PCR free-text classification (used only to label the subgroup) ----------------
NEG_START = re.compile(r'^\s*(no\b|negative)', re.I)
NOT_REPORTED = re.compile(r'not reported', re.I)
NTM_WORDS = re.compile(r'mycobacter|\bmac\b|avium|intracellulare|haemophilum|'
                       r'hemaphilium|chelonae|abscessus|fortuitum|szulgai|'
                       r'atypical', re.I)


def classify_pcr(txt):
    if pd.isna(txt) or not str(txt).strip():
        return pd.NA
    t = str(txt).strip()
    if NOT_REPORTED.search(t):
        return pd.NA
    if NEG_START.search(t):
        return 'negative'
    if NTM_WORDS.search(t):
        return 'positive'
    return 'unclassified'


# ---------------- loading ----------------
def load(path):
    path = Path(path)
    if path.suffix.lower() in ('.xlsx', '.xls'):
        raw = pd.read_excel(path, dtype=object)
    else:
        raw = pd.read_csv(path, dtype=object, keep_default_na=False, na_values=[''])
    missing = [c for c in NEEDED if c not in raw.columns]
    loc_cols = [c for c in raw.columns if LOC_RE.match(c)]
    path_cols = [c for c in raw.columns if PATH_RE.match(c)]
    if not loc_cols or not path_cols:
        missing += ['biop_loc___* / biop_pathread_*___*']
    if missing:
        raise SystemExit('Missing columns (this script needs the RAW-coded export, '
                         'not the labels export): ' + ', '.join(missing))
    raw = raw.map(lambda x: x.strip() if isinstance(x, str) and x.strip() else
                  (pd.NA if (isinstance(x, str) or pd.isna(x)) else x))

    base = raw[raw['redcap_repeat_instrument'].isna()].copy()   # one row per patient
    if base['record_id'].duplicated().any():
        raise SystemExit('Duplicate patient rows. Nothing written.')

    rep = raw[raw['redcap_repeat_instrument'] == 'interventionsmanagement'].copy()
    rep['pcr_class'] = rep['biop_pcr_results'].map(classify_pcr)
    pcr_pos = rep.loc[rep['pcr_class'] == 'positive'].groupby('record_id').size()
    unclassified = rep.loc[rep['pcr_class'] == 'unclassified', ['record_id', 'biop_pcr_results']]

    num = lambda cols: rep[cols].apply(pd.to_numeric, errors='coerce').fillna(0)
    afb_cols = [c for c in path_cols if PATH_RE.match(c).group(2) == '4']
    nec_cols = [c for c in path_cols if PATH_RE.match(c).group(2) == '1']
    rep['is_34'] = pd.to_numeric(rep['int_type'], errors='coerce').isin([3, 4])
    rep['has_loc'] = num(loc_cols).sum(axis=1) > 0
    rep['has_path'] = num(path_cols).sum(axis=1) > 0
    rep['afb'] = num(afb_cols).sum(axis=1) > 0
    rep['nec'] = num(nec_cols).sum(axis=1) > 0
    rep['mb_done'] = pd.to_numeric(rep['biop_mbculture'], errors='coerce') == 1

    proc = rep[rep.is_34]
    elig = rep[rep.is_34 & rep.has_loc & rep.has_path]
    pid = lambda s: set(s.record_id)

    df = pd.DataFrame({
        'record_id': base['record_id'].values,
        'culture_criterion': pd.to_numeric(base['inclusion_criteria___1']).values,
        'none_of_above': pd.to_numeric(base['inclusion_criteria___10']).values,
    })
    df['pcr_positive'] = df['record_id'].isin(pcr_pos.index).astype(int)
    df['had_biopsy_or_excision'] = df.record_id.isin(pid(proc)).astype(int)
    df['biopsy_with_location'] = df.record_id.isin(pid(proc[proc.has_loc])).astype(int)
    df['pathology_read'] = df.record_id.isin(pid(elig)).astype(int)
    df['afb_pos'] = df.record_id.isin(pid(elig[elig.afb])).astype(int)
    df['nec_gran'] = df.record_id.isin(pid(elig[elig.nec])).astype(int)
    df['mb_culture_done'] = df.record_id.isin(pid(proc[proc.mb_done])).astype(int)
    return df, rep, unclassified


# ---------------- stats helpers ----------------
def cp_ci(k, n):
    z = st.binomtest(int(k), int(n)).proportion_ci(method='exact')   # Clopper-Pearson
    return z.low, z.high


def pct_str(k, n):
    if n == 0:
        return 'n/a (no patients)'
    lo, hi = cp_ci(k, n)
    return f'{k}/{n} = {100*k/n:.1f}% (exact 95% CI {100*lo:.1f}% to {100*hi:.1f}%)'


def two_by_two(a, b):
    """rows = AFB (neg, pos); cols = culture (neg, pos)."""
    return np.array([[int(((a == i) & (b == j)).sum()) for j in (0, 1)] for i in (0, 1)])


def agreement(t):
    n = t.sum()
    out = dict(n_pairs=int(n))
    if n == 0:
        return out
    po = np.trace(t) / n
    pe = (t.sum(axis=0) * t.sum(axis=1)).sum() / n ** 2
    out['percent_agreement'] = po
    b, c = t[0, 1], t[1, 0]
    out['discordant_afbNeg_cultPos'] = int(b)
    out['discordant_afbPos_cultNeg'] = int(c)
    out['mcnemar_exact_p'] = 1.0 if b + c == 0 else \
        st.binomtest(int(min(b, c)), int(b + c), 0.5).pvalue
    if pe < 1:
        kappa = (po - pe) / (1 - pe)
        se = np.sqrt(po * (1 - po) / (n * (1 - pe) ** 2))
        out['cohen_kappa'] = kappa
        out['kappa_ci_low'] = kappa - 1.96 * se
        out['kappa_ci_high'] = kappa + 1.96 * se
    else:
        out['kappa_note'] = 'not estimable (no variation in one or both tests)'
    return out


def agree_lines(r, indent='  '):
    if not r['n_pairs']:
        return [indent + 'no paired patients']
    L = [f"{indent}% agreement {100*r['percent_agreement']:.1f}; AFB neg/culture pos={r['discordant_afbNeg_cultPos']}; "
         f"AFB pos/culture neg={r['discordant_afbPos_cultNeg']}; exact McNemar p={r['mcnemar_exact_p']:.3g}"]
    if 'cohen_kappa' in r:
        L.append(f"{indent}Cohen kappa {r['cohen_kappa']:.3f} (95% CI {r['kappa_ci_low']:.3f} to "
                 f"{r['kappa_ci_high']:.3f}, normal approximation)")
    else:
        L.append(indent + 'Cohen kappa: ' + r['kappa_note'])
    return L


def heat(ax, t, title):
    ax.imshow(t, cmap='Blues', vmin=0, vmax=max(1, t.max()))
    for i in range(2):
        for j in range(2):
            ax.text(j, i, t[i, j], ha='center', va='center', fontsize=16,
                    color='white' if t[i, j] > t.max() / 2 else 'black')
    ax.set_xticks([0, 1], ['Culture neg', 'Culture pos']); ax.set_yticks([0, 1], ['AFB neg', 'AFB pos'])
    r = agreement(t)
    s = f"n={r['n_pairs']}"
    if 'cohen_kappa' in r:
        s += f" | kappa {r['cohen_kappa']:.2f} ({r['kappa_ci_low']:.2f} to {r['kappa_ci_high']:.2f})"
    if 'mcnemar_exact_p' in r:
        s += f" | McNemar p={r['mcnemar_exact_p']:.3g}"
    ax.set_title(f'{title}\n{s}', fontsize=10)


# ---------------- main analysis ----------------
def run(src, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df, rep, unclassified = load(src)

    df['confirmed_ntm'] = ((df.culture_criterion == 1) | (df.pcr_positive == 1)).astype(int)
    df['source'] = np.select(
        [(df.culture_criterion == 1) & (df.pcr_positive == 1),
         (df.culture_criterion == 1), (df.pcr_positive == 1)],
        ['Culture + PCR', 'Culture only', 'PCR only'], default='Neither (clinical / other)')
    df['group'] = np.where(df.confirmed_ntm == 1, G_LAB, G_CLIN)

    excl_none = df.none_of_above == 1
    a = df[~excl_none].copy()                      # ALL NTM patients = primary population
    # Culture status for AFB-vs-culture: positive = culture criterion checked; negative = criterion not
    # checked AND a mycobacterial culture was done on a biopsy/excision; otherwise unknown (left out).
    a['culture_res'] = np.select(
        [a.culture_criterion == 1, (a.culture_criterion == 0) & (a.mb_culture_done == 1)],
        [1, 0], default=-1)
    a['culture_res'] = a.culture_res.where(a.culture_res >= 0)
    a['afb_res'] = a.afb_pos.where(a.pathology_read == 1)

    P = a[a.pathology_read == 1]                    # pathology read available
    n, k_afb, k_nec = len(P), int(P.afb_pos.sum()), int(P.nec_gran.sum())
    k_both = int(((P.afb_pos == 1) & (P.nec_gran == 1)).sum())
    k_either = int(((P.afb_pos == 1) | (P.nec_gran == 1)).sum())
    Lb, Cl = P[P.group == G_LAB], P[P.group == G_CLIN]

    flow = [
        ('Patients in export (one row each)', len(df)),
        ('Excluded: "None of the above" inclusion criterion', int(excl_none.sum())),
        ('ALL NTM patients analyzed (culture/PCR NOT required)', len(a)),
        ('  of which lab-confirmed (culture criterion and/or positive PCR)', int((a.group == G_LAB).sum())),
        ('  of which clinical / other (neither)', int((a.group == G_CLIN).sum())),
        ('Had a biopsy or excision (int_type 3 or 4)', int(a.had_biopsy_or_excision.sum())),
        ('  with a node location (biop_loc checked)', int(a.biopsy_with_location.sum())),
        ('  PATHOLOGY READ AVAILABLE (primary population)', n),
        ('    lab-confirmed', len(Lb)),
        ('    clinical / other', len(Cl)),
        ('  biopsy with location but NO biop_pathread fields checked (excluded)',
         int(((a.biopsy_with_location == 1) & (a.pathology_read == 0)).sum())),
        ('No biopsy/excision with node location = no pathology report (excluded)',
         int((a.biopsy_with_location == 0).sum())),
    ]
    pd.DataFrame(flow, columns=['step', 'n']).to_csv(outdir / 'cohort_flow.csv', index=False)

    # ----- primary + secondary, overall and by subgroup -----
    groups = [('All NTM (primary)', P), ('Lab-confirmed (culture and/or PCR)', Lb), ('Clinical / other', Cl)]
    rows = []
    for gname, sub in groups:
        for m, col in [('AFB positive', 'afb_pos'), ('Necrotizing granulomas', 'nec_gran')]:
            nn, kk = len(sub), int(sub[col].sum())
            lo, hi = cp_ci(kk, nn) if nn else (np.nan, np.nan)
            rows.append(dict(group=gname, measure=m, k=kk, n=nn,
                             percent=100 * kk / nn if nn else np.nan, ci_low=100 * lo, ci_high=100 * hi))
    res = pd.DataFrame(rows)
    res.to_csv(outdir / 'afb_and_necrotizing_by_group.csv', index=False)

    # by identification source
    by_src = []
    for s in ['Culture + PCR', 'Culture only', 'PCR only', 'Neither (clinical / other)']:
        sub = P[P.source == s]
        for m, col in [('AFB positive', 'afb_pos'), ('Necrotizing granulomas', 'nec_gran')]:
            if len(sub):
                kk = int(sub[col].sum()); l, h = cp_ci(kk, len(sub))
                by_src.append(dict(source=s, measure=m, n=len(sub), k=kk,
                                   percent=100 * kk / len(sub), ci_low=100 * l, ci_high=100 * h))
    pd.DataFrame(by_src).to_csv(outdir / 'afb_by_identification_source.csv', index=False)

    def fisher(col):
        if not (len(Lb) and len(Cl)):
            return np.nan
        return st.fisher_exact([[int(Lb[col].sum()), int((1 - Lb[col]).sum())],
                                [int(Cl[col].sum()), int((1 - Cl[col]).sum())]])[1]
    p_afb, p_nec = fisher('afb_pos'), fisher('nec_gran')

    # ----- AFB vs culture (McNemar) -----
    cmp_rows = []
    for label, sub in [('All NTM with pathology read', P), ('Lab-confirmed with pathology read', Lb),
                       ('Clinical / other with pathology read', Cl)]:
        pair = sub[sub.afb_res.notna() & sub.culture_res.notna()]
        r = agreement(two_by_two(pair.afb_res, pair.culture_res))
        r['population'] = label
        cmp_rows.append(r)
    pd.DataFrame(cmp_rows).to_csv(outdir / 'afb_vs_culture.csv', index=False)

    rep[rep.pcr_class.notna()][['record_id', 'biop_pcr_results', 'pcr_class']].to_csv(
        outdir / 'pcr_text_classification_audit.csv', index=False)
    a.to_csv(outdir / 'analysis_dataset.csv', index=False)

    # ----- figures -----
    # Fig 0: cohort flow
    fl = flow[2:]
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(range(len(fl)), [v for _, v in fl], color='#2b6cb0')
    for i, (_, v) in enumerate(fl):
        ax.text(v, i, f' {v}', va='center')
    ax.set_yticks(range(len(fl)), [s.strip()[:72] for s, _ in fl], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel('Patients'); ax.set_title('Cohort flow: all NTM patients to pathology read')
    fig.tight_layout(); fig.savefig(outdir / 'fig0_cohort_flow.png', dpi=150); plt.close(fig)

    # Fig 1: AFB + necrotizing, overall and by subgroup
    fig, ax = plt.subplots(figsize=(9, 5.2))
    x = np.arange(3); w = 0.38
    for off, m, colr, lab in [(-w / 2, 'AFB positive', '#2b6cb0', 'AFB +'),
                              (w / 2, 'Necrotizing granulomas', '#c05621', 'Necrotizing granulomas')]:
        d = res[res.measure == m].reset_index(drop=True)
        y = d.percent.fillna(0).values
        ax.bar(x + off, y, w, color=colr, label=lab)
        ax.errorbar(x + off, y, yerr=[y - d.ci_low.fillna(0).values, d.ci_high.fillna(0).values - y],
                    fmt='none', color='black', capsize=5)
        for xi, yy, hi_, kk, nn in zip(x + off, y, d.ci_high.fillna(0).values, d.k, d.n):
            ax.text(xi, min(hi_ + 2, 99), f'{kk}/{nn}', ha='center', fontsize=8)
    ax.set_xticks(x, ['All NTM\n(primary)', 'Lab-confirmed\n(culture and/or PCR)', 'Clinical / other'])
    ax.set_ylim(0, 125); ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel('% of patients with a pathology read'); ax.legend(loc='upper center', ncol=2)
    t = f'Pathology findings among NTM patients with a pathology read (n={n}; exact 95% CI)'
    if not np.isnan(p_afb):
        t += f'\nLab vs clinical Fisher p: AFB {p_afb:.3g}; necrotizing {p_nec:.3g}'
    ax.set_title(t, fontsize=10)
    fig.tight_layout(); fig.savefig(outdir / 'fig1_afb_and_necrotizing.png', dpi=150); plt.close(fig)

    # Fig 2: AFB by identification source
    order = ['Culture + PCR', 'Culture only', 'PCR only', 'Neither (clinical / other)']
    dist = (P.assign(AFB=lambda x: x.afb_pos.map({1: 'AFB positive', 0: 'AFB not reported'}))
            .groupby(['source', 'AFB']).size().unstack(fill_value=0)
            .reindex(index=order, columns=['AFB not reported', 'AFB positive'], fill_value=0))
    fig, ax = plt.subplots(figsize=(9, 4.2))
    left = np.zeros(len(dist))
    for col, colr in [('AFB not reported', '#a0aec0'), ('AFB positive', '#c05621')]:
        bars = ax.barh(dist.index, dist[col].values, left=left, color=colr, label=col)
        for rect, v, l in zip(bars, dist[col].values, left):
            if v > 0:
                ax.text(l + v / 2, rect.get_y() + rect.get_height() / 2, str(v), ha='center', va='center')
        left += dist[col].values
    ax.invert_yaxis(); ax.set_xlabel('NTM patients with pathology read')
    ax.set_title('AFB stain result by how the NTM patient was identified'); ax.legend(loc='lower right')
    fig.tight_layout(); fig.savefig(outdir / 'fig2_afb_by_identification_source.png', dpi=150); plt.close(fig)

    # Fig 3: AFB vs culture
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, (label, sub) in zip(axes, [('All NTM with pathology', P), ('Lab-confirmed', Lb), ('Clinical / other', Cl)]):
        pair = sub[sub.afb_res.notna() & sub.culture_res.notna()]
        heat(ax, two_by_two(pair.afb_res, pair.culture_res), label)
    fig.suptitle('AFB stain (pathology) vs mycobacterial culture (patients with known culture status)')
    fig.tight_layout(); fig.savefig(outdir / 'fig3_afb_vs_culture.png', dpi=150); plt.close(fig)

    # ----- summary text -----
    g = lambda name, m: res[(res.group == name) & (res.measure == m)].iloc[0]
    lines = ['Q5. Does acid-fast bacillus (AFB) staining accurately diagnose NTM? (ALL NTM patients)', '=' * 70, '',
             'DEFINITIONS',
             '- Population = ALL patients except those who checked "None of the above" (inclusion_criteria___10).',
             '  A positive culture or PCR is NOT required. Lab-confirmed (culture criterion inclusion_criteria___1 and/or a positive',
             '  NTM result in the biop_pcr_results free text) vs clinical/other (neither) is shown as a subgroup only.',
             '- Pathology read available = an intervention instance with int_type 3 or 4, a biop_loc___* box checked, and at least',
             '  one biop_pathread_*___* box checked. Patients are counted once (any qualifying instance).',
             '- AFB+ = any biop_pathread_*___4 checked. Necrotizing granulomas = any biop_pathread_*___1 checked.',
             '  An unchecked AFB box means AFB was not reported positive; it does not prove a negative stain.',
             '- Culture positive = culture criterion checked. Culture negative = culture criterion not checked AND a mycobacterial',
             '  culture was performed (biop_mbculture = 1). Other patients have unknown culture status and are left out of AFB-vs-culture.',
             '  CAUTION: clinical/other patients have no positive culture by definition, so every culture-known patient in that',
             '  subgroup is culture-negative and the AFB-vs-culture result there (and pooled across all NTM) is built in. Rely on',
             '  the lab-confirmed row for an interpretable AFB-vs-culture comparison.',
             '- Because the population includes patients with no lab confirmation, the overall AFB figure is "percent AFB positive",',
             '  not true sensitivity. Sensitivity in the strict sense applies to the lab-confirmed subgroup only.', '',
             'COHORT FLOW']
    lines += [f'  {s}: {v}' for s, v in flow]
    r_ = g('All NTM (primary)', 'AFB positive')
    lines += ['', 'PRIMARY: PERCENT OF ALL NTM PATIENTS WITH A PATHOLOGY READ WHOSE PATHOLOGY WAS AFB POSITIVE',
              f'  {pct_str(k_afb, n)}']
    lines += ['', 'SECONDARY: NECROTIZING GRANULOMAS',
              f'  {pct_str(k_nec, n)}',
              f'  AFB and necrotizing granulomas together: {k_both}; AFB and/or necrotizing: {pct_str(k_either, n)}']
    lines += ['', 'BY SUBGROUP']
    for gname, _ in groups[1:]:
        a_, n_ = g(gname, 'AFB positive'), g(gname, 'Necrotizing granulomas')
        lines.append(f'  {gname}: AFB+ {pct_str(int(a_.k), int(a_.n))}')
        lines.append(f'  {" " * len(gname)}  Necrotizing granulomas {pct_str(int(n_.k), int(n_.n))}')
    if not np.isnan(p_afb):
        lines.append(f'  Lab-confirmed vs clinical/other (Fisher exact): AFB p={p_afb:.3g}; necrotizing granulomas p={p_nec:.3g}')
    lines += ['', 'BY HOW THE PATIENT WAS IDENTIFIED (AFB+)']
    for r in by_src:
        if r['measure'] == 'AFB positive':
            lines.append(f"  {r['source']}: {r['k']}/{r['n']} = {r['percent']:.1f}% (95% CI {r['ci_low']:.1f}% to {r['ci_high']:.1f}%)")
    lines += ['', 'AFB STAIN vs CULTURE (exact McNemar test)']
    for r in cmp_rows:
        lines.append(f"  {r['population']}: n={r['n_pairs']}")
        lines += agree_lines(r, '    ')
    lines += ['', 'No proven non-NTM controls: specificity, PPV and NPV are not estimated.']
    if len(unclassified):
        lines += ['', 'PCR TEXT NOT CLASSIFIED (review these; affects only the lab-confirmed/clinical split):']
        lines += [f"  {r.record_id}: {r.biop_pcr_results}" for r in unclassified.itertuples()]
    lines += ['', 'Exploratory/descriptive. Only patients with a biopsy/excision and a pathology read are included, so results do not',
              'apply to patients managed without tissue. Clinical/other patients have no lab confirmation; some may not be true NTM.']
    (outdir / 'summary.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))
    print(f'\nAll results and charts written to: {outdir.resolve()}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('csv', type=Path, nargs='?')
    ap.add_argument('--out-dir', type=Path)
    a = ap.parse_args()
    if a.csv:
        src = a.csv.expanduser()
    else:
        here = Path(__file__).resolve().parent
        found = sorted(p for p in here.glob('IncidenceGeographicD_DATA_*.csv') if 'LABELS' not in p.name)
        src = found[-1] if found else None
        if src is None:
            ap.error('CSV not found. Put it next to this script or pass its full path in quotes.')
    if not src.is_file():
        ap.error(f'File not found: {src}')
    run(src, a.out_dir or src.parent / OUT_NAME)


if __name__ == '__main__':
    main()
