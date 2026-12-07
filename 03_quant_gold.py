#!/usr/bin/env python3
"""Question 3: Does QuantiFERON-TB Gold accurately diagnose NTM?

Reads the RAW-coded REDCap CSV export (never modifies it) and writes everything
to a folder named 03_quant_gold next to the CSV.

Confirmed NTM = inclusion_criteria___1 = 1 (positive NTM culture criterion)
                OR any positive NTM result in biop_pcr_results (free text,
                any repeating intervention instance).

Run (no arguments, if the CSV is in the same folder as this script):
    python 03_quant_gold.py
Or with a path:
    python 03_quant_gold.py "C:\\path\\to\\IncidenceGeographicD_DATA_2026-12-06_1834.csv"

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

OUT_NAME = '03_quant_gold'
POS, NEG = 1, 0          # quant_gold / ppd codes; 9 = not obtained
NOT_OBTAINED = 9
NEEDED = ['record_id', 'redcap_repeat_instrument', 'inclusion_criteria___1',
          'inclusion_criteria___10', 'ppd', 'quant_gold', 'biop_pcr_results']

# ---------------- PCR free-text classification ----------------
NEG_START = re.compile(r'^\s*(no\b|negative)', re.I)
NOT_REPORTED = re.compile(r'not reported', re.I)
NTM_WORDS = re.compile(r'mycobacter|\bmac\b|avium|intracellulare|haemophilum|'
                       r'hemaphilium|chelonae|abscessus|fortuitum|szulgai|'
                       r'atypical', re.I)


def classify_pcr(txt):
    """Return 'positive', 'negative', 'unclassified', or NA for one free-text PCR entry."""
    if pd.isna(txt) or not str(txt).strip():
        return pd.NA
    t = str(txt).strip()
    if NOT_REPORTED.search(t):
        return pd.NA            # 'Not reported' = no result, not a negative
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
    if missing:
        raise SystemExit('Missing columns (this script needs the RAW-coded export, '
                         'not the labels export): ' + ', '.join(missing))
    raw = raw.map(lambda x: x.strip() if isinstance(x, str) and x.strip() else
                  (pd.NA if (isinstance(x, str) or pd.isna(x)) else x))

    base = raw[raw['redcap_repeat_instrument'].isna()].copy()   # one row per patient
    if base['record_id'].duplicated().any():
        raise SystemExit('Duplicate patient rows. Nothing written.')

    # PCR text lives in repeating intervention instances
    rep = raw[raw['redcap_repeat_instrument'].notna()].copy()
    rep['pcr_class'] = rep['biop_pcr_results'].map(classify_pcr)
    pcr_pos = rep.loc[rep['pcr_class'] == 'positive'].groupby('record_id').size()
    pcr_any = rep.loc[rep['pcr_class'].notna()].groupby('record_id').size()
    unclassified = rep.loc[rep['pcr_class'] == 'unclassified',
                           ['record_id', 'biop_pcr_results']]

    df = pd.DataFrame({
        'record_id': base['record_id'].values,
        'culture_criterion': pd.to_numeric(base['inclusion_criteria___1']).values,
        'none_of_above': pd.to_numeric(base['inclusion_criteria___10']).values,
        'ppd': pd.to_numeric(base['ppd']).values,
        'quant_gold': pd.to_numeric(base['quant_gold']).values,
    })
    df['pcr_positive'] = df['record_id'].isin(pcr_pos.index).astype(int)
    df['pcr_text_present'] = df['record_id'].isin(pcr_any.index).astype(int)
    return df, rep, unclassified


# ---------------- stats helpers ----------------
def cp_ci(k, n):
    z = st.binomtest(int(k), int(n)).proportion_ci(method='exact')   # Clopper-Pearson
    return z.low, z.high


def two_by_two(a, b, labels=(NEG, POS)):
    """rows = first test (QFT), cols = second test (PPD); order: negative, positive."""
    return np.array([[int(((a == i) & (b == j)).sum()) for j in labels] for i in labels])


def agreement(t):
    """t rows = QuantiFERON (neg, pos), cols = PPD (neg, pos)."""
    n = t.sum()
    out = dict(n_pairs=int(n))
    if n == 0:
        return out
    po = np.trace(t) / n
    pe = (t.sum(axis=0) * t.sum(axis=1)).sum() / n ** 2
    out['percent_agreement'] = po
    b, c = t[0, 1], t[1, 0]      # discordant cells
    out['discordant_qftNeg_ppdPos'] = int(b)
    out['discordant_qftPos_ppdNeg'] = int(c)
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


# ---------------- main analysis ----------------
def run(src, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    df, rep, unclassified = load(src)

    # ----- definitions -----
    df['confirmed_ntm'] = ((df.culture_criterion == 1) | (df.pcr_positive == 1)).astype(int)
    df['source'] = np.select(
        [(df.culture_criterion == 1) & (df.pcr_positive == 1),
         (df.culture_criterion == 1), (df.pcr_positive == 1)],
        ['Culture + PCR', 'Culture only', 'PCR only'], default='Neither')

    # ----- cohort flow -----
    excl_none = df.none_of_above == 1
    a = df[~excl_none].copy()                                  # analyzed set
    a['ppd_result'] = a.ppd.where(a.ppd.isin([NEG, POS]))      # 9 / blank -> NaN
    a['qg_result'] = a.quant_gold.where(a.quant_gold.isin([NEG, POS]))
    confirmed = a.confirmed_ntm == 1
    flow = [
        ('Patients in export (one row each)', len(df)),
        ('Excluded: "None of the above" inclusion criterion', int(excl_none.sum())),
        ('Patients analyzed', len(a)),
        ('  Confirmed NTM (culture criterion OR positive PCR)', int(confirmed.sum())),
        ('  Culture criterion only', int((a.source == 'Culture only').sum())),
        ('  PCR only (culture criterion not checked)', int((a.source == 'PCR only').sum())),
        ('  Culture + PCR', int((a.source == 'Culture + PCR').sum())),
        ('  Confirmed NTM with QuantiFERON positive/negative', int((confirmed & a.qg_result.notna()).sum())),
        ('  Confirmed NTM with QuantiFERON not obtained / blank', int((confirmed & a.qg_result.isna()).sum())),
    ]
    pd.DataFrame(flow, columns=['step', 'n']).to_csv(outdir / 'cohort_flow.csv', index=False)

    # ----- sensitivity -----
    c = a[confirmed & a.qg_result.notna()]
    n, k = len(c), int((c.qg_result == POS).sum())
    if n == 0:
        raise SystemExit('No confirmed NTM patients with a QuantiFERON result.')
    lo, hi = cp_ci(k, n)
    sens_by_source = []
    for s in ['Culture only', 'PCR only', 'Culture + PCR']:
        sub = c[c.source == s]
        if len(sub):
            l, h = cp_ci((sub.qg_result == POS).sum(), len(sub))
            sens_by_source.append(dict(source=s, n=len(sub), qft_pos=int((sub.qg_result == POS).sum()),
                                       sensitivity=(sub.qg_result == POS).mean(), ci_low=l, ci_high=h))
    pd.DataFrame(sens_by_source).to_csv(outdir / 'sensitivity_by_confirmation_source.csv', index=False)

    # ----- specificity / PPV / NPV (non-confirmed comparison group) -----
    ctrl = a[(~confirmed) & a.qg_result.notna()]
    if len(ctrl):
        tn = int((ctrl.qg_result == NEG).sum()); fp = int((ctrl.qg_result == POS).sum())
        tp, fn = k, n - k
        sp = tn / (tn + fp)
        spl, sph = cp_ci(tn, tn + fp)
        ppv = tp / (tp + fp) if tp + fp else np.nan
        npv = tn / (tn + fn) if tn + fn else np.nan
        notes = [f'TP={tp} FN={fn} FP={fp} TN={tn}; specificity {100*sp:.1f}% '
                 f'(exact 95% CI {100*spl:.1f}% to {100*sph:.1f}%); PPV {100*ppv:.1f}%; NPV {100*npv:.1f}%.',
                 'CAUTION: this comparison group = patients NOT culture/PCR-confirmed. They met other '
                 'inclusion criteria, so they are not proven NTM-negative. Treat as exploratory.']
        pd.DataFrame([dict(TP=tp, FN=fn, FP=fp, TN=tn, specificity=sp, spec_ci_low=spl,
                           spec_ci_high=sph, PPV=ppv, NPV=npv)]).to_csv(outdir / 'specificity_ppv_npv.csv', index=False)
    else:
        sp = spl = sph = np.nan
        notes = ['No non-confirmed patients with a QuantiFERON result: specificity, PPV and NPV not estimable.']

    # ----- QuantiFERON vs PPD -----
    rows = []
    for label, sub in [('All analyzed patients', a), ('Confirmed NTM only', a[confirmed])]:
        pair = sub[sub.qg_result.notna() & sub.ppd_result.notna()]
        r = agreement(two_by_two(pair.qg_result, pair.ppd_result))
        r['population'] = label
        rows.append(r)
    pd.DataFrame(rows).to_csv(outdir / 'quantiferon_vs_ppd.csv', index=False)

    # PCR classification audit
    audit = rep[rep.pcr_class.notna()][['record_id', 'biop_pcr_results', 'pcr_class']]
    audit.to_csv(outdir / 'pcr_text_classification_audit.csv', index=False)
    a.to_csv(outdir / 'analysis_dataset.csv', index=False)

    # ----- figures -----
    # Fig 1: sensitivity
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    p = k / n
    ax.bar(['QuantiFERON positive'], [100 * p], color='#2b6cb0', width=0.4)
    ax.errorbar([0], [100 * p], yerr=[[100 * (p - lo)], [100 * (hi - p)]], color='black', capsize=8)
    ax.set_ylim(0, 100); ax.set_ylabel('% of confirmed NTM')
    ax.set_title(f'QuantiFERON sensitivity: {k}/{n} = {100*p:.1f}%\n(exact 95% CI {100*lo:.1f}-{100*hi:.1f}%)')
    ax.set_xlim(-0.8, 0.8)
    fig.tight_layout(); fig.savefig(outdir / 'fig1_quantiferon_sensitivity.png', dpi=150); plt.close(fig)

    # Fig 2: QuantiFERON result by confirmation source
    order = ['Culture + PCR', 'Culture only', 'PCR only', 'Neither']
    dist = (a[a.qg_result.notna()].assign(QFT=lambda x: x.qg_result.map({POS: 'positive', NEG: 'negative'}))
            .groupby(['source', 'QFT']).size().unstack(fill_value=0)
            .reindex(index=order, columns=['negative', 'positive'], fill_value=0))
    fig, ax = plt.subplots(figsize=(8, 4))
    left = np.zeros(len(dist))
    for col, colr in [('negative', '#a0aec0'), ('positive', '#c05621')]:
        bars = ax.barh(dist.index, dist[col].values, left=left, color=colr, label=col)
        for rect, v, l in zip(bars, dist[col].values, left):
            if v > 0:
                ax.text(l + v / 2, rect.get_y() + rect.get_height() / 2, str(v),
                        ha='center', va='center', fontsize=10)
        left += dist[col].values
    ax.invert_yaxis()
    ax.set_xlabel('Patients with QuantiFERON result'); ax.set_title('QuantiFERON result by NTM confirmation source')
    ax.legend(title='QuantiFERON', loc='lower right')
    fig.tight_layout(); fig.savefig(outdir / 'fig2_quantiferon_result_by_confirmation_source.png', dpi=150); plt.close(fig)

    # Fig 3: QuantiFERON vs PPD heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (label, sub) in zip(axes, [('All analyzed patients', a), ('Confirmed NTM only', a[confirmed])]):
        pair = sub[sub.qg_result.notna() & sub.ppd_result.notna()]
        t = two_by_two(pair.qg_result, pair.ppd_result)
        ax.imshow(t, cmap='Blues', vmin=0, vmax=max(1, t.max()))
        for i in range(2):
            for j in range(2):
                ax.text(j, i, t[i, j], ha='center', va='center', fontsize=16,
                        color='white' if t[i, j] > t.max() / 2 else 'black')
        ax.set_xticks([0, 1], ['PPD neg', 'PPD pos']); ax.set_yticks([0, 1], ['QFT neg', 'QFT pos'])
        r = agreement(t)
        sub_t = f"n={r['n_pairs']}"
        if 'cohen_kappa' in r:
            sub_t += f" | kappa {r['cohen_kappa']:.2f} ({r['kappa_ci_low']:.2f} to {r['kappa_ci_high']:.2f})"
        if 'mcnemar_exact_p' in r:
            sub_t += f" | McNemar p={r['mcnemar_exact_p']:.3g}"
        ax.set_title(f'{label}\n{sub_t}', fontsize=10)
    fig.suptitle('QuantiFERON Gold vs PPD (paired positive/negative results only)')
    fig.tight_layout(); fig.savefig(outdir / 'fig3_quantiferon_vs_ppd.png', dpi=150); plt.close(fig)

    # ----- summary text -----
    lines = ['Q3. Does QuantiFERON-TB Gold accurately diagnose NTM?', '=' * 50, '',
             'DEFINITIONS',
             '- Confirmed NTM = "Positive NTM Culture" inclusion criterion checked (inclusion_criteria___1)',
             '  OR at least one positive NTM result in the biop_pcr_results free text (any intervention instance).',
             '- PCR text counted positive if it names an NTM / mycobacterium / MAC / avium / intracellulare /',
             '  haemophilum / chelonae / abscessus; counted negative if it starts with No / Negative; "Not reported" is treated as no result.',
             '  Every classification is listed in pcr_text_classification_audit.csv.',
             '- Excluded: "None of the above" inclusion criterion checked (inclusion_criteria___10).',
             '- QuantiFERON "not obtained" (9) and blank are excluded from sensitivity; they are not treated as negative.', '',
             'COHORT FLOW']
    lines += [f'  {s}: {v}' for s, v in flow]
    lines += ['', 'SENSITIVITY',
              f'  {k}/{n} = {100*k/n:.1f}% (exact 95% CI {100*lo:.1f}% to {100*hi:.1f}%)']
    for r in sens_by_source:
        lines.append(f"  {r['source']}: {r['qft_pos']}/{r['n']} = {100*r['sensitivity']:.1f}% "
                     f"(95% CI {100*r['ci_low']:.1f}% to {100*r['ci_high']:.1f}%)")
    lines += ['', 'SPECIFICITY / PPV / NPV'] + ['  ' + s for s in notes] + ['', 'QUANTIFERON GOLD vs PPD']
    for r in rows:
        lines.append(f"  {r['population']}: n={r['n_pairs']}")
        if r['n_pairs']:
            lines.append(f"    % agreement {100*r['percent_agreement']:.1f}; QFT neg/PPD pos={r['discordant_qftNeg_ppdPos']}; "
                         f"QFT pos/PPD neg={r['discordant_qftPos_ppdNeg']}; exact McNemar p={r['mcnemar_exact_p']:.3g}")
            if 'cohen_kappa' in r:
                lines.append(f"    Cohen kappa {r['cohen_kappa']:.3f} (95% CI {r['kappa_ci_low']:.3f} to "
                             f"{r['kappa_ci_high']:.3f}, normal approximation)")
            else:
                lines.append('    Cohen kappa: ' + r['kappa_note'])
    if len(unclassified):
        lines += ['', 'PCR TEXT NOT CLASSIFIED (review these):']
        lines += [f"  {r.record_id}: {r.biop_pcr_results}" for r in unclassified.itertuples()]
    lines += ['', 'Exploratory/descriptive. Small paired counts: interpret kappa and McNemar cautiously.']
    (outdir / 'summary.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))

    run_all_ntm(a, outdir)     # ADD-ON: all NTM incl. clinically diagnosed
    print(f'\nAll results and charts written to: {outdir.resolve()}')


# =====================================================================
# ADD-ON: ALL NTM infections, including clinically diagnosed patients
# =====================================================================
ALL_FIG = 'ALL_NTM_incl_clinical_diagnoses_quantiferon_figure.png'


def run_all_ntm(a, outdir):
    """All NTM patients = everyone analyzed (not 'None of the above').
    Split into: lab-confirmed (culture criterion and/or positive PCR) vs
    clinical/other (neither culture nor PCR). No non-NTM controls exist here,
    so only QuantiFERON positivity (sensitivity-type) is estimated."""
    a = a.copy()
    a['group'] = np.where(a.confirmed_ntm == 1, 'Lab-confirmed\n(culture and/or PCR)',
                          'Clinical / other\n(no culture, no PCR)')
    G_LAB = 'Lab-confirmed\n(culture and/or PCR)'
    G_CLIN = 'Clinical / other\n(no culture, no PCR)'
    a['qft_status'] = np.select(
        [a.quant_gold == POS, a.quant_gold == NEG, a.quant_gold == NOT_OBTAINED],
        ['positive', 'negative', 'not obtained'], default='blank')

    def pos_stats(sub):
        v = sub[sub.qg_result.notna()]
        n, k = len(v), int((v.qg_result == POS).sum())
        if n == 0:
            return dict(n_total=len(sub), n_qft=0, k_pos=0, pct=np.nan, lo=np.nan, hi=np.nan)
        lo, hi = cp_ci(k, n)
        return dict(n_total=len(sub), n_qft=n, k_pos=k, pct=k / n, lo=lo, hi=hi)

    res = {'All NTM (incl. clinical)': pos_stats(a),
           'Lab-confirmed (culture and/or PCR)': pos_stats(a[a.group == G_LAB]),
           'Clinical / other (no culture, no PCR)': pos_stats(a[a.group == G_CLIN])}
    tab = pd.DataFrame(res).T
    tab.to_csv(outdir / 'all_ntm_quantiferon_positivity.csv')

    # lab-confirmed vs clinical: Fisher exact on QFT positive/negative
    L = a[(a.group == G_LAB) & a.qg_result.notna()]
    C = a[(a.group == G_CLIN) & a.qg_result.notna()]
    f2 = [[int((L.qg_result == POS).sum()), int((L.qg_result == NEG).sum())],
          [int((C.qg_result == POS).sum()), int((C.qg_result == NEG).sum())]]
    fisher_p = st.fisher_exact(f2)[1] if (len(L) and len(C)) else np.nan

    # QuantiFERON vs PPD in all NTM
    pair = a[a.qg_result.notna() & a.ppd_result.notna()]
    t_all = two_by_two(pair.qg_result, pair.ppd_result)
    r_all = agreement(t_all)
    pd.DataFrame([r_all]).to_csv(outdir / 'all_ntm_quantiferon_vs_ppd.csv', index=False)

    # ---------------- ONE combined figure ----------------
    fig = plt.figure(figsize=(15, 12.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 0.38], hspace=0.7, wspace=0.28)
    fig.suptitle('ALL NTM infections - QuantiFERON Gold - INCLUDES clinically diagnosed patients\n'
                 '(not limited to culture- or PCR-confirmed cases)', fontsize=16, fontweight='bold', color='#9c2b2b')

    # A: composition
    ax = fig.add_subplot(gs[0, 0])
    order = ['Culture + PCR', 'Culture only', 'PCR only', 'Neither']
    names = ['Culture + PCR', 'Culture only', 'PCR only', 'Clinical / other\n(neither)']
    cnt = [int((a.source == o).sum()) for o in order]
    cols = ['#2b6cb0', '#4299e1', '#63b3ed', '#c05621']
    bars = ax.bar(names, cnt, color=cols)
    for b_, v in zip(bars, cnt):
        ax.text(b_.get_x() + b_.get_width() / 2, v, str(v), ha='center', va='bottom', fontsize=11)
    ax.set_ylabel('Patients'); ax.set_title(f'A. How each NTM patient was identified (n={len(a)})', fontsize=11)
    ax.tick_params(axis='x', labelsize=9)

    # B: QuantiFERON positivity with CI
    ax = fig.add_subplot(gs[0, 1])
    labs = ['All NTM\n(incl. clinical)', 'Lab-confirmed', 'Clinical / other']
    vals = list(res.values())
    ypos = [100 * v['pct'] if v['n_qft'] else 0 for v in vals]
    lo_e = [100 * (v['pct'] - v['lo']) if v['n_qft'] else 0 for v in vals]
    hi_e = [100 * (v['hi'] - v['pct']) if v['n_qft'] else 0 for v in vals]
    ax.bar(labs, ypos, color=['#553c9a', '#2b6cb0', '#c05621'], width=0.55)
    ax.errorbar(range(3), ypos, yerr=[lo_e, hi_e], fmt='none', color='black', capsize=7)
    for i, v in enumerate(vals):
        ax.text(i, min(ypos[i] + hi_e[i] + 2, 97), f"{v['k_pos']}/{v['n_qft']}", ha='center', fontsize=10)
    ax.set_ylim(0, 105); ax.set_ylabel('% QuantiFERON positive (of pos/neg)')
    ttl = 'B. QuantiFERON positivity (exact 95% CI)'
    if not np.isnan(fisher_p):
        ttl += f'\nLab-confirmed vs clinical: Fisher p={fisher_p:.3g}'
    ax.set_title(ttl, fontsize=11)

    # C: QuantiFERON status counts by group
    ax = fig.add_subplot(gs[1, 0])
    cats = ['positive', 'negative', 'not obtained', 'blank']
    ccol = ['#c05621', '#a0aec0', '#e2e8f0', '#f7fafc']
    grp = [('All NTM', a), ('Lab-confirmed', a[a.group == G_LAB]), ('Clinical / other', a[a.group == G_CLIN])]
    left = np.zeros(3)
    for cat, cc in zip(cats, ccol):
        v = np.array([int((g.qft_status == cat).sum()) for _, g in grp])
        br = ax.barh([n_ for n_, _ in grp], v, left=left, color=cc, edgecolor='#718096', label=cat)
        for r_, vv, l_ in zip(br, v, left):
            if vv > 0:
                ax.text(l_ + vv / 2, r_.get_y() + r_.get_height() / 2, str(vv), ha='center', va='center', fontsize=9)
        left += v
    ax.invert_yaxis(); ax.set_xlabel('Patients')
    ax.set_title('C. QuantiFERON result status (not obtained / blank are NOT counted as negative)', fontsize=11)
    ax.legend(title='QuantiFERON', loc='upper center', bbox_to_anchor=(0.5, -0.18), ncol=4, fontsize=8)

    # D: QuantiFERON vs PPD, all NTM
    ax = fig.add_subplot(gs[1, 1])
    ax.imshow(t_all, cmap='Blues', vmin=0, vmax=max(1, t_all.max()), aspect='equal')
    for i in range(2):
        for j in range(2):
            ax.text(j, i, t_all[i, j], ha='center', va='center', fontsize=18,
                    color='white' if t_all[i, j] > t_all.max() / 2 else 'black')
    ax.set_xticks([0, 1], ['PPD neg', 'PPD pos']); ax.set_yticks([0, 1], ['QFT neg', 'QFT pos'])
    sub_t = f"n={r_all['n_pairs']}"
    if 'cohen_kappa' in r_all:
        sub_t += f" | kappa {r_all['cohen_kappa']:.2f} ({r_all['kappa_ci_low']:.2f} to {r_all['kappa_ci_high']:.2f})"
    if 'mcnemar_exact_p' in r_all:
        sub_t += f" | McNemar p={r_all['mcnemar_exact_p']:.3g}"
    ax.set_title('D. QuantiFERON vs PPD, all NTM (paired pos/neg only)\n' + sub_t, fontsize=10)

    # Explanation box
    ax = fig.add_subplot(gs[2, :]); ax.axis('off')
    expl = ('WHAT THIS FIGURE SHOWS: Every panel includes ALL NTM patients, i.e. patients with a culture- or PCR-confirmed '
            'infection PLUS patients diagnosed clinically or by another route (no positive culture criterion and no positive PCR). '
            'Only patients who checked "None of the above" are excluded.\n'
            'The separate figures fig1-fig3 are different: they restrict "confirmed NTM" to culture and/or PCR.\n'
            'LIMITS: QuantiFERON "not obtained" and blank are excluded from the positivity percentages. There are no proven non-NTM controls '
            'in this analysis, so only QuantiFERON positivity (sensitivity-type) is estimated, not specificity, PPV or NPV. '
            'Clinical/other patients have no lab confirmation, so some may not be true NTM; compare panel B groups with caution.')
    ax.text(0.0, 1.0, expl, ha='left', va='top', fontsize=10, wrap=True,
            bbox=dict(boxstyle='round', facecolor='#fff5f5', edgecolor='#9c2b2b'))
    fig.savefig(outdir / ALL_FIG, dpi=150, bbox_inches='tight')
    plt.close(fig)

    # ---------------- summary text ----------------
    lines = ['', '=' * 60, 'ALL NTM INFECTIONS (INCLUDING CLINICALLY DIAGNOSED) - QUANTIFERON', '=' * 60,
             'Definition: all analyzed patients (everyone except "None of the above").',
             '  Lab-confirmed = culture criterion and/or positive PCR; Clinical/other = neither.',
             f'  n = {len(a)} (lab-confirmed {int((a.group == G_LAB).sum())}; '
             f'clinical/other {int((a.group == G_CLIN).sum())})', '', 'QUANTIFERON POSITIVITY']
    for name, v in res.items():
        if v['n_qft']:
            lines.append(f"  {name}: {v['k_pos']}/{v['n_qft']} = {100*v['pct']:.1f}% "
                         f"(exact 95% CI {100*v['lo']:.1f}% to {100*v['hi']:.1f}%); QuantiFERON pos/neg available for {v['n_qft']} of {v['n_total']}")
        else:
            lines.append(f"  {name}: no QuantiFERON pos/neg results")
    if not np.isnan(fisher_p):
        lines.append(f'  Lab-confirmed vs clinical/other QuantiFERON positivity: Fisher exact p={fisher_p:.3g}')
    lines += ['', 'QUANTIFERON vs PPD (all NTM)', f"  n={r_all['n_pairs']}"]
    if r_all['n_pairs']:
        lines.append(f"  % agreement {100*r_all['percent_agreement']:.1f}; QFT neg/PPD pos={r_all['discordant_qftNeg_ppdPos']}; "
                     f"QFT pos/PPD neg={r_all['discordant_qftPos_ppdNeg']}; exact McNemar p={r_all['mcnemar_exact_p']:.3g}")
        if 'cohen_kappa' in r_all:
            lines.append(f"  Cohen kappa {r_all['cohen_kappa']:.3f} (95% CI {r_all['kappa_ci_low']:.3f} to {r_all['kappa_ci_high']:.3f})")
    lines += ['', 'No non-NTM controls in this analysis: specificity/PPV/NPV are not estimated.',
              f'Figure: {ALL_FIG}']
    txt = '\n'.join(lines)
    (outdir / 'summary_all_ntm.txt').write_text(txt, encoding='utf-8')
    print(txt)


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
