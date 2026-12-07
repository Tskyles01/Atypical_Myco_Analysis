#!/usr/bin/env python3
"""Question 1: Does PPD accurately diagnose NTM?

Reads the labeled REDCap export (never modifies it) and writes everything to a
folder named 02_PPD_diagnosis next to the workbook.

Run:   python 02_ppd_diagnosis.py
   or: python 02_ppd_diagnosis.py "C:\\path\\to\\IncidenceGeographicD_DATA_LABELS_2026-12-02_1502.xlsx"
Needs: pandas, openpyxl, numpy, scipy, matplotlib
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as st
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

FILENAME = 'IncidenceGeographicD_DATA_LABELS_2026-12-02_1502.xlsx'
HEADER_HASH = '9cc4515e6c6fc582a1d398b75630e54de72f92d69d7e9a45ea0fd17bf754cbc3'
OUT_NAME = '02_PPD_diagnosis'

# Zero-based column positions in this exact export (verified by the header hash)
C_ID, C_REP = 0, 1
C_CULT = 39      # Inclusion Criteria (choice=Positive NTM Culture)      -> inclusion_criteria___1
C_NONE = 43      # Inclusion Criteria (choice=None of the above)         -> inclusion_criteria___10
C_QG = 106       # Quant gold
C_PPD = 108      # PPD

POS, NEG, NOTOB = 'positive (+)', 'negative (-)', 'not obtained'


def clean(x):
    if pd.isna(x):
        return pd.NA
    if isinstance(x, str):
        return x.strip() or pd.NA
    return x


def load(path):
    raw = pd.read_excel(path, header=None, engine='openpyxl', dtype=object, keep_default_na=False)
    sig = hashlib.sha256(json.dumps(raw.iloc[0].tolist(), ensure_ascii=False,
                                    separators=(',', ':')).encode()).hexdigest()
    if sig != HEADER_HASH:
        raise SystemExit('Column layout differs from the 2026-12-02 1502 export. Nothing written.')
    data = raw.iloc[1:].apply(lambda s: s.map(clean)).dropna(how='all')
    base = data[data[C_REP].isna()].copy()          # one row per patient (non-repeating forms)
    if base[C_ID].duplicated().any():
        raise SystemExit('Duplicate patient rows. Nothing written.')
    return pd.DataFrame({
        'record_id': base[C_ID].values,
        'culture_criterion': base[C_CULT].values,   # Checked / Unchecked
        'none_of_above': base[C_NONE].values,
        'ppd': base[C_PPD].values,
        'quant_gold': base[C_QG].values,
    })


def cp_ci(k, n):
    z = st.binomtest(int(k), int(n)).proportion_ci(method='exact')   # Clopper-Pearson
    return z.low, z.high


def two_by_two(a, b, labels=(NEG, POS)):
    """rows = a (first test), cols = b (second test); order: negative, positive."""
    return np.array([[int(((a == i) & (b == j)).sum()) for j in labels] for i in labels])


def agreement(t):
    n = t.sum()
    out = dict(n_pairs=int(n))
    if n == 0:
        return out
    po = np.trace(t) / n
    pe = (t.sum(axis=0) * t.sum(axis=1)).sum() / n ** 2
    out['percent_agreement'] = po
    b, c = t[0, 1], t[1, 0]    # discordant cells
    out['discordant_ppdNeg_qgPos'] = int(b)
    out['discordant_ppdPos_qgNeg'] = int(c)
    out['mcnemar_exact_p'] = 1.0 if b + c == 0 else st.binomtest(int(min(b, c)), int(b + c), 0.5).pvalue
    if pe < 1:
        kappa = (po - pe) / (1 - pe)
        se = np.sqrt(po * (1 - po) / (n * (1 - pe) ** 2))
        out.update(cohen_kappa=kappa, kappa_ci_low=kappa - 1.96 * se, kappa_ci_high=kappa + 1.96 * se)
    else:
        out['kappa_note'] = 'undefined (a test has no variation among paired results)'
    return out


def run(src, outdir):
    d = load(src)
    outdir.mkdir(parents=True, exist_ok=True)
    notes = []

    # ---------------- Cohort flow ----------------
    excluded = d.none_of_above.eq('Checked').fillna(False)           # met none of the inclusion criteria
    a = d.loc[~excluded].copy()
    confirmed = a.culture_criterion.eq('Checked').fillna(False)
    a['confirmed_ntm'] = confirmed
    a['ppd_result'] = a.ppd.where(a.ppd.isin([POS, NEG]))
    a['qg_result'] = a.quant_gold.where(a.quant_gold.isin([POS, NEG]))

    flow = [
        ('All patients (patient-level rows)', len(d)),
        ('Excluded: "None of the above" inclusion criterion checked', int(excluded.sum())),
        ('Patients analyzed', len(a)),
        ('Confirmed NTM (positive NTM culture criterion checked)', int(confirmed.sum())),
        ('  Confirmed, PPD positive', int((confirmed & a.ppd.eq(POS)).sum())),
        ('  Confirmed, PPD negative', int((confirmed & a.ppd.eq(NEG)).sum())),
        ('  Confirmed, PPD not obtained', int((confirmed & a.ppd.eq(NOTOB)).sum())),
        ('  Confirmed, PPD blank', int((confirmed & a.ppd.isna()).sum())),
        ('Not culture-confirmed (criterion unchecked; NOT proof of non-NTM)', int((~confirmed).sum())),
    ]
    pd.DataFrame(flow, columns=['step', 'n']).to_csv(outdir / 'cohort_flow.csv', index=False, encoding='utf-8-sig')

    # ---------------- Sensitivity ----------------
    cc = a[confirmed & a.ppd_result.notna()]
    k, n = int((cc.ppd_result == POS).sum()), len(cc)
    lo, hi = cp_ci(k, n)
    sens = dict(metric='PPD sensitivity (confirmed NTM with positive or negative PPD)',
                numerator=k, denominator=n, estimate=k / n, ci_low=lo, ci_high=hi,
                method='Clopper-Pearson exact 95% CI')
    pd.DataFrame([sens]).to_csv(outdir / 'ppd_sensitivity.csv', index=False, encoding='utf-8-sig')

    # ---------------- Specificity / PPV / NPV ----------------
    # Requires patients with a documented NEGATIVE culture/PCR. The export has no culture/PCR
    # result fields (only whether a test was done, and the "positive culture" criterion checkbox),
    # so an unchecked box cannot be treated as culture-negative.
    notes.append('Specificity, PPV and NPV NOT estimated: this export has no culture or PCR result fields '
                 '(biop_culture_results / biop_pcr_results are not exported). An unchecked "Positive NTM Culture" '
                 'box does not establish a negative culture, so no non-NTM control group exists.')

    # ---------------- PPD vs QuantiFERON ----------------
    rows, tables = [], []
    for label, sub in [('All analyzed patients', a), ('Confirmed NTM only', a[confirmed])]:
        pair = sub[sub.ppd_result.notna() & sub.qg_result.notna()]
        t = two_by_two(pair.ppd_result, pair.qg_result)
        res = agreement(t)
        res['population'] = label
        rows.append(res)
        tables.append(pd.DataFrame(t, index=['PPD negative', 'PPD positive'],
                                   columns=['QuantiFERON negative', 'QuantiFERON positive']).assign(population=label))
    agree = pd.DataFrame(rows)
    agree = agree[['population'] + [c for c in agree.columns if c != 'population']]
    agree.to_csv(outdir / 'ppd_vs_quantiferon_agreement.csv', index=False, encoding='utf-8-sig')
    pd.concat(tables).to_csv(outdir / 'ppd_vs_quantiferon_2x2.csv', encoding='utf-8-sig')

    # PPD result distribution by culture criterion (descriptive only)
    dist = (pd.crosstab(a.culture_criterion.map({'Checked': 'Culture criterion checked (confirmed NTM)',
                                                 'Unchecked': 'Culture criterion unchecked'}),
                        a.ppd.fillna('blank'))
            .reindex(columns=[POS, NEG, NOTOB, 'blank'], fill_value=0))
    dist.to_csv(outdir / 'ppd_result_by_culture_criterion.csv', encoding='utf-8-sig')

    # ---------------- Charts ----------------
    plt.rcParams.update({'font.size': 11})

    # 1. Sensitivity
    fig, ax = plt.subplots(figsize=(8, 2.8))
    ax.errorbar(k / n, 0, xerr=[[k / n - lo], [hi - k / n]], fmt='o', color='#1f4e79', capsize=5, markersize=9)
    ax.set_xlim(0, 1)
    ax.set_ylim(-1, 1)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    ax.set_xlabel('Sensitivity with exact (Clopper-Pearson) 95% CI')
    ax.set_title(f'PPD sensitivity in confirmed NTM: {k}/{n} = {100*k/n:.1f}% ({100*lo:.1f}% to {100*hi:.1f}%)')
    ax.axvline(0.5, color='lightgray', ls='--', lw=1)
    fig.tight_layout()
    fig.savefig(outdir / 'fig1_ppd_sensitivity.png', dpi=150)
    plt.close(fig)

    # 2. PPD results by confirmed status
    fig, ax = plt.subplots(figsize=(9, 4))
    colors = {POS: '#c0392b', NEG: '#2e86c1', NOTOB: '#bdc3c7', 'blank': '#ecf0f1'}
    left = np.zeros(len(dist))
    for col in dist.columns:
        bars = ax.barh(dist.index, dist[col], left=left, color=colors[col], label=col, edgecolor='white')
        for r, v, l in zip(bars, dist[col], left):
            if v > 0:
                ax.text(l + v / 2, r.get_y() + r.get_height() / 2, str(v), ha='center', va='center', fontsize=10)
        left += dist[col].values
    ax.set_xlabel('Patients')
    ax.set_title('PPD result by culture criterion')
    ax.legend(title='PPD', loc='lower right')
    fig.tight_layout()
    fig.savefig(outdir / 'fig2_ppd_result_by_culture_criterion.png', dpi=150)
    plt.close(fig)

    # 3. PPD vs QuantiFERON agreement heatmaps
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for ax, (label, sub) in zip(axes, [('All analyzed patients', a), ('Confirmed NTM only', a[confirmed])]):
        pair = sub[sub.ppd_result.notna() & sub.qg_result.notna()]
        t = two_by_two(pair.ppd_result, pair.qg_result)
        ax.imshow(t, cmap='Blues', vmin=0, vmax=max(1, t.max()))
        for i in range(2):
            for j in range(2):
                ax.text(j, i, t[i, j], ha='center', va='center', fontsize=16,
                        color='white' if t[i, j] > t.max() / 2 else 'black')
        ax.set_xticks([0, 1], ['QFT neg', 'QFT pos'])
        ax.set_yticks([0, 1], ['PPD neg', 'PPD pos'])
        r = agreement(t)
        sub_t = f"n={r['n_pairs']}"
        if 'cohen_kappa' in r:
            sub_t += f" | kappa {r['cohen_kappa']:.2f} ({r['kappa_ci_low']:.2f} to {r['kappa_ci_high']:.2f})"
        if 'mcnemar_exact_p' in r:
            sub_t += f" | McNemar p={r['mcnemar_exact_p']:.3g}"
        ax.set_title(f'{label}\n{sub_t}', fontsize=10)
    fig.suptitle('PPD vs QuantiFERON Gold (paired positive/negative results only)')
    fig.tight_layout()
    fig.savefig(outdir / 'fig3_ppd_vs_quantiferon.png', dpi=150)
    plt.close(fig)

    # ---------------- Summary text ----------------
    lines = ['Q1. Does PPD accurately diagnose NTM?', '=' * 40, '',
             'DEFINITIONS',
             '- Confirmed NTM = "Positive NTM Culture" inclusion criterion checked (inclusion_criteria___1).',
             '  Culture/PCR result text is not in this export, so no other confirmation source is available.',
             '- Excluded: "None of the above" inclusion criterion checked (inclusion_criteria___10).',
             '- PPD "not obtained" and blank are excluded from sensitivity; they are not treated as negative.', '',
             'COHORT FLOW']
    lines += [f'  {s}: {v}' for s, v in flow]
    lines += ['', 'SENSITIVITY',
              f'  {k}/{n} = {100*k/n:.1f}% (exact 95% CI {100*lo:.1f}% to {100*hi:.1f}%)', '',
              'SPECIFICITY / PPV / NPV', '  ' + notes[0], '', 'PPD vs QUANTIFERON GOLD']
    for r in rows:
        lines.append(f"  {r['population']}: n={r['n_pairs']}")
        if r['n_pairs']:
            lines.append(f"    % agreement {100*r['percent_agreement']:.1f}; PPD neg/QFT pos={r['discordant_ppdNeg_qgPos']}; "
                         f"PPD pos/QFT neg={r['discordant_ppdPos_qgNeg']}; exact McNemar p={r['mcnemar_exact_p']:.3g}")
            if 'cohen_kappa' in r:
                lines.append(f"    Cohen kappa {r['cohen_kappa']:.3f} (95% CI {r['kappa_ci_low']:.3f} to {r['kappa_ci_high']:.3f}, "
                             'normal approximation)')
            else:
                lines.append('    Cohen kappa: ' + r['kappa_note'])
    lines += ['', 'Exploratory/descriptive. Small paired counts: interpret kappa and McNemar cautiously.']
    (outdir / 'summary.txt').write_text('\n'.join(lines), encoding='utf-8')
    print('\n'.join(lines))
    print(f'\nAll results and charts written to: {outdir.resolve()}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('xlsx', type=Path, nargs='?')
    ap.add_argument('--out-dir', type=Path)
    a = ap.parse_args()
    if a.xlsx:
        src = a.xlsx.expanduser()
    else:
        here = Path(__file__).resolve().parent
        cands = [here / FILENAME,
                 Path('/Users/tyskyles/Mayo/Research/Weidermann Lab/Atypical Myco Code') / FILENAME]
        src = next((p for p in cands if p.is_file()), None)
        if src is None:
            ap.error('Workbook not found. Put it next to this script or pass its full path.')
    if not src.is_file():
        ap.error(f'Workbook not found: {src}')
    run(src, a.out_dir or src.parent / OUT_NAME)


if __name__ == '__main__':
    main()
