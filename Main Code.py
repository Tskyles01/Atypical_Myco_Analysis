#!/usr/bin/env python3
"""Summarize the 2026-12-02 1502 pediatric NTM REDCap labeled XLSX export.

Install: python3 -m pip install pandas openpyxl
Run:     python3 ntm_redcap_summary.py
Override: python3 ntm_redcap_summary.py /path/to/export.xlsx --out-dir /path/to/results
This script reads the source workbook without modifying it. Results are descriptive,
not treatment-effect estimates. No cohort exclusion or value imputation is applied.
"""
import argparse
import csv
import hashlib
import json
from datetime import date
from pathlib import Path

import pandas as pd
import numpy as np

DEFAULT_DIR = Path('/Users/tyskyles/Mayo/Research/Weidermann Lab/Atypical Myco Code')
PATTERN = 'IncidenceGeographicD*DATA*LABELS*2026-12-02*1502.xlsx'
HEADER_HASH = '9cc4515e6c6fc582a1d398b75630e54de72f92d69d7e9a45ea0fd17bf754cbc3'

# Zero-based positions in this exact export. The header hash prevents silent
# misalignment if columns are added, removed, renamed, or reordered.
GROUPS = {
    'demographics': ('', 'patient'), 'inclusion_criteria': ('', 'patient'),
    'medical_history_upon_original_presentation_to_any': ('', 'patient'),
    'physical_exam': ('Physical Exam', 'exam instance'),
    'lab_work_at_any_time': ('', 'patient'), 'serology_workup': ('', 'patient'),
    'imaging': ('Imaging', 'imaging instance'),
    'noted_genetic_polymorphisms': ('', 'patient'),
    'consultations_to_other_specialties': ('', 'patient'),
    'interventionsmanagement': ('Interventions/Management', 'intervention instance'),
    'at_date_of_last_followup': ('', 'patient'),
}
DEMO, INC, HX, PE, LAB, SERO, IMG, GEN, CONS, TX, FU = GROUPS
FIELDS = {}

def add(group, kind, assignments):
    for key, col in assignments.items():
        if key in FIELDS:
            raise ValueError(f'Duplicate schema field: {key}')
        FIELDS[key] = (group, kind, col)

def cb(group, field, start, codes):
    add(group, 'checkbox', {field: None})
    add(group, 'option', {f'{field}___{code}': start+i for i, code in enumerate(codes.split())})

def missing(group, fields):
    add(group, 'not_exported', dict.fromkeys(fields.split()))

def status(group, col):
    add(group, 'category', {group+'_complete': col})

add(DEMO, 'id', {'record_id': 0})
add(DEMO, 'date', {'birth_dt': 4})
add(DEMO, 'category', {'sex': 5, 'country': 36, 'state': 37})
cb(DEMO, 'race', 6, 'a b bm bb ba bc c n ng nh ns no p pc pb pf pi pj ph pk pl pp pt pv po m u x z o')
missing(DEMO, 'oth_race country_oth city zipcode')
status(DEMO, 38)
cb(INC, 'inclusion_criteria', 39, '1 2 3 4 10')
status(INC, 44)
add(HX, 'date', {'physpresent_dt': 45, 'idpresent_dt': 57})
add(HX, 'category', {'phys': 46, 'idpresent': 56, 'asa': 66})
add(HX, 'number', {'age': 47, 'priorsymp': 55})
cb(HX, 'symptoms', 48, '0 1 2 3 4 5 6')
cb(HX, 'comorb', 58, '1 2 3 4 5 6 7 10')
missing(HX, 'oth_phys comorb_aa comorb_oth')
status(HX, 67)
add(PE, 'date', {'pe_dt': 68})
add(PE, 'category', {'pe_phys': 69, 'pain': 80, 'comp_prev': 89})
cb(PE, 'lymph', 70, '1a 1b 2a 2b 3 4 5 6 7 8')
cb(PE, 'lymph_appear', 81, '1 2 3 4 5 6 7 8')
missing(PE, 'pe_oth_phys lymph_other')
add(PE, 'descriptive', {'necknodediag': None})
status(PE, 90)
add(LAB, 'date', {'cbc_dt': 91, 'crp_dt': 103, 'quant_dt': 105, 'ppd_dt': 107})
add(LAB, 'number', dict(zip('wbc neutr_tc neutr_pc lymph_tc lymph_pc mono_tc mono_pc eosin_tc eosin_pc baso_tc baso_pc'.split(), range(92,103))))
add(LAB, 'category', {'crp_elevate': 104, 'quant_gold': 106, 'ppd': 108})
status(LAB, 109)
cb(SERO, 'infec_lab_oth', 110, '1 2 3 4 5 6 7 8 9 10')
cb(SERO, 'neoplastic', 120, '1 2 10')
missing(SERO, 'neoplastic_oth')
status(SERO, 123)
add(IMG, 'category', {'im_type': 124, 'im_cxr_nod': 142})
add(IMG, 'date', {'im_dt': 125})
cb(IMG, 'im_us', 126, '1 2 3 4 5 6 7')
add(IMG, 'number', {'lesion_dim1': 133, 'lesion_dim2': 134})
cb(IMG, 'im_ct', 135, '1 2 3 4 5 6 7')
missing(IMG, 'im_radread')
add(IMG, 'descriptive', {'other_img_msg': None})
status(IMG, 143)
add(GEN, 'category', {'genpoly': 144, 'genpoly_abnorm': 145})
missing(GEN, 'genpoly_abnorm_spec')
status(GEN, 146)
cb(CONS, 'other_specialties', 147, '1 2 3 4 5 6')
status(CONS, 153)
add(TX, 'category', {'int_type': 154, 'int_abx_complete': 162, 'preop_ab': 163, 'postop_ab': 164,
     'exc_skin': 165, 'int_inexc_type': 166, 'int_inexc_type_specialty': 167,
     'int_comexc_fnm': 168, 'int_comexc_dfg': 169, 'int_comexc_stp': 170,
     'int_comexc_subglremove': 171, 'biop_culture': 289, 'biop_mbculture': 290,
     'biop_pcr': 291, 'txfail': 292, 'txfail_done': 299})
cb(TX, 'contraind', 155, '1 2 3 10')
add(TX, 'number', {'int_clinobs_length': 159, 'int_abx_length': 161})
add(TX, 'date', {'int_dt': 160})
cb(TX, 'biop_loc', 172, '1 2 3 4 5 6 7 8 9 10 11 12 99')
PATH_SITES = 'lvl1a lvl1b lvl2a lvl2b lvl3 lvl4 lvl5a lvl5b lvl6 pot pph smg oth'.split()
for i, site in enumerate(PATH_SITES):
    cb(TX, 'biop_pathread_'+site, 185+8*i, '1 2 3 4 5 6 7 '+('8' if site=='oth' else '9'))
cb(TX, 'txfail_spec', 293, '1 2 3 4 5 99')
missing(TX, 'contraind_oth int_clinobs_rat int_rat int_abx_regimen int_abx_stop preop_ab_regimen postop_ab_regimen int_inexc_type_spec_oth biop_pathread_oth_name biop_culture_results biop_pcr_results txfail_spec_oth txfail_watch')
add(TX, 'descriptive', {'add_new_intervention_msg': None})
status(TX, 300)
add(FU, 'category', {'followup': 301, 'fu_phys': 302, 'comp_fnd': 309,
    'persistent_disease': 310, 'recurrence_symptoms': 311})
add(FU, 'date', {'recfup_dt': 303})
cb(FU, 'comp', 304, '1 2 3 4 5')
add(FU, 'number', {'time_res': 312})
missing(FU, 'oth_fu_phys comp_fnd_trans other_rec_symptoms')
status(FU, 313)

UNITS = {'age':'years', 'priorsymp':'months', 'int_clinobs_length':'weeks',
    'int_abx_length':'months', 'time_res':'months', 'lesion_dim1':'cm', 'lesion_dim2':'cm'}
for key in 'wbc neutr_tc lymph_tc mono_tc eosin_tc baso_tc'.split(): UNITS[key] = '10^9/L'
for key in 'neutr_pc lymph_pc mono_pc eosin_pc baso_pc'.split(): UNITS[key] = '%'
NOTES = {'time_res':'Presentation to last known disease identification; not confirmed healing or time since treatment.',
    'biop_mbculture':'Culture performed, not culture positive.',
    'txfail':'Outcome for this intervention instance.',
    'comp':'Documented at last follow-up; not attributed to an individual intervention.',
    'persistent_disease':'Patient-level last-follow-up outcome; not intervention-specific.',
    'inclusion_criteria':'Checkboxes are not test results. No records are excluded by this script.',
    'birth_dt':'Completeness only; birth dates are not exported by this script.'}

# Branches use exact exported labels (not the REDCap numeric choice codes).
# Each predicate is ANDed; a missing parent makes eligibility unknown unless
# another predicate already rules the row out. Checkboxes use parent-group rules.
RULES = {}
def branch(fields, *predicates):
    RULES.update({f:predicates for f in fields.split()})

def pred(field, *labels): return field, labels

us = pred('country','United States of America (the)')
branch('state zipcode',us)
branch('oth_race',pred('race___o','Checked'))
branch('country_oth',pred('country','Other'))
branch('oth_phys',pred('phys','Other'))
branch('idpresent_dt',pred('idpresent','Yes'))
branch('comorb_aa',pred('comorb___7','Checked'))
branch('comorb_oth',pred('comorb___10','Checked'))
branch('pe_oth_phys',pred('pe_phys','Other'))
branch('neoplastic_oth',pred('neoplastic___10','Checked'))
branch('im_us lesion_dim1 lesion_dim2',pred('im_type','US'))
branch('im_ct',pred('im_type','CT'))
branch('im_cxr_nod',pred('im_type','CXR'))
branch('genpoly_abnorm',pred('genpoly','Yes'))
branch('genpoly_abnorm_spec',pred('genpoly_abnorm','Yes'))
obs, abx, inc, full = 'clinical observation','abx','incomplete excision (biopsy)','complete excision'
surg = pred('int_type',inc,full)
all_tx = pred('int_type',obs,abx,inc,full)
branch('contraind',pred('int_type',obs,abx,inc))
branch('contraind_oth',pred('int_type',obs,abx,inc),pred('contraind___10','Checked'))
branch('int_clinobs_length int_clinobs_rat',pred('int_type',obs))
branch('int_dt int_rat',pred('int_type',abx,inc,full))
branch('int_abx_regimen int_abx_length int_abx_complete',pred('int_type',abx))
branch('int_abx_stop',pred('int_type',abx),pred('int_abx_complete','No'))
branch('preop_ab postop_ab exc_skin int_inexc_type_specialty biop_loc biop_culture biop_pcr',surg)
branch('preop_ab_regimen',surg,pred('preop_ab','Yes'))
branch('postop_ab_regimen',surg,pred('postop_ab','Yes'))
branch('int_inexc_type',pred('int_type',inc))
branch('int_inexc_type_spec_oth',surg,pred('int_inexc_type_specialty','Other'))
branch('int_comexc_fnm int_comexc_dfg int_comexc_stp int_comexc_subglremove',pred('int_type',full))
for site, code in zip(PATH_SITES, [*range(1,13),99]):
    branch('biop_pathread_'+site,surg,pred(f'biop_loc___{code}','Checked'))
branch('biop_pathread_oth_name',surg,pred('biop_loc___99','Checked'))
branch('biop_mbculture biop_culture_results',surg,pred('biop_culture','Yes'))
branch('biop_pcr_results',surg,pred('biop_pcr','Yes'))
branch('txfail',all_tx)
fail = pred('txfail','Yes')
branch('txfail_spec txfail_done add_new_intervention_msg',all_tx,fail)
branch('txfail_spec_oth',all_tx,fail,pred('txfail_spec___99','Checked'))
branch('txfail_watch',all_tx,fail,pred('txfail_done','watchful waiting'))
followed = pred('followup','Yes')
branch('recfup_dt comp persistent_disease',followed)
branch('oth_fu_phys',pred('fu_phys','Other'))
branch('comp_fnd',followed,pred('comp___4','Checked'))
branch('comp_fnd_trans',followed,pred('comp___4','Checked'),pred('comp_fnd','transient'))
branch('recurrence_symptoms',followed,pred('persistent_disease','Yes'))
branch('other_rec_symptoms',followed,pred('persistent_disease','Yes'),pred('recurrence_symptoms','Other'))

YES_NO = {'Yes','No'}
PARENT_LEVELS = {k:YES_NO for k in ('idpresent','genpoly','genpoly_abnorm','int_abx_complete',
    'preop_ab','postop_ab','biop_culture','biop_pcr','txfail','followup','persistent_disease')}
PARENT_LEVELS.update(im_type={'US','CT','MRI','CXR'}, int_type={obs,abx,inc,full},
    comp_fnd={'permanent','transient'}, txfail_done={'watchful waiting','new intervention'})
LEVELS = {k:('No','Yes') for k in ('idpresent','pain','crp_elevate','im_cxr_nod','genpoly','genpoly_abnorm',
    'int_abx_complete','preop_ab','postop_ab','exc_skin','int_comexc_fnm','int_comexc_dfg','biop_culture',
    'biop_mbculture','biop_pcr','txfail','followup','persistent_disease')}
LEVELS.update({'sex':('Female','Male'), 'int_type':(obs,abx,inc,full), 'im_type':('US','CT','MRI','CXR'),
    'ppd':('positive (+)','negative (-)','not obtained'), 'quant_gold':('positive (+)','negative (-)','not obtained'),
    'comp_fnd':('permanent','transient'), 'txfail_done':('watchful waiting','new intervention')})
for form in GROUPS: LEVELS[form+'_complete']=('Incomplete','Unverified','Complete')


def clean(x):
    if pd.isna(x): return pd.NA
    if isinstance(x,str): return x.strip() or pd.NA
    return x


def date_value(x):
    if isinstance(x,date): return pd.Timestamp(x)
    if isinstance(x,(int,float)) and not isinstance(x,bool):
        return pd.to_datetime(x, unit='D', origin='1899-12-30', errors='coerce')
    for fmt in ('%m/%d/%Y','%Y-%m-%d','%Y-%m-%d %H:%M:%S','%m/%d/%y'):
        parsed = pd.to_datetime(x,format=fmt,errors='coerce')
        if pd.notna(parsed): return parsed
    return pd.NaT


def val(frame,key):
    return frame[FIELDS[key][2]]


def eligibility(frame,field):
    parent = field.split('___')[0]
    result = pd.Series(True,index=frame.index,dtype='boolean')
    for key,allowed in RULES.get(parent,()):
        values = val(frame,key)
        verdict = values.isin(allowed).astype('boolean')
        known = {'Checked','Unchecked'} if '___' in key else PARENT_LEVELS.get(key)
        bad = values.isna() | (~values.isin(known) if known else False)
        result &= verdict.mask(bad,pd.NA)
    return result


def pct(n,d): return round(100*n/d,2) if d else None


def label(headers,col): return headers[col] if col is not None else ''


def write_csv(path, rows):
    if not rows: return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.DictWriter(handle,fieldnames=columns)
        writer.writeheader()
        for row in rows:
            # Keep unexpected text values from becoming formulas in Excel.
            writer.writerow({k:("'"+v if isinstance(v,str) and v[:1] in ('=','+','-','@') else v)
                             for k,v in row.items()})


def run(source,out):
    xls = pd.read_excel(source, sheet_name=0, header=None, engine='openpyxl', dtype=object, keep_default_na=False)
    headers = xls.iloc[0].tolist()
    signature = hashlib.sha256(json.dumps(headers,ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    if signature != HEADER_HASH:
        raise SystemExit('Column headers/order differ from the 2026-12-02 1502 export. No results written. Update FIELDS and the header check for the new layout.')
    mapped = sorted(c for _,_,c in FIELDS.values() if c is not None)
    assert mapped == [0,*range(4,len(headers))]
    assert sum('___' not in key for key in FIELDS) == 137
    data = xls.iloc[1:].apply(lambda s:s.map(clean)).dropna(how='all').copy()
    if data[0].isna().any(): raise SystemExit('A nonempty row is missing Record ID. No results written.')
    instruments = data[1].fillna('')
    extra = set(instruments) - {rep for rep,_ in GROUPS.values()}
    if extra: raise SystemExit(f'Unexpected repeat instrument(s): {sorted(extra)}')
    frames = {rep:data.loc[instruments.eq(rep)] for rep,_ in GROUPS.values()}
    base, repeats = frames[''], data.loc[instruments.ne('')]
    if base[0].duplicated().any() or base[2].notna().any():
        raise SystemExit('Invalid or duplicate patient-base rows. No results written.')
    if repeats[2].isna().any() or repeats.duplicated([0,1,2]).any() or not repeats[0].isin(base[0]).all():
        raise SystemExit('Missing or duplicate repeat keys, or repeat rows without a patient-base row. No results written.')
    summary, levels = [], []
    for field,(group,kind,col) in FIELDS.items():
        parent = field.split('___')[0]
        rep,unit = GROUPS[group]
        frame = frames[rep]
        options = [opt for opt in FIELDS if opt.startswith(field+'___')] if kind=='checkbox' else []
        field_label = label(headers,col)
        if options: field_label = label(headers,FIELDS[options[0]][2]).split(' (choice=',1)[0]
        row = dict(instrument=group,field=field,field_label=field_label,type=kind,unit_of_analysis=unit,
                   measurement_unit=UNITS.get(field,''),n_in_instrument=len(frame),
                   n_unique_patients_in_instrument=frame[0].nunique(),notes=NOTES.get(parent,''))
        if kind in ('not_exported','descriptive'):
            row['status']='No column in this export' if kind=='not_exported' else 'Descriptive only; no data collected'
            summary.append(row); continue
        eligible = eligibility(frame,field)
        yes = eligible.fillna(False)
        no = (~eligible).fillna(False)
        row.update(status='Exported',n_applicable=int(yes.sum()),n_not_applicable=int(no.sum()),
                   n_applicability_unknown=int(eligible.isna().sum()))
        if options:
            values = frame[[FIELDS[k][2] for k in options]]
            v = values.loc[yes]
            any_filled = v.notna().any(axis=1)
            any_checked = v.eq('Checked').fillna(False).any(axis=1)
            all_unchecked = v.eq('Unchecked').fillna(False).all(axis=1)
            row.update(n_missing=int((~any_filled).sum()),n_nonblank=int(any_filled.sum()),
                       n_any_checked=int(any_checked.sum()),n_all_options_unchecked=int(all_unchecked.sum()),
                       n_partial_or_unrecognized_no_check=int((any_filled & ~any_checked & ~all_unchecked).sum()),
                       n_filled_outside_branch=int(values.loc[no].notna().any(axis=1).sum()),
                       n_filled_with_unknown_branch=int(values.loc[eligible.isna()].notna().any(axis=1).sum()))
            # An all-unchecked checkbox set is not proof of clinical absence.
            summary.append(row); continue
        values = val(frame,field)
        v = values.loc[yes].dropna()
        row.update(n_missing=int(yes.sum()-len(v)),n_nonblank=len(v),
                   n_filled_outside_branch=int(values.loc[no].notna().sum()),
                   n_filled_with_unknown_branch=int(values.loc[eligible.isna()].notna().sum()))
        if kind=='number':
            num = pd.to_numeric(v,errors='coerce').replace([float('inf'),float('-inf')],float('nan')).dropna()
            row.update(n_valid=len(num),n_invalid=len(v)-len(num))
            if len(num):
                row.update(mean=num.mean(),sd=num.std(ddof=1) if len(num)>1 else None,
                           median=num.median(),q1=num.quantile(.25),q3=num.quantile(.75),min=num.min(),max=num.max())
        elif kind=='date':
            dt = pd.to_datetime(v.map(date_value),errors='coerce').dropna()
            row.update(n_valid=len(dt),n_invalid=len(v)-len(dt))
            if len(dt) and field!='birth_dt':
                row.update(earliest=dt.min().date().isoformat(),latest=dt.max().date().isoformat())
        elif kind=='option':
            counts = v.value_counts()
            checked,unchecked = int(counts.get('Checked',0)),int(counts.get('Unchecked',0))
            denom = checked+unchecked
            row.update(n_valid=denom,n_invalid=len(v)-denom,n_checked=checked,n_unchecked=unchecked,
                       pct_checked_of_valid=pct(checked,denom))
        elif kind=='category':
            counts = v.value_counts()
            expected = LEVELS.get(field,())
            order = dict.fromkeys([*expected,*counts.index])
            # The frequency denominator is all applicable nonblank responses.
            row['n_unexpected_label'] = int(sum(counts.get(k,0) for k in counts.index if k not in expected)) if expected else None
            for k in order:
                count=int(counts.get(k,0))
                levels.append(dict(instrument=group,field=field,field_label=field_label,unit_of_analysis=unit,
                    level=k,n=count,denominator_nonblank=len(v),pct_of_nonblank=pct(count,len(v))))
        summary.append(row)
    tx=frames[GROUPS[TX][0]]
    tx_type,tx_fail=val(tx,'int_type'),val(tx,'txfail')
    failure=[]
    for typ in (*LEVELS['int_type'],'[blank]','[unexpected]'):
        mask=tx_type.isna() if typ=='[blank]' else (~tx_type.isin(LEVELS['int_type']) & tx_type.notna()) if typ=='[unexpected]' else tx_type.eq(typ).fillna(False)
        response=tx_fail.loc[mask]
        y,n=int(response.isin(['Yes']).sum()),int(response.isin(['No']).sum())
        failure.append(dict(intervention_type=typ,n_instances=len(response),n_unique_patients=tx.loc[mask,0].nunique(),
                 n_failure_yes=y,n_failure_no=n,n_blank=int(response.isna().sum()),
                 n_unrecognized=int(response.notna().sum())-y-n,denominator_yes_or_no=y+n,
                 pct_failure=pct(y,y+n) if typ in LEVELS['int_type'] else None))
    overview=[]
    for rep,frame in frames.items():
        overview.append(dict(row_type=rep or 'Patient base',n_rows=len(frame),n_unique_patients=frame[0].nunique()))
    out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('variable_summary',summary),('categorical_levels',levels),('intervention_failure',failure),('row_counts',overview)]:
        write_csv(out/(name+'.csv'),rows)
    print(f'Wrote 4 summary files to {out.resolve()}')
    print(f'Patient rows: {len(base):,}; repeated rows: {len(repeats):,}. No cohort exclusions applied.')


def main():
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('xlsx',type=Path,nargs='?',help='Optional explicit path to the exact export')
    parser.add_argument('--out-dir',type=Path,help='Defaults to ntm_summary next to the workbook')
    args=parser.parse_args()
    if args.xlsx is None:
        matches=sorted(p for p in DEFAULT_DIR.glob(PATTERN) if p.is_file() and not p.name.startswith('~$'))
        if len(matches)!=1:
            parser.error('Could not identify one matching export. Pass the exact workbook path as the first argument.')
        source=matches[0]
    else:
        source=args.xlsx.expanduser()
    if not source.is_file(): parser.error(f'Workbook not found: {source}')
    run(source,args.out_dir.expanduser() if args.out_dir else source.parent/'ntm_summary')

if __name__=='__main__': main()































































































"""Draw per-variable charts from the existing REDCap summary CSVs."""




import argparse
import csv
from collections import defaultdict
from html import escape
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def count(row, key):
    return int(row.get(key) or 0)


def fmt(value):
    return f'{float(value):.4g}' if value not in (None, '') else 'NA'


def bars(ax, labels, values, annotations=None):
    positions = range(len(labels))
    rects = ax.barh(positions, values)
    ax.set_yticks(positions, [fill(str(x), 45) for x in labels])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.4 * max([1, *values]))
    ax.bar_label(rects, labels=annotations or [f'{v:,}' for v in values], padding=4)
    ax.set_xlabel('Count')


def chart(row, levels, path):
    kind = row['type']
    n = lambda key: count(row, key)
    fig, ax = plt.subplots(figsize=(11, max(3.8, 2.8 + .5*len(levels))))
    detail = ''
    if kind == 'number' and n('n_valid'):
        keys = {'whislo':'min','q1':'q1','med':'median','q3':'q3','whishi':'max','mean':'mean'}
        stats = {k:float(row[v]) for k,v in keys.items()}
        ax.bxp([stats], vert=False, showmeans=True, showfliers=False)
        ax.set_yticks([])
        ax.set_xlabel(row['measurement_unit'] or 'Value')
        detail = (f'Valid n={n("n_valid"):,} | Mean={fmt(row["mean"])} | SD={fmt(row["sd"])} | '
                  f'Median={fmt(row["median"])} | Q1 to Q3={fmt(row["q1"])} to {fmt(row["q3"])}\n'
                  f'Min to max={fmt(row["min"])} to {fmt(row["max"])} (whiskers) | '
                  f'Triangle = mean | Invalid n={n("n_invalid"):,}')
    elif kind == 'category' and levels:
        values = [int(x['n']) for x in levels]
        bars(ax,[x['level'] for x in levels],values,
             [f'{v:,} ({x["pct_of_nonblank"]}%)' if x['pct_of_nonblank'] else f'{v:,}' for x,v in zip(levels,values)])
        detail = f'Percentages use {n("n_nonblank"):,} applicable nonblank responses.' if n('n_nonblank') else 'No applicable nonblank responses.'
    elif kind == 'option':
        bars(ax,['Checked','Unchecked','Blank','Unrecognized'],[n(k) for k in ('n_checked','n_unchecked','n_missing','n_invalid')])
        detail = f'{row["pct_checked_of_valid"]}% checked among {n("n_valid"):,} valid responses.' if n('n_valid') else 'No valid checkbox responses.'
    elif kind == 'checkbox':
        bars(ax,['At least one checked','All options unchecked','Partial/unrecognized, none checked','All blank'],
             [n(k) for k in ('n_any_checked','n_all_options_unchecked','n_partial_or_unrecognized_no_check','n_missing')])
        detail = 'All unchecked is not proof of clinical absence.'
    elif kind == 'date':
        bars(ax,['Valid dates','Blank','Invalid'],[n('n_valid'),n('n_missing'),n('n_invalid')])
        if row.get('earliest'):
            detail = f'Date range: {row["earliest"]} to {row["latest"]}.'
    elif kind == 'id':
        bars(ax,['Present','Blank'],[n('n_nonblank'),n('n_missing')])
    elif kind == 'number':
        bars(ax,['Blank','Invalid'],[n('n_missing'),n('n_invalid')])
        detail = 'No valid numeric values.'
    else:
        ax.set_axis_off()
        ax.text(.5,.5,'No applicable nonblank responses',ha='center',va='center',transform=ax.transAxes)
    field_label = row['field_label']
    ax.set_title(fill(row['field'] + (': '+field_label if field_label else ''), 94))
    footer = (f'Unit: {row["unit_of_analysis"]} | Applicable: {n("n_applicable"):,} | '
              f'Blank: {n("n_missing"):,} | Not applicable: {n("n_not_applicable"):,} | '
              f'Applicability unknown: {n("n_applicability_unknown"):,}')
    extra = '\n'.join(filter(None,[detail, fill(row.get('notes',''),120)]))
    fig.text(.5,.025,footer+('\n'+extra if extra else ''),ha='center',va='bottom',fontsize=8)
    fig.tight_layout(rect=(0,.08+.04*len(extra.splitlines()),1,1))
    fig.savefig(path,dpi=130)
    plt.close(fig)


PAGE = """<!doctype html><meta charset="utf-8"><title>NTM variable charts</title>
<style>body{font:16px system-ui;max-width:980px;margin:2rem auto;padding:0 1rem}details{margin:.8rem 0}li{margin:.35rem 0}input{padding:.5rem;width:min(34rem,90%)}[hidden]{display:none}</style>
<h1>NTM variable charts</h1><p>Search by REDCap field or label, or expand an instrument.</p>
<label>Find a variable <input id="q" type="search" placeholder="Try ppd, age, txfail"></label>
"""
SEARCH = """<script>
const q = document.querySelector('#q');
q.addEventListener('input', () => {
  const term = q.value.trim().toLowerCase();
  for (const section of document.querySelectorAll('details')) {
    let found = false;
    for (const item of section.querySelectorAll('li')) {
      item.hidden = !item.textContent.toLowerCase().includes(term);
      found = found || !item.hidden;
    }
    section.hidden = !found;
    section.open = Boolean(term) && found;
  }
});
</script>"""


def plot_summaries(summary_dir):
    summary_dir = Path(summary_dir)
    fields = read_csv(summary_dir/'variable_summary.csv')
    levels = defaultdict(list)
    for row in read_csv(summary_dir/'categorical_levels.csv'):
        levels[row['field']].append(row)
    out = summary_dir/'plots'
    out.mkdir(exist_ok=True)
    groups = defaultdict(list)
    total = 0
    for row in fields:
        key, status = row['field'], row['status']
        if status == 'Exported':
            filename = key+'.png'
            chart(row, levels[key], out/filename)
            view = f'<a href="{escape(filename)}">Open chart</a>'
            total += 1
        else:
            view = escape(status)
        groups[row['instrument']].append(f'<li><code>{escape(key)}</code> {escape(row["field_label"])} | {view}</li>')
    sections = []
    for instrument, items in groups.items():
        sections.append(f'<details><summary>{escape(instrument.replace("_"," ").title())}</summary><ul>'+''.join(items)+'</ul></details>')
    (out/'index.html').write_text(PAGE+'\n'.join(sections)+SEARCH,encoding='utf-8')
    print(f'Generated {total} charts. Open {out / "index.html"}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summary_dir',type=Path,nargs='?',default=Path('ntm_summary'))
    plot_summaries(parser.parse_args().summary_dir)
