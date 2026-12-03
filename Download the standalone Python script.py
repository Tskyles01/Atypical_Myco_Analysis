"""Run the 16-question NTM analysis plan against the validated labeled export."""
import argparse
import csv
import hashlib
import json
from datetime import date
from pathlib import Path

import pandas as pd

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



import calendar
import warnings
from html import escape
from textwrap import fill
import numpy as np
import scipy.stats as st
from scipy.stats.contingency import odds_ratio
import statsmodels.api as sm
from statsmodels.stats.contingency_tables import mcnemar
from statsmodels.stats.inter_rater import cohens_kappa
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COMP=[f'comp___{i}' for i in range(1,6)]
COMPNAMES=['Medication side effects','Fistula','Unsatisfactory scarring','Facial nerve weakness',"Frey's syndrome"]
SITES=list(zip(PATH_SITES,[*range(1,13),99]))
PATHV=[f'biop_loc___{i}' for _,i in SITES]+[k for k in FIELDS if k.startswith('biop_pathread_') and '___' in k]
ALLTX=[obs,abx,inc,full]
INCVAR='inclusion_criteria___10'
CULT='inclusion_criteria___1'

def num(s):
    return pd.to_numeric(s,errors='coerce').replace([np.inf,-np.inf],np.nan).astype(float)

def dt(s):
    parsed = pd.to_datetime(s.map(lambda v: date_value(v) if pd.notna(v) else pd.NaT),errors='coerce')
    return parsed.where(parsed.dt.year.between(1900,2026))

def bit(s):
    return s.map({'Yes':1,'No':0,'Checked':1,'Unchecked':0,'positive (+)':1,'negative (-)':0}).astype(float)

def known_any(d):
    return pd.Series(np.where(d.eq(1).any(axis=1),1,np.where(d.eq(0).all(axis=1),0,np.nan)), index=d.index)

def ci(k,n):
    z=st.binomtest(k,n).proportion_ci(method='exact'); return z.low,z.high

class Report:
    def __init__(self): self.sections=[]
    def start(self,title,variables,method):
        self.s=dict(id=f'{len(self.sections)+1:02}',title=title,variables=list(dict.fromkeys(['record_id',INCVAR,*variables])),method=method,rows=[])
        self.sections.append(self.s)
    def put(self,stat,label,**kw): self.s['rows'].append(dict(stat=stat,label=label,**kw))
    def note(self,label): self.put('Not estimated / limitation',label)
    def rate(self,label,s):
        d=s.dropna(); n=len(d); k=int(d.sum()); kw=dict(n=n,k=k,missing=len(s)-n)
        if n:
            lo,hi=ci(k,n); kw.update(estimate=k/n,ci_low=lo,ci_high=hi)
        self.put('Proportion',label,**kw)
    def med(self,label,s,unit):
        d=num(s).dropna(); kw=dict(n=len(d),missing=len(s)-len(d),unit=unit)
        if len(d): kw.update(estimate=d.median(),q1=d.quantile(.25),q3=d.quantile(.75))
        self.put('Median',label,**kw)
    def test(self,method,label,n,stat=None,p=None,**kw): self.put(method,label,n=n,estimate=stat,p=p,**kw)
    def paired(self,label,a,b,kappa=False):
        d=pd.concat([a,b],axis=1).dropna(); n=len(d)
        if not n: return self.note(label+': no paired results.')
        x,y=d.to_numpy().T; t=np.array([[sum((x==i)&(y==j)) for j in (0,1)] for i in (0,1)])
        m=mcnemar(t,exact=True); self.test('Exact McNemar',label,n,m.statistic,m.pvalue,table=str(t.tolist()))
        if kappa:
            expected=(t.sum(axis=0)*t.sum(axis=1)).sum()/n**2
            if expected<1: self.test('Cohen kappa',label,n,cohens_kappa(t).kappa)
            else: self.note(label+': kappa undefined with degenerate marginals.')
    def cmp(self,label,a,b):
        a,b=a.dropna(),b.dropna()
        if not len(a) or not len(b): return self.note(label+': empty comparison group.')
        t=[[int(a.sum()),int(len(a)-a.sum())],[int(b.sum()),int(len(b)-b.sum())]]
        if min(np.sum(t,axis=0))==0: return self.note(label+': outcome has no variation.')
        f=st.fisher_exact(t); orr=odds_ratio(t); c=orr.confidence_interval()
        self.test('Fisher exact; conditional OR and exact CI',label,len(a)+len(b),orr.statistic,f.pvalue,ci_low=c.low,ci_high=c.high,table=str(t))
    def groups(self,label,y,g):
        z=pd.DataFrame({'y':y,'g':g}).dropna(); t=pd.crosstab(z.g,z.y)
        if min(t.shape)<2: return self.note(label+': insufficient group/outcome variation.')
        if t.shape==(2,2):
            v=st.fisher_exact(t); self.test('Fisher exact',label,len(z),v.statistic,v.pvalue); return
        x=st.chi2_contingency(t,correction=False)
        if (x.expected_freq<5).any():
            rng=np.random.default_rng(20261202)
            draws=st.random_table.rvs(t.sum(axis=1).to_numpy(),t.sum(axis=0).to_numpy(),size=9999,random_state=rng)
            sims=((draws-x.expected_freq)**2/x.expected_freq).sum(axis=(1,2))
            self.test('Pearson chi-square, fixed-margin Monte Carlo',label,len(z),x.statistic,(1+sum(sims>=x.statistic-1e-10))/10000)
        else: self.test('Pearson chi-square',label,len(z),x.statistic,x.pvalue)
    def ranks(self,label,a,b):
        a,b=num(a).dropna(),num(b).dropna()
        if not len(a) or not len(b): return self.note(label+': empty comparison group.')
        v=st.mannwhitneyu(a,b,alternative='two-sided'); self.test('Mann-Whitney U',label,len(a)+len(b),v.statistic,v.pvalue)
    def kw(self,label,y,g):
        d=pd.DataFrame({'y':num(y),'g':g}).dropna(); a=[v.y for _,v in d.groupby('g')]
        if len(a)<2 or d.y.nunique()<2: return self.note(label+': insufficient variation.')
        v=st.kruskal(*a); self.test('Kruskal-Wallis',label,len(d),v.statistic,v.pvalue)
    def rho(self,label,a,b):
        d=pd.concat([num(a),num(b)],axis=1).dropna()
        if len(d)<3 or d.nunique().min()<2: return self.note(label+': insufficient paired variation.')
        v=st.spearmanr(d.iloc[:,0],d.iloc[:,1]); self.test('Spearman rho',label,len(d),v.statistic,v.pvalue)
    def logit(self,label,y,x):
        d=pd.concat([y.rename('__outcome'),x],axis=1).dropna().astype(float); n=len(d)
        a=sm.add_constant(d[x.columns],has_constant='add'); b=d['__outcome']
        if n<=a.shape[1] or b.nunique()<2 or np.linalg.matrix_rank(a)<a.shape[1]:
            return self.note(f'{label}: insufficient data or rank for logistic regression (n={n}).')
        if min(b.value_counts()) < 5: return self.note(f'{label}: fewer than five observations in an outcome category (n={n}).')
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter('always'); f=sm.Logit(b,a).fit(disp=False,maxiter=150)
            if not f.mle_retvals['converged'] or any('separation' in str(q.message).lower() for q in w) or (f.bse>10).any():
                return self.note(label+': unstable or separated logistic model; no estimate reported.')
            for k in x:
                lo,hi=f.conf_int().loc[k]; self.test('Logistic regression, OR',label+' | '+k,n,np.exp(f.params[k]),f.pvalues[k],ci_low=np.exp(lo),ci_high=np.exp(hi))
        except (ValueError,np.linalg.LinAlgError,OverflowError,sm.tools.sm_exceptions.PerfectSeparationError):
            self.note(label+': logistic model could not be estimated.')


def load(p):
    x=pd.read_excel(p,header=None,engine='openpyxl',dtype=object,keep_default_na=False)
    sig=hashlib.sha256(json.dumps(x.iloc[0].tolist(),ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
    if sig!=HEADER_HASH: raise SystemExit('Wrong workbook layout. Use the original labeled 2026-12-02 1502 export.')
    x=x.iloc[1:].apply(lambda s:s.map(clean)).dropna(how='all').rename(columns={**{col:k for k,(_,_,col) in FIELDS.items() if col is not None},1:'redcap_repeat_instrument',2:'redcap_repeat_instance',3:'redcap_data_access_group'})
    x['redcap_repeat_instance']=num(x.redcap_repeat_instance)
    kinds=x.redcap_repeat_instrument.fillna(''); p=x[kinds.eq('')].set_index('record_id')
    rep=x[kinds.ne('')]
    if (x.record_id.isna().any() or p.index.has_duplicates or rep.redcap_repeat_instance.isna().any()
        or rep.duplicated(['record_id','redcap_repeat_instrument','redcap_repeat_instance']).any()
        or not rep.record_id.isin(p.index).all() or set(kinds)-{'','Physical Exam','Interventions/Management','Imaging'}):
        raise SystemExit('Invalid patient/repeat keys; stopped without analyzing.')
    t=x[kinds.eq('Interventions/Management')].sort_values('redcap_repeat_instance'); pe=x[kinds.eq('Physical Exam')].copy()
    return p,t,pe


def run(p,t,pe,opt):
    r=Report(); no=p[INCVAR].eq('Checked').fillna(False); p=p.loc[~no].copy()
    t=t[t.record_id.isin(p.index)].copy(); pe=pe[pe.record_id.isin(p.index)].copy()
    first=t.drop_duplicates('record_id').set_index('record_id').reindex(p.index)
    validtx=t[t.int_type.isin(ALLTX)]
    only=t.groupby('record_id').size().reindex(p.index).eq(1)
    followed=bit(p.followup).eq(1); persist=bit(p.persistent_disease).where(followed)
    comps=p[COMP].apply(bit).where(followed,axis=0); anycomp=known_any(comps)
    duration=num(p.time_res).where(followed); site=p.redcap_data_access_group; pr=dt(p.physpresent_dt)
    ppos=bit(p.ppd); quant=bit(p.quant_gold)
    cf=p[CULT].eq('Checked').fillna(False)
    treatment=['int_type','redcap_repeat_instance','txfail','followup','persistent_disease','time_res']
    def index(rows): return rows.drop_duplicates('record_id').set_index('record_id').reindex(p.index)
    def successful(row):
        f=bit(row.txfail); return ((f==0)&(persist==0)).astype(float).where(followed & f.notna() & persist.notna())
    def tstats(mask,row,label):
        r.rate(label+' | composite success',successful(row)[mask]); r.med(label+' | recorded disease duration',duration[mask],'months')
    def compsub(mask):
        for k,name in zip(COMP,COMPNAMES): r.rate(name,comps[k][mask])
        r.rate('Any recorded complication',anycomp[mask])
    def selected(row,values): return followed & row.int_type.isin(values)
    def group_rate(y,g):
        for k in g.dropna().unique(): r.rate(str(k),y[g.eq(k).fillna(False)])
    exc=index(t[t.int_type.isin([full])]); exmask=selected(exc,[full]); abmask=selected(first,[abx]); first_ok=first.int_type.isin(ALLTX)
    ab_only=abmask & ~t.loc[~t.int_type.isin([abx]),'record_id'].pipe(lambda s:pd.Series(p.index.isin(s),index=p.index))
    r.start('PPD diagnostic performance',[CULT,'biop_culture_results','biop_pcr_results','ppd','quant_gold'], 'Exact binomial 95% CI among culture-confirmed patients with a positive or negative PPD. Paired PPD versus QuantiFERON: exact McNemar and Cohen kappa.')
    r.rate('PPD sensitivity',ppos[cf]); r.put('Count','Confirmed patients with PPD not obtained',n=int((cf&p.ppd.eq('not obtained').fillna(False)).sum())); r.put('Count','Confirmed patients with blank PPD',n=int((cf&p.ppd.isna()).sum())); r.paired('PPD vs QuantiFERON in confirmed cases',ppos[cf],quant[cf],True)
    r.note('No exported culture/PCR result text or adjudicated non-NTM controls. Specificity, PPV and NPV not estimated; an unchecked culture criterion is not a negative result.')
    r.start('AFB staining on pathology',[CULT,'biop_culture_results','biop_pcr_results','int_type',*PATHV], 'Within biopsies/excisions, require selected node and at least one checked pathology finding. Aggregate each finding to one result per culture-confirmed patient; exact binomial 95% CIs.')
    proc=t[t.int_type.isin([inc,full])]; result={}
    for flag in [4,1]:
        f=[]
        for s,code in SITES:
            prefix=f'biop_pathread_{s}___'; fields=[k for k in PATHV if k.startswith(prefix)]
            entered=proc[fields].eq('Checked').fillna(False).any(axis=1)
            f.append(bit(proc[prefix+str(flag)]).where(entered & proc[f'biop_loc___{code}'].eq('Checked').fillna(False)))
        z=pd.concat(f,axis=1); vals=z.max(axis=1,skipna=True)
        result[flag]=vals.groupby(proc.record_id).max().reindex(p.index)
    r.rate('AFB checkbox positive',result[4][cf]); r.rate('Necrotizing granulomas checkbox positive',result[1][cf]); r.note('Unchecked on a documented pathology read means AFB not recorded as positive, not proof the stain was performed. Report as checkbox-based apparent sensitivity. Paired AFB vs culture requires paired actual culture results.')
    r.start('Complications after management',['followup',*COMP,'comp_fnd','comp_fnd_trans','int_type','redcap_repeat_instance'], 'Patient-level last-follow-up rates with exact 95% CIs; compare each complication and any complication across first documented management groups.')
    compsub(followed); nerve=followed & comps['comp___4'].eq(1); r.rate('Permanent among known weakness type',p.comp_fnd.map({'permanent':1,'transient':0})[nerve]); r.rate('Transient among known weakness type',p.comp_fnd.map({'permanent':0,'transient':1})[nerve]); r.note('comp_fnd_trans is not exported. Complications are not attributed to the first treatment.')
    for k,name in zip(COMP,COMPNAMES): r.groups(name+' by first management',comps[k],first.int_type.where(first_ok))
    r.groups('Any complication by first management',anycomp,first.int_type.where(first_ok))
    r.start('Complete excision outcomes',treatment+COMP,'One index complete excision per patient (lowest repeat instance). Composite requires documented No for both txfail and persistent_disease; exact 95% CI. Disease duration: median and IQR.')
    tstats(exmask,exc,'Complete excision'); compsub(exmask)
    r.start('Antibiotics-first outcomes',treatment+['int_abx_regimen','int_abx_length','int_abx_complete','int_abx_stop','comp___1'],'Index is first recorded intervention. Estimate composite success for antibiotics-first and separately for antibiotics-only as documented. Summarize index-course duration and completion.')
    tstats(abmask,first,'Antibiotics first'); tstats(ab_only,first,'Antibiotics only (no other recorded modality)'); r.med('Index course length',first.int_abx_length[abmask],'months'); r.rate('Completed index course',bit(first.int_abx_complete)[abmask]); r.rate('Medication side effects at follow-up',comps['comp___1'][abmask]); r.note('int_abx_regimen and int_abx_stop are not exported. Antibiotics-first may include subsequent surgery.')
    omask=selected(first,[obs]); suc=successful(first)
    r.start('Antibiotics vs observation',treatment+['age','priorsymp','lymph_appear___7','pe_dt','redcap_repeat_instance','int_dt'],'First intervention by repeat instance; Fisher exact and conditional OR. Complete-case logistic regression with earliest dated exam at/before index intervention (at/before presentation if observation has no intervention date). Mann-Whitney U for recorded duration, not survival.')
    tstats(abmask,first,'Antibiotics'); tstats(omask,first,'Observation'); r.cmp('Composite success: antibiotics vs observation',suc[abmask],suc[omask]); r.ranks('Recorded duration: antibiotics vs observation',duration[abmask],duration[omask]);
    pe['__date']=dt(pe.pe_dt); cutoff=dt(first.int_dt).where(~first.int_type.eq(obs).fillna(False),pr)
    bpe=pe[pe.__date.notna() & pe.__date.le(pe.record_id.map(cutoff))].sort_values(['__date','redcap_repeat_instance']).drop_duplicates('record_id').set_index('record_id')
    m=abmask|omask
    r.logit('Adjusted composite success',suc[m],pd.DataFrame({'int_type (abx vs observation)':abmask.astype(int),'age':num(p.age),'priorsymp':num(p.priorsymp),'lymph_appear___7':bit(bpe.lymph_appear___7).reindex(p.index)})[m]); r.note('Kaplan-Meier not run: time_res does not encode verified resolution or censoring.')
    r.start('Observation alone',treatment+['int_clinobs_length'],'Only one documented intervention instance, observation; complete-case composite success (exact 95% CI), observation weeks and disease duration (median, IQR).')
    tstats(omask&only,first,'Observation only'); r.med('Observation length',first.int_clinobs_length[omask&only],'weeks'); r.note('Selected after excluding escalation; not the success rate of an observation-first strategy.')
    r.start('Surgery vs surgery plus antibiotics',treatment+['preop_ab','postop_ab',*COMP],'First eligible surgery; exposure by perioperative Yes or a separate antibiotics instance. Surgery-only requires both explicit No and no antibiotics instance or unknown intervention type. Fisher exact and Mann-Whitney U; broaden to int_type 3 or 4 in sensitivity analysis.')
    abrecord=pd.Series(p.index.isin(t.loc[t.int_type.isin([abx]),'record_id']),index=p.index); unknowntx=pd.Series(p.index.isin(t.loc[~t.int_type.isin(ALLTX),'record_id']),index=p.index)
    for analysis,typ in [('Complete excision',[full]),('Sensitivity: any surgery/biopsy',[full,inc])]:
        e=index(t[t.int_type.isin(typ)]); a,b=bit(e.preop_ab),bit(e.postop_ab); sel=selected(e,typ); plus=sel&(abrecord|a.eq(1)|b.eq(1)); alone=sel&~abrecord&~unknowntx&a.eq(0)&b.eq(0)
        r.put('Count',analysis+' | unknown antibiotic exposure',n=int((sel&~plus&~alone).sum()));
        for mask,label in [(plus,'with antibiotics'),(alone,'alone')]:
            tstats(mask,e,analysis+' '+label); r.rate(analysis+' '+label+' | any complication',anycomp[mask])
        r.cmp(analysis+' | composite success',successful(e)[plus],successful(e)[alone]); r.cmp(analysis+' | any complication',anycomp[plus],anycomp[alone]); r.ranks(analysis+' | recorded duration',duration[plus],duration[alone])
    for title,sub in [('Incision and drainage','I&D'),('Incision and curettage','incision and curettage'),('FNA alone','FNA')]:
        r.start(title,treatment+['int_inexc_type','txfail_done','comp___2'],'First matching procedure per patient; FNA requires sole intervention instance. Exact CIs. Re-intervention action among documented failures. Fisher comparison with complete excision excludes patients in both groups.')
        e=index(t[t.int_type.isin([inc]) & t.int_inexc_type.isin([sub])]); mask=selected(e,[inc]); mask=mask&only if sub=='FNA' else mask
        tstats(mask,e,title); action=e.txfail_done.map({'new intervention':1,'watchful waiting':0}); r.rate('New intervention among documented failures',action[mask&bit(e.txfail).eq(1)]); r.rate('Fistula recorded at last follow-up',comps['comp___2'][mask]); overlap=mask&exmask; r.put('Count','Overlap removed from both comparison groups',n=int(overlap.sum())); r.cmp('Composite success vs complete excision',successful(e)[mask&~overlap],successful(exc)[exmask&~overlap])
    r.start('Time from symptom onset to excision',treatment+['int_dt','physpresent_dt','priorsymp',*COMP],'Estimate months from symptom onset as priorsymp + (int_dt minus physpresent_dt)/30.4. Exclude negative intervals and dates out of order. Logistic regression and Mann-Whitney by outcome; Spearman with disease duration.')
    days=(dt(exc.int_dt)-pr).dt.days; prior=num(p.priorsymp); interval=(prior+days/30.4).where(days.ge(0)&prior.ge(0)); ex=exc.int_type.isin([full]); r.med('Onset to first complete excision',interval[ex],'months')
    for name,y in [('Any complication',anycomp),('Index treatment failure',bit(exc.txfail)),('Persistent/recurrent disease',persist)]:
        xx=interval[ex].rename('onset_to_excision_months'); r.logit(name,y[ex],xx.to_frame()); r.ranks('Interval for '+name+' (yes vs no)',xx[y[ex].eq(1)],xx[y[ex].eq(0)])
    r.rho('Onset-to-excision interval and recorded disease duration',interval[ex],duration[ex])
    r.start('Seasonality and precipitation',['physpresent_dt','priorsymp','country','city','redcap_data_access_group'],'Approximate onset = presentation minus 30.4 days per recorded month. Tabulate both months by treating site and country of residence. Uniform-month chi-square only for adequate cell expectations; case counts are not incidence.')
    onset=pr-pd.to_timedelta(prior.where(prior.ge(0))*30.4,unit='D');
    for label,period in [('Presentation',pr),('Estimated onset',onset)]:
        for group,groups in [('Overall',{'All':pd.Series(True,index=p.index)}),('Site',{str(k):site.eq(k).fillna(False) for k in site.dropna().unique()}),('Residence country',{str(k):p.country.eq(k).fillna(False) for k in p.country.dropna().unique()})]:
            for k,m in groups.items():
                d=period[m].dt.month.value_counts().reindex(range(1,13),fill_value=0); n=int(d.sum()); name=f'{label} | {group}: {k}'
                for mo,count in d.items(): r.put('Monthly count',name,month=mo,n=int(count))
                if n>=60:
                    v=st.chisquare(d); r.test('Uniform-month chi-square',name,n,v.statistic,v.pvalue)
                else: r.note(name+': sparse; uniform-month chi-square not run.')
    r.note('Hemisphere and precipitation models require verified site geography, monthly precipitation, and ascertainment coverage including genuine zero-case months. city is not exported; no rainfall or coverage is inferred.')
    r.start('Delay to specialist care',['physpresent_dt','phys','idpresent_dt','pe_dt','pe_phys','country','redcap_data_access_group','time_res','followup','persistent_disease',*COMP],'Days from first presentation to earliest documented ENT/ID contact at or after presentation, with initial ENT assigned 0. Kruskal-Wallis for group delays; Spearman and Mann-Whitney for outcome associations.')
    ent=pe[pe.pe_phys.isin(['ENT','ID']) & pe.__date.ge(pe.record_id.map(pr))].groupby('record_id')['__date'].min().reindex(p.index); ids=dt(p.idpresent_dt); near=pd.concat([ent,ids.where(ids.ge(pr))],axis=1).min(axis=1); delay=(near-pr).dt.days; delay=delay.mask(pr.notna()&p.phys.eq('ENT').fillna(False),0)
    r.med('Days to ENT or ID, overall',delay,'days')
    for name,g in [('Site',site),('Country',p.country),('Initial specialty',p.phys)]:
        r.kw(name,delay,g)
        for k in g.dropna().unique(): r.med(name+' | '+str(k),delay[g.eq(k).fillna(False)],'days')
    r.rho('Delay and recorded disease duration',delay,duration)
    for name,y in [('Any complication',anycomp),('Persistent/recurrent disease',persist)]: r.ranks('Delay by '+name,delay[y.eq(1)],delay[y.eq(0)])
    labs=['wbc','neutr_tc','lymph_tc','mono_tc','eosin_tc'];
    r.start('Systemic symptoms and initial labs',[*[f'inclusion_criteria___{i}' for i in range(1,5)],*[f'symptoms___{i}' for i in range(7)],'physpresent_dt','cbc_dt','crp_dt','crp_elevate','birth_dt','age',*labs],f'Fever and malaise among documented symptom groups in eligible cases. CBC/CRP dated within {opt.workup_days} days on or after presentation (configurable operational window). Exact 95% CIs and median/IQR.')
    included=p[[f'inclusion_criteria___{i}' for i in range(1,5)]].eq('Checked').fillna(False).any(axis=1); symptom_documented=p[[f'symptoms___{i}' for i in range(7)]].eq('Checked').fillna(False).any(axis=1); work_cbc=(dt(p.cbc_dt)-pr).dt.days.between(0,opt.workup_days); work_crp=(dt(p.crp_dt)-pr).dt.days.between(0,opt.workup_days)
    for n,k in [('Fever','symptoms___1'),('Malaise','symptoms___2')]:r.rate(n,bit(p[k]).where(symptom_documented)[included])
    r.rate('Elevated CRP',bit(p.crp_elevate)[included&work_crp]);
    for k in labs: r.med(k,p[k][included&work_cbc],'10^9/L')
    r.note('Percent outside pediatric reference ranges not estimated: requires validated site/lab and age-specific bounds. No adult range substituted.')
    r.start('No follow-up after management',['int_type','followup','redcap_data_access_group'],'Managed patients: explicit followup=No divided by documented Yes/No, exact 95% CI. Site comparison and optional exact one-sample binomial test vs a prespecified fixed published benchmark.')
    managed=pd.Series(p.index.isin(validtx.record_id),index=p.index); y=(1-bit(p.followup))[managed]; r.rate('No follow-up recorded as No',y); group_rate(y,site[managed]); r.groups('No follow-up by site',y,site[managed]);
    if opt.literature_rate is not None and y.notna().any():
        d=y.dropna(); test=st.binomtest(int(d.sum()),len(d),opt.literature_rate); r.test('Exact one-sample binomial','Versus '+opt.literature_source,len(d),test.statistic,test.pvalue,benchmark=opt.literature_rate)
    else: r.note('No published benchmark supplied. Blank followup is unknown, not lost to follow-up; followup=No does not establish why follow-up did not occur.')
    r.date_qc=[]
    for frame, fields in [(p,['physpresent_dt','idpresent_dt','cbc_dt','crp_dt']), (t,['int_dt']), (pe,['pe_dt'])]:
        for k in fields:
            raw=frame[k]; parsed=dt(raw)
            r.date_qc.append(dict(field=k,n_rows=len(raw),n_blank=int(raw.isna().sum()),n_invalid_or_outside_1900_2026=int((raw.notna()&parsed.isna()).sum())))
    return r


def draw(section,out):
    rows=section['rows']; rates=[x for x in rows if x['stat']=='Proportion']; med=[x for x in rows if x['stat']=='Median']; monthly=[x for x in rows if x['stat']=='Monthly count' and 'Overall:' in x['label']]; tests=[x for x in rows if x.get('p') is not None]
    by_unit=[[v for v in med if v['unit']==u] for u in dict.fromkeys(v['unit'] for v in med)]
    panels=[(rates,True),*((v,False) for v in by_unit)]
    panel_count=sum(bool(v) for v,_ in panels)+bool(monthly); heights=[max(2.4,.46*len(v)+.55) for v,_ in panels if v]+([3.2] if monthly else [])
    caption=fill(section['method'],125); variables='\n'.join(fill(', '.join(section['variables']),125,break_long_words=False).splitlines()); limits=[x['label'] for x in rows if x['stat']=='Not estimated / limitation'];
    summary='\n'.join(fill(s,125) for s in limits[:2]); testtext='\n'.join(fill(f"{v['label']}: {v['stat']}, n={v['n']}, p={v['p']:.3g}",125) for v in tests[:3]);
    text='Methods: '+caption+'\n\nExact source fields:\n'+variables+('\n\n'+testtext if testtext else '')+('\n\n'+summary if summary else '')
    capheight=max(2.1,.19*(len(text.splitlines())+2))
    fig,ax=plt.subplots(panel_count+1,1,figsize=(14,sum(heights)+capheight+1.25),gridspec_kw={'height_ratios':heights+[capheight]},layout='constrained'); ax=np.atleast_1d(ax); j=0
    for data, proportion in panels:
        if not data:continue
        a=ax[j];j+=1
        for i,v in enumerate(data):
            if 'estimate' in v:
                z=v['estimate']; lo=v['ci_low' if proportion else 'q1'];hi=v['ci_high' if proportion else 'q3'];a.errorbar(z,i,xerr=[[max(0,z-lo)],[max(0,hi-z)]],fmt='o',capsize=3)
            else:a.text(.01,i,'Not estimable',transform=a.get_yaxis_transform(),va='center')
        a.set_yticks(range(len(data)),[fill(v['label'],48)+f" (n={v.get('n',0)})" for v in data]); a.invert_yaxis();
        if proportion:
            from matplotlib.ticker import PercentFormatter
            a.set_xlim(-.025,1.025);a.xaxis.set_major_formatter(PercentFormatter(1));a.set_xlabel('Percentage with exact 95% CI')
            a.set_yticks(range(len(data)),[fill(v['label'],45)+f" ({v['k']}/{v['n']})" for v in data])
        else:a.set_xlabel('Median and IQR ('+data[0]['unit']+')');a.set_yticks(range(len(data)),[fill(v['label'],46)+f" [{v['unit']}; n={v['n']}]" for v in data])
    if monthly:
        a=ax[j];j+=1
        for k in dict.fromkeys(v['label'] for v in monthly):a.plot(range(1,13),[v['n'] for v in monthly if v['label']==k],marker='o',label=k.split(' | ')[0])
        a.set_xticks(range(1,13),list(calendar.month_abbr)[1:]);a.set_ylabel('Patient count');a.legend()
    ax[-1].axis('off'); ax[-1].text(.005,.98,text,transform=ax[-1].transAxes,ha='left',va='top',fontsize=8)
    fig.suptitle(section['id']+' | '+section['title']); fig.savefig(out/(section['id']+'.png'),dpi=150,bbox_inches='tight');plt.close(fig)


def write(report,out):
    out.mkdir(parents=True,exist_ok=True); allrows=[]; html=[]
    for s in report.sections:
        draw(s,out)
        for row in s['rows']:allrows.append(dict(question=s['id'],title=s['title'],source_fields='; '.join(s['variables']),methods=s['method'],**row))
        html.append(f"<li><a href='{s['id']}.png'>{s['id']} | {escape(s['title'])}</a></li>")
    pd.DataFrame(report.date_qc).to_csv(out/'date_qc.csv',index=False)
    pd.DataFrame(allrows).to_csv(out/'statistical_results.csv',index=False,encoding='utf-8-sig');
    (out/'index.html').write_text('<!doctype html><meta charset=utf-8><title>NTM analysis</title><h1>NTM statistical plan</h1><p>Exploratory; p-values are unadjusted for multiplicity. Figures and tables are local research outputs.</p><p><a href="statistical_results.csv">Full results CSV</a> | <a href="date_qc.csv">Date quality checks</a></p><ol>'+''.join(html)+'</ol>',encoding='utf-8')
    print(f'Generated {len(report.sections)} figures and statistical_results.csv. Open {out / "index.html"}')


def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('xlsx',type=Path,nargs='?',default=Path(__file__).resolve().parent/'IncidenceGeographicD_DATA_LABELS_2026-12-02_1502.xlsx'); parser.add_argument('--out-dir',type=Path); parser.add_argument('--workup-days',type=int,default=30); parser.add_argument('--literature-rate',type=float); parser.add_argument('--literature-source',default=''); a=parser.parse_args()
    if a.workup_days<0:parser.error('--workup-days must be nonnegative')
    if a.literature_rate is not None and (not 0<a.literature_rate<1 or not a.literature_source.strip()):parser.error('Provide a fixed benchmark between 0 and 1 and --literature-source.')
    write(run(*load(a.xlsx),a),a.out_dir or a.xlsx.resolve().parent/'ntm_plan_output')

if __name__=='__main__':main()
