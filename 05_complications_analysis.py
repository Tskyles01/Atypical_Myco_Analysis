"""Pediatric cervicofacial NTM complications, grouped by ENTIRE intervention course.


Place this file beside IncidenceGeographicD_DATA_2026-12-06_1834.csv.
Run: python 05_complications_analysis.py
Outputs: 05_complications_analysis/ (Excel, text, twenty-four PNG figures).


Course groups (mutually exclusive):
  - Antibiotics only: exactly one recorded intervention, type 2
  - Incomplete excision/biopsy only: exactly one recorded intervention, type 3
  - Complete excision only: exactly one recorded intervention, type 4
  - Multiple interventions: two or more recorded intervention instances, regardless of type
Observation only (one type-1 instance), and no intervention recorded are excluded
from the four-group comparisons, but remain in overall complication rates.
Repeated instances of the same intervention type count as multiple interventions.

Lymph node site analyses (figures 11-13, a/b/c): complications are patient-level
at last follow-up and are NOT attributable to a specific node; patients with
several sites are counted under each site. Sites are plotted in anatomic
order (IA -> VI, then parotid/parapharyngeal/retropharyngeal/submandibular/other).
Node locations come ONLY from surgical/pathology specimens (biop_loc___*);
physical-exam sites are not used. Frequency-adjusted analyses (figures 14-15, b/c) divide each site's
complication burden by how often that site was involved (see section notes).
"""
from pathlib import Path
import re
import textwrap
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import beta, fisher_exact, chi2_contingency
from statsmodels.stats.multitest import multipletests


HERE = Path(__file__).resolve().parent
DATA = HERE / 'IncidenceGeographicD_DATA_2026-12-06_1834.csv'
OUTDIR = HERE / '05_complications_analysis'
OUTDIR.mkdir(exist_ok=True)
EXCLUDE_NONE_OF_ABOVE = True


COMP = {'comp___1':'Medication side effects', 'comp___2':'Fistula',
        'comp___3':'Unsatisfactory scarring', 'comp___4':'Facial nerve weakness',
        'comp___5':"Frey's syndrome", 'any_comp':'Any complication'}
GROUPS = ['Antibiotics only', 'Incomplete excision/biopsy only',
          'Complete excision only', 'Multiple interventions']
INT = {1:'Observation', 2:'Antibiotics', 3:'Incomplete excision/biopsy', 4:'Complete excision'}
log = []
def report(*args):
    s = ' '.join(map(str,args)); print(s); log.append(s)


def cp_ci(k,n):
    if not n: return np.nan,np.nan
    return (0 if k==0 else beta.ppf(.025,k,n-k+1)*100,
            100 if k==n else beta.ppf(.975,k+1,n-k)*100)
def fmt(k,n):
    if not n: return '0/0'
    lo,hi=cp_ci(k,n)
    return f'{k}/{n} ({k/n*100:.1f}%; 95% CI {lo:.1f}-{hi:.1f})'
def test(tab):
    tab=tab.loc[tab.sum(axis=1)>0,tab.sum(axis=0)>0]
    if min(tab.shape)<2: return np.nan,'Not testable'
    if tab.shape==(2,2): return fisher_exact(tab.to_numpy())[1],"Fisher's exact"
    _,p,_,exp=chi2_contingency(tab.to_numpy())
    return p,'Chi-square'+(' (sparse expected counts; interpret cautiously)' if (exp<5).mean()>.2 else '')


# Do not treat dates or arbitrary numbers inside notes as durations.
NUM = r'(?:\d+(?:\.\d+)?|\.\d+|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)'
UNIT = r'(?:days?|weeks?|wks?|months?|mos?|mons?|mths?|years?|yrs?|day|wk|week|mo|month|yr|year|d|w|m|y)'
DURATION_RE = re.compile(rf'(?<![\w/])({NUM})\s*(?:-|to\s+)?({NUM})?\s*({UNIT})\b',re.I)
WORDS={'one':1,'two':2,'three':3,'four':4,'five':5,'six':6,'seven':7,
       'eight':8,'nine':9,'ten':10,'eleven':11,'twelve':12}
def parse_months(s):
    if pd.isna(s) or not str(s).strip(): return np.nan,'blank'
    t=str(s).lower().strip()
    if re.fullmatch(r'\s*[<>~≈≤≥]?\s*(?:\d+(?:\.\d+)?|\.\d+)\s*',t):
        return float(re.search(r'\d+(?:\.\d+)?|\.\d+',t).group()),'unitless (assumed months)'
    t=re.sub(r'\b(?:approximately|approx\.?|about|around|roughly|nearly|less than|more than|under|over|up to|at least)\b',' ',t)
    t=re.sub(r'[<>~≈≤≥]',' ',t)
    matches=list(DURATION_RE.finditer(t))
    if not matches: return np.nan,'not codable'
    def value(v): return float(WORDS[v] if v in WORDS else v)
    total=0.0
    for m in matches:
        v=value(m.group(1))
        if m.group(2): v=(v+value(m.group(2)))/2
        u=m.group(3).lower()
        if u.startswith(('day','d')): factor=1/30.44
        elif u.startswith(('week','wk','w')): factor=7/30.44
        elif u.startswith(('year','yr','y')): factor=12
        else: factor=1
        total+=v*factor
    return total,'parsed'


if not DATA.exists(): raise FileNotFoundError(f'CSV not found: {DATA}')
d=pd.read_csv(DATA,low_memory=False)
d['record_id']=d['record_id'].astype(str)
base=d[d['redcap_repeat_instrument'].isna()].drop_duplicates('record_id').copy()
report('Non-repeating patient records:',len(base))
if EXCLUDE_NONE_OF_ABOVE:
    inc=[col for col in base if col.startswith('inclusion_criteria___') and col!='inclusion_criteria___10']
    none=pd.to_numeric(base['inclusion_criteria___10'],errors='coerce').eq(1)
    others=base[inc].apply(pd.to_numeric,errors='coerce').fillna(0).sum(axis=1).eq(0)
    report('Excluded: only None of the above inclusion criterion:',int((none&others).sum()))
    base=base.loc[~(none&others)].copy()


# Assign exactly one course group per patient from ALL repeat intervention instances.
iv=d.loc[d['redcap_repeat_instrument'].eq('interventionsmanagement'),
         ['record_id','redcap_repeat_instance','int_type']].copy()
iv['int_type']=pd.to_numeric(iv['int_type'],errors='coerce')
iv=iv.loc[iv['int_type'].isin([1,2,3,4])].copy()
iv=iv.drop_duplicates(['record_id','redcap_repeat_instance'])
course=iv.groupby('record_id').agg(n_interventions=('int_type','size'),
                                    intervention_types=('int_type',lambda x:'; '.join(INT[int(v)] for v in x)))
def assign(row):
    if pd.isna(row['n_interventions']): return 'No intervention recorded'
    if row['n_interventions']>=2: return 'Multiple interventions'
    types=row['intervention_types']
    return {'Observation':'Observation only','Antibiotics':'Antibiotics only',
            'Incomplete excision/biopsy':'Incomplete excision/biopsy only',
            'Complete excision':'Complete excision only'}.get(types,'No intervention recorded')
base=base.merge(course,left_on='record_id',right_index=True,how='left')
base['course_group']=base.apply(assign,axis=1)
base['n_interventions']=base['n_interventions'].fillna(0).astype(int)
course_list=base[['record_id','n_interventions','intervention_types','course_group','followup']].copy()
report('\n=== ENTIRE TREATMENT COURSE GROUPS (all eligible patients) ===')
report(base['course_group'].value_counts().to_string())


# Last-follow-up complication fields are patient-level, not linked to individual procedures.
fu=base['followup'].map({1:'Had follow-up',0:'No follow-up'}).fillna('Follow-up missing')
fu_tab=fu.value_counts().rename_axis('Status').reset_index(name='n')
fu_tab['%']=(100*fu_tab['n']/len(base)).round(1)
c=base.loc[pd.to_numeric(base['followup'],errors='coerce').eq(1)].copy()
for v in list(COMP)[:-1]: c[v]=pd.to_numeric(c[v],errors='coerce')
c['any_comp']=(c[list(COMP)[:-1]].fillna(0).sum(axis=1)>0).astype(int)
N=len(c)
report('\nFollow-up patients (complication denominator):',N)
report('Note: complications recorded at last follow-up, any time during treatment; not attributable to individual interventions.')


rows=[]
for v,label in COMP.items():
    k=int(c[v].fillna(0).eq(1).sum()); lo,hi=cp_ci(k,N)
    rows.append({'Complication':label,'n':k,'N':N,'%':round(100*k/N,1) if N else np.nan,
                 '95% CI low':lo,'95% CI high':hi,'n (%; 95% CI)':fmt(k,N)})
overall=pd.DataFrame(rows)
report('\n=== OVERALL COMPLICATION RATES ===\n'+overall.to_string(index=False))


fn=c.loc[c['comp___4'].eq(1)].copy(); nf=len(fn)
fn['type']=pd.to_numeric(fn['comp_fnd'],errors='coerce').map({1:'Permanent',2:'Transient'}).fillna('Not specified')
fnd=pd.DataFrame([{'Type':t,'n':int(fn['type'].eq(t).sum()),'N':nf,
                   'n (%; 95% CI)':fmt(int(fn['type'].eq(t).sum()),nf)}
                  for t in ['Permanent','Transient','Not specified']])
tr=fn.loc[pd.to_numeric(fn['comp_fnd'],errors='coerce').eq(2)].copy()
parsed=tr['comp_fnd_trans'].apply(parse_months)
tr['months']=[a for a,b in parsed]; tr['parse_note']=[b for a,b in parsed]
dur_list=tr[['record_id','course_group','comp_fnd_trans','months','parse_note']].copy()
dur_list['months']=dur_list['months'].round(2)
def desc(s):
    return f'n={len(s)}, median {s.median():.2f}, IQR {s.quantile(.25):.2f}-{s.quantile(.75):.2f}, range {s.min():.2f}-{s.max():.2f} months' if len(s) else 'n=0'
dur_sum=pd.DataFrame([{'Set':'Explicit units','Summary':desc(tr.loc[tr['parse_note'].eq('parsed'),'months'])},
                      {'Set':'All codable','Summary':desc(tr['months'].dropna())},
                      {'Set':'Not codable','Summary':f"{tr['months'].isna().sum()} of {len(tr)}"}])
nc=tr.loc[tr['months'].isna(),['record_id','course_group','comp_fnd_trans','parse_note']].copy()
nc['comp_fnd_trans']=nc['comp_fnd_trans'].fillna('(blank)')
report('\n=== TRANSIENT FACIAL NERVE DURATION ===\n'+dur_sum.to_string(index=False))
report('\n=== UNCODABLE RESPONSES ===\n'+nc.to_string(index=False))


# Four-group comparison; exclude observation-only and missing interventions.
cg=c.loc[c['course_group'].isin(GROUPS)].copy()
active=[g for g in GROUPS if cg['course_group'].eq(g).any()]
report('\n=== FOUR-GROUP COMPARISON ===')
report('Comparison N:',len(cg),' | observation only excluded:',int(c['course_group'].eq('Observation only').sum()),
       '| no intervention excluded:',int(c['course_group'].eq('No intervention recorded').sum()))
rows=[]
for v,label in COMP.items():
    r={'Complication':label}
    for g in GROUPS:
        sub=cg.loc[cg['course_group'].eq(g)]
        r[f'{g} (N={len(sub)})']=fmt(int(sub[v].fillna(0).eq(1).sum()),len(sub))
    tab=pd.crosstab(cg['course_group'],cg[v].fillna(0).eq(1).astype(int)).reindex(index=active,columns=[0,1],fill_value=0)
    pv,tn=test(tab)
    r['p (overall)']=pv; r['Test']=tn
    rows.append(r)
bygrp=pd.DataFrame(rows)
report(bygrp.to_string(index=False))


# Pairwise vs complete-excision-only, Holm correction within each outcome.
pw=[]; ref='Complete excision only'
if ref in active:
    for v,label in COMP.items():
        recs=[]; ps=[]
        for g in active:
            if g==ref: continue
            sub=cg.loc[cg['course_group'].isin([g,ref])]
            tab=pd.crosstab(sub['course_group'],sub[v].fillna(0).eq(1).astype(int)).reindex(index=[g,ref],columns=[1,0],fill_value=0)
            odds,pv=fisher_exact(tab.to_numpy())
            recs.append({'Complication':label,'Comparison':f'{g} vs {ref}',
                         'OR (Fisher)':odds,'p raw':pv})
            ps.append(pv)
        if ps:
            for rec,padj in zip(recs,multipletests(ps,method='holm')[1]):
                rec['p Holm']=padj; pw.append(rec)
pw=pd.DataFrame(pw,columns=['Complication','Comparison','OR (Fisher)','p raw','p Holm'])
fn_g=pd.crosstab(fn['course_group'],fn['type'])


plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
def save(fig,name):
    fig.tight_layout(); fig.savefig(OUTDIR/name,dpi=300,bbox_inches='tight'); plt.close(fig)
    report('Saved:',name)


fig,ax=plt.subplots(figsize=(6,3.5))
ax.bar(range(len(fu_tab)),fu_tab['n'],color='#4C72B0')
for i,row in fu_tab.iterrows(): ax.text(i,row['n'],f"{row['n']} ({row['%']}%)",ha='center',va='bottom')
ax.set_xticks(range(len(fu_tab)),fu_tab['Status']); ax.set_ylabel('Patients (n)')
ax.set_title(f'Follow-up status (N={len(base)})'); save(fig,'fig1_followup_status.png')


fig,ax=plt.subplots(figsize=(8,4)); o=overall.iloc[::-1]
ax.barh(o['Complication'],o['%'],xerr=[o['%']-o['95% CI low'],o['95% CI high']-o['%']],capsize=4,color='#4C72B0')
for i,(_,row) in enumerate(o.iterrows()): ax.text(row['95% CI high']+1,i,f"{int(row['n'])}/{N}",va='center')
ax.set_xlim(0,110); ax.set_xlabel('Patients with complication (%), exact 95% CI')
ax.set_title(f'Overall complication rates (N={N})'); save(fig,'fig2_overall_complication_rates.png')


fig,ax=plt.subplots(figsize=(6,3.5))
ax.bar(range(len(fnd)),fnd['n'],color=['#C44E52','#55A868','#999999'])
ax.set_xticks(range(len(fnd)),fnd['Type']); ax.set_ylabel('Patients (n)')
ax.set_title(f'Facial nerve weakness type (N={nf})'); save(fig,'fig3_facial_nerve_type.png')


fig,ax=plt.subplots(figsize=(7,3.5))
dd=tr.dropna(subset=['months']).sort_values('months').reset_index(drop=True)
if len(dd):
    units=dd['parse_note'].eq('parsed')
    ax.scatter(dd.index[units],dd.loc[units,'months'],label='Explicit units',color='#4C72B0')
    ax.scatter(dd.index[~units],dd.loc[~units,'months'],label='Assumed months',facecolors='none',edgecolors='#4C72B0')
    ax.axhline(dd['months'].median(),ls='--',color='gray',label=f"Median {dd['months'].median():.2f} mo")
    ax.legend(frameon=False,fontsize=8)
ax.set_xticks([]); ax.set_xlabel('Patients (sorted)'); ax.set_ylabel('Months')
ax.set_title(f'Transient facial nerve weakness (n={len(dd)} codable of {len(tr)})')
save(fig,'fig4_transient_FN_duration.png')


# Figure 5: new mutually exclusive full-course groups.
fig,ax=plt.subplots(figsize=(12,6))
colors=['#4C72B0','#DD8452','#55A868','#8172B2']
x=np.arange(len(COMP)); width=.8/len(GROUPS)
for j,g in enumerate(GROUPS):
    sub=cg.loc[cg['course_group'].eq(g)]; n=len(sub)
    ks=[int(sub[v].fillna(0).eq(1).sum()) for v in COMP]
    pc=np.array([100*k/n if n else 0 for k in ks])
    bounds=[cp_ci(k,n) for k in ks]
    err=np.array([[p-lo if n else 0 for p,(lo,hi) in zip(pc,bounds)],
                  [hi-p if n else 0 for p,(lo,hi) in zip(pc,bounds)]])
    ax.bar(x+(j-1.5)*width,pc,width,yerr=err,capsize=2,color=colors[j],
           label=f'{g} (n={n})',error_kw={'elinewidth':.8})
for i,pv in enumerate(bygrp['p (overall)']):
    if pd.notna(pv): ax.text(i,102,'p<0.001' if pv<.001 else f'p={pv:.3f}',ha='center',fontsize=8)
ax.set_xticks(x,list(COMP.values()),rotation=12)
ax.set_ylim(0,108); ax.set_ylabel('Patients with complication (%), exact 95% CI')
ax.set_title('Complications by entire treatment course (observation-only excluded)')
ax.legend(frameon=False,fontsize=8,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.19))
save(fig,'fig5_complications_by_treatment_course.png')


fig,ax=plt.subplots(figsize=(9,4))
for i,g in enumerate(GROUPS[::-1]):
    sub=cg.loc[cg['course_group'].eq(g)]; n=len(sub); k=int(sub['any_comp'].sum())
    pc=100*k/n if n else 0; lo,hi=cp_ci(k,n)
    ax.barh(i,pc,xerr=[[pc-lo if n else 0],[hi-pc if n else 0]],capsize=4,color=colors[GROUPS.index(g)])
    ax.text((hi if n else 0)+1,i,f'{k}/{n} ({pc:.1f}%)',va='center',fontsize=9)
ax.set_yticks(range(len(GROUPS)),GROUPS[::-1]); ax.set_xlim(0,115)
ax.set_xlabel('Any complication (%), exact 95% CI')
ax.set_title('Any complication by entire treatment course')
save(fig,'fig6_any_complication_by_treatment_course.png')


fig,ax=plt.subplots(figsize=(12,max(2.5,1.1+0.75*len(nc))))
ax.axis('off')
if len(nc):
    cells=[[r,textwrap.fill(str(txt),95),note] for r,txt,note in
           zip(nc['record_id'],nc['comp_fnd_trans'],nc['parse_note'])]
    tb=ax.table(cellText=cells,colLabels=['Record ID','Uncodable response','Reason'],
                colWidths=[.12,.72,.16],loc='upper center',cellLoc='left')
    tb.auto_set_font_size(False);tb.set_fontsize(8);tb.scale(1,2)
    for (r,col),cell in tb.get_celld().items():
        if r==0:cell.set_facecolor('#DDDDDD');cell.set_text_props(weight='bold')
else:ax.text(.5,.5,'All durations coded',ha='center')
ax.set_title(f'Transient facial nerve duration: not codable (n={len(nc)} of {len(tr)})')
save(fig,'fig7_FN_duration_not_codable.png')



# ============================================================
# ADDITIONAL CLINICALLY FOCUSED ANALYSES
# ============================================================
full_iv = d.loc[d['redcap_repeat_instrument'].eq('interventionsmanagement'),
                ['record_id','redcap_repeat_instance','int_type','int_dt']].copy()
full_iv['int_type'] = pd.to_numeric(full_iv['int_type'], errors='coerce')
full_iv = full_iv[full_iv['int_type'].isin([1,2,3,4])].drop_duplicates(
    ['record_id','redcap_repeat_instance']).copy()
full_iv['int_dt_parsed'] = pd.to_datetime(full_iv['int_dt'], errors='coerce')


def definitive_group(types):
    types=set(types)
    if 4 in types: return 'Complete excision (ever)'
    if 3 in types: return 'Incomplete excision/biopsy; no complete excision'
    if 2 in types: return 'Antibiotics; no surgery/biopsy'
    if 1 in types: return 'Observation only'
    return 'No recorded intervention'


type_lists=full_iv.groupby('record_id')['int_type'].agg(list)
base['definitive_group']=base['record_id'].map(
    lambda rid: definitive_group(type_lists.get(rid, [])))
c['definitive_group']=c['record_id'].map(
    lambda rid: definitive_group(type_lists.get(rid, [])))
def_order=['Complete excision (ever)',
           'Incomplete excision/biopsy; no complete excision',
           'Antibiotics; no surgery/biopsy','Observation only',
           'No recorded intervention']


def rates_for_groups(frame, group_col, group_order):
    rows=[]
    for g in group_order:
        sub=frame.loc[frame[group_col].eq(g)]
        n=len(sub)
        for v,label in COMP.items():
            k=int(sub[v].fillna(0).eq(1).sum())
            lo,hi=cp_ci(k,n)
            rows.append({'Group':g,'Complication':label,'n':k,'N':n,
                         'Rate (%)':100*k/n if n else np.nan,
                         '95% CI low':lo,'95% CI high':hi,'n (%; 95% CI)':fmt(k,n)})
    return pd.DataFrame(rows)


def compare_groups(frame, col, groups):
    rows=[]
    for v,label in COMP.items():
        tab=pd.crosstab(frame[col],frame[v].fillna(0).eq(1).astype(int)).reindex(
            index=groups,columns=[0,1],fill_value=0)
        pv,method=test(tab)
        rows.append({'Complication':label,'p (overall)':pv,'Test':method})
    return pd.DataFrame(rows)


def grouped_plot(rates, groups, filename, title, tests=None):
    fig,ax=plt.subplots(figsize=(12,6))
    x=np.arange(len(COMP)); width=.82/max(len(groups),1)
    palette=['#4C72B0','#DD8452','#55A868','#8172B2','#999999']
    for j,g in enumerate(groups):
        r=rates.loc[rates['Group'].eq(g)].set_index('Complication').reindex(list(COMP.values()))
        vals=r['Rate (%)'].fillna(0).to_numpy()
        lo=r['95% CI low'].fillna(0).to_numpy()
        hi=r['95% CI high'].fillna(0).to_numpy()
        ax.bar(x+(j-(len(groups)-1)/2)*width,vals,width,
               yerr=np.array([np.maximum(0,vals-lo),np.maximum(0,hi-vals)]),
               color=palette[j],capsize=2,label=f'{g} (n={int(r["N"].iloc[0])})')
    ax.set_xticks(x,list(COMP.values()),rotation=12)
    ax.set_ylim(0,110);ax.set_ylabel('Patients with complication (%), exact 95% CI')
    if tests is not None:
        for i, label in enumerate(COMP.values()):
            found=tests.loc[tests['Complication'].eq(label),'p (overall)']
            if len(found) and pd.notna(found.iloc[0]):
                pv=float(found.iloc[0])
                ax.text(i,103,'p<0.001' if pv<.001 else f'p={pv:.3f}',
                        ha='center',va='center',fontsize=9)
    ax.set_title(title)
    ax.legend(frameon=False,fontsize=8,ncol=2,loc='upper center',bbox_to_anchor=(.5,-.2))
    save(fig,filename)


# Analysis 1: descriptive complications by most definitive treatment.
def_rates=rates_for_groups(c,'definitive_group',def_order)
def_tests=compare_groups(c,'definitive_group',def_order[:3])
report('\n=== ANALYSIS 1: DEFINITIVE TREATMENT (DESCRIPTIVE) ===')
report(def_rates.to_string(index=False))
grouped_plot(def_rates,def_order[:3],
             'fig8_complications_by_definitive_treatment.png',
             'Complications by most definitive treatment (descriptive)')


# Analysis 2: complete excision patients: prior biopsy vs no prior biopsy.
exc=full_iv.loc[full_iv['int_type'].eq(4)].copy()
first_exc=exc.groupby('record_id')['int_dt_parsed'].min()
biopsy=full_iv.loc[full_iv['int_type'].eq(3)].copy()
biopsy_dates=biopsy.groupby('record_id')['int_dt_parsed'].agg(list)
abx=full_iv.loc[full_iv['int_type'].eq(2)].copy()
abx_dates=abx.groupby('record_id')['int_dt_parsed'].agg(list)


def exposure_before(rid, dates_by_id):
    if rid not in dates_by_id.index: return 'No recorded exposure'
    exdate=first_exc.get(rid,pd.NaT)
    dates=dates_by_id.get(rid,[])
    if pd.isna(exdate) or any(pd.isna(v) for v in dates):
        return 'Timing indeterminate'
    if any(v < exdate for v in dates): return 'Prior exposure'
    if any(v == exdate for v in dates): return 'Same-day; order unknown'
    return 'No prior exposure (later only)'


exc_c=c.loc[c['record_id'].isin(exc['record_id'])].copy()
exc_c['prior_biopsy_status']=exc_c['record_id'].map(
    lambda rid: exposure_before(rid,biopsy_dates))
exc_c['prior_antibiotic_status']=exc_c['record_id'].map(
    lambda rid: exposure_before(rid,abx_dates))
exc_c['prior_biopsy_group']=exc_c['prior_biopsy_status'].map(
    {'Prior exposure':'Prior biopsy',
     'No recorded exposure':'No prior biopsy',
     'No prior exposure (later only)':'No prior biopsy'}).fillna('Timing indeterminate')
def count_prior(rid):
    exdate=first_exc.get(rid,pd.NaT)
    rows=full_iv.loc[full_iv['record_id'].eq(rid)]
    if pd.isna(exdate) or rows['int_dt_parsed'].isna().any(): return np.nan
    return int((rows['int_dt_parsed'] < exdate).sum())
exc_c['n_interventions_before_excision']=exc_c['record_id'].map(count_prior)
exc_c['first_complete_excision_date']=exc_c['record_id'].map(first_exc)
exc_c['initial_presentation_date']=pd.to_datetime(exc_c['physpresent_dt'],errors='coerce')
exc_c['days_presentation_to_excision']=(
    exc_c['first_complete_excision_date']-exc_c['initial_presentation_date']).dt.days
exc_c.loc[exc_c['days_presentation_to_excision']<0,'days_presentation_to_excision']=np.nan


biopsy_groups=['No prior biopsy','Prior biopsy']
biopsy_rates=rates_for_groups(exc_c.loc[exc_c['prior_biopsy_group'].isin(biopsy_groups)],
                             'prior_biopsy_group',biopsy_groups)
biopsy_tests=compare_groups(exc_c.loc[exc_c['prior_biopsy_group'].isin(biopsy_groups)],
                           'prior_biopsy_group',biopsy_groups)
report('\n=== ANALYSIS 2: COMPLETE EXCISION, PRIOR BIOPSY ===')
report(exc_c['prior_biopsy_group'].value_counts(dropna=False).to_string())
report(biopsy_rates.to_string(index=False))
report(biopsy_tests.to_string(index=False))
grouped_plot(biopsy_rates,biopsy_groups,
             'fig9_complete_excision_prior_biopsy.png',
             'Complications after complete excision by prior biopsy history', biopsy_tests)


# Analysis 3: treatment history among complete-excision patients.
abx_groups=['No prior antibiotics','Prior antibiotics']
exc_c['prior_antibiotic_group']=exc_c['prior_antibiotic_status'].map(
    {'Prior exposure':'Prior antibiotics',
     'No recorded exposure':'No prior antibiotics',
     'No prior exposure (later only)':'No prior antibiotics'}).fillna('Timing indeterminate')
abx_rates=rates_for_groups(exc_c.loc[exc_c['prior_antibiotic_group'].isin(abx_groups)],
                          'prior_antibiotic_group',abx_groups)
abx_tests=compare_groups(exc_c.loc[exc_c['prior_antibiotic_group'].isin(abx_groups)],
                        'prior_antibiotic_group',abx_groups)
report('\n=== ANALYSIS 3: COMPLETE EXCISION, PRIOR ANTIBIOTICS ===')
report(exc_c['prior_antibiotic_group'].value_counts(dropna=False).to_string())
report(abx_rates.to_string(index=False))
report(abx_tests.to_string(index=False))
grouped_plot(abx_rates,abx_groups,
             'fig10_complete_excision_prior_antibiotics.png',
             'Complications after complete excision by prior antibiotic history', abx_tests)


history_summary=exc_c[['record_id','prior_biopsy_status','prior_antibiotic_status',
                       'prior_biopsy_group','prior_antibiotic_group',
                       'n_interventions_before_excision','first_complete_excision_date',
                       'initial_presentation_date','days_presentation_to_excision',
                       'comp___1','comp___2','comp___3','comp___4','comp___5','any_comp']].copy()


count_summary=exc_c.groupby('n_interventions_before_excision',dropna=False).agg(
    n=('record_id','size'),any_complications=('any_comp','sum'),
    median_days_to_excision=('days_presentation_to_excision','median')).reset_index()
count_summary['Any complication (%)']=100*count_summary['any_complications']/count_summary['n']


fn_exc=exc_c.loc[exc_c['comp___4'].eq(1)].copy()
fn_exc['fn_type']=pd.to_numeric(fn_exc['comp_fnd'],errors='coerce').map(
    {1:'Permanent',2:'Transient'}).fillna('Unspecified')
fn_exc['fn_months']=fn_exc['comp_fnd_trans'].apply(lambda s:parse_months(s)[0])
fn_detail=fn_exc[['record_id','prior_biopsy_group','prior_antibiotic_group',
                  'fn_type','comp_fnd_trans','fn_months']].copy()



# ============================================================
# FIGURES 5b/6b: specific combination categories
# FIGURES 5c/6c: most definitive treatment categories
# ============================================================
COMBO_ORDER = [
    'Complete excision only',
    'Antibiotics + complete excision',
    'Biopsy/incomplete + complete excision',
    'Biopsy/incomplete without complete excision',
    'Antibiotics without surgery',
]
DEFINITIVE_ORDER = [
    'Complete excision',
    'Biopsy/incomplete excision (no complete excision)',
    'Antibiotics without surgery',
]


def combination_group(types):
    active = set(int(x) for x in types) - {1}
    if not active: return 'Observation only / no active treatment'
    if 4 in active:
        if 3 in active: return COMBO_ORDER[2]
        if 2 in active: return COMBO_ORDER[1]
        return COMBO_ORDER[0]
    if 3 in active: return COMBO_ORDER[3]
    if 2 in active: return COMBO_ORDER[4]
    return 'Unclassified'


def definitive_group_new(types):
    active = set(int(x) for x in types) - {1}
    if 4 in active: return DEFINITIVE_ORDER[0]
    if 3 in active: return DEFINITIVE_ORDER[1]
    if 2 in active: return DEFINITIVE_ORDER[2]
    return 'Observation only / no active treatment'


c['combination_group'] = c['record_id'].map(
    lambda rid: combination_group(type_lists.get(rid, [])))
c['definitive_group_new'] = c['record_id'].map(
    lambda rid: definitive_group_new(type_lists.get(rid, [])))


def make_two_figures(column, order, suffix, description):
    eligible = c.loc[c[column].isin(order)].copy()
    rates = rates_for_groups(eligible, column, order)
    tests = compare_groups(eligible, column, order)
    grouped_plot(rates, order,
        f'fig5{suffix}_complications_{description}.png',
        f'Complications by {description.replace("_", " ")}', tests)
    fig, ax = plt.subplots(figsize=(10, max(4, len(order)*0.85)))
    palette=['#4C72B0','#DD8452','#55A868','#8172B2','#C44E52']
    for i,group in enumerate(order[::-1]):
        sub=eligible.loc[eligible[column].eq(group)]
        n=len(sub); k=int(sub['any_comp'].eq(1).sum())
        pc=100*k/n if n else 0
        lo,hi=cp_ci(k,n)
        ax.barh(i,pc,color=palette[order.index(group)],
                xerr=[[pc-lo if n else 0],[hi-pc if n else 0]],capsize=4)
        ax.text((hi if n else 0)+1,i,f'{k}/{n} ({pc:.1f}%)',va='center',fontsize=9)
    ax.set_yticks(range(len(order)),order[::-1])
    ax.set_xlim(0,116)
    ax.set_xlabel('Any complication (%), exact 95% CI')
    pval=tests.loc[tests['Complication'].eq('Any complication'),'p (overall)'].iloc[0]
    label='not testable' if pd.isna(pval) else ('p<0.001' if pval<.001 else f'p={pval:.3f}')
    ax.set_title(f'Any complication by {description.replace("_", " ")} ({label})')
    save(fig,f'fig6{suffix}_any_complication_{description}.png')
    report(f'\n=== FIGURES 5{suffix}/6{suffix}: {description} ===')
    report('N =',len(eligible),'Excluded observation-only / no active treatment =',len(c)-len(eligible))
    report(rates.to_string(index=False))
    report(tests.to_string(index=False))
    return rates,tests,eligible[['record_id',column]].copy()


combo_rates,combo_tests,combo_assign=make_two_figures(
    'combination_group',COMBO_ORDER,'b','treatment_combinations')
definitive_rates_c,definitive_tests_c,definitive_assign=make_two_figures(
    'definitive_group_new',DEFINITIVE_ORDER,'c','most_definitive_treatment')



# ============================================================
# LYMPH NODE LOCATION vs COMPLICATIONS (figures 11-13, a/b/c)
# ============================================================
# Complications are patient-level at last follow-up, not node-specific.
# A patient with several sites counts under EACH site (rates overlap).
# Sources:
#   (physical-exam sites, lymph___*, are intentionally NOT used)
#   b = surgically sampled sites, biopsy/incomplete OR complete excision (biop_loc___*, int_type 3/4)
#   c = sites removed by complete excision only (biop_loc___*, int_type 4)
# Denominator: follow-up patients with >=1 documented site in that source.
# p-values: unadjusted Fisher's exact, patients with the site vs documented patients without it
# (no multiple-comparison correction; interpret as exploratory).
EXAM_SITES={'lymph___1a':'Level IA','lymph___1b':'Level IB','lymph___2a':'Level IIA',
            'lymph___2b':'Level IIB','lymph___3':'Level III','lymph___4':'Level IV',
            'lymph___5':'Level V','lymph___6':'Parotid','lymph___7':'Parapharyngeal',
            'lymph___8':'Retropharyngeal'}
SURG_SITES={f'biop_loc___{k}':v for k,v in {1:'Level IA',2:'Level IB',3:'Level IIA',
            4:'Level IIB',5:'Level III',6:'Level IV',7:'Level VA',8:'Level VB',9:'Level VI',
            10:'Parotid',11:'Parapharyngeal',12:'Submandibular gland',99:'Other'}.items()}

ANAT_ORDER=['Level IA','Level IB','Level IIA','Level IIB','Level III','Level IV',
            'Level V','Level VA','Level VB','Level VI','Parotid','Parapharyngeal',
            'Retropharyngeal','Submandibular gland','Other']
def anat(df):
    # Sort rows in anatomic order; first row = most superior (Level IA).
    k=df['Site'].map({s:i for i,s in enumerate(ANAT_ORDER)})
    return df.assign(_o=k).sort_values('_o').drop(columns='_o').reset_index(drop=True)

fnd_code=pd.to_numeric(c['comp_fnd'],errors='coerce')
fn_yes=c['comp___4'].eq(1)
c['fn_cat']=np.select([fn_yes&fnd_code.eq(1),fn_yes&fnd_code.eq(2),fn_yes],
                      ['Permanent','Transient','Unspecified'],'None')
c['fn_perm']=c['fn_cat'].eq('Permanent').astype(int)
c['fn_trans']=c['fn_cat'].eq('Transient').astype(int)
OUTS={**COMP,'fn_perm':'FN weakness - permanent','fn_trans':'FN weakness - transient'}


def site_flags(cols,int_types=None):
    missing=[x for x in cols if x not in d.columns]
    if missing: report('WARNING missing columns:',missing)
    rows=d.copy()
    if int_types is not None:
        rows=rows.loc[rows['redcap_repeat_instrument'].eq('interventionsmanagement')]
        rows=rows.loc[pd.to_numeric(rows['int_type'],errors='coerce').isin(int_types)]
    cols=[x for x in cols if x in rows.columns]
    f=rows[['record_id']+cols].copy()
    f[cols]=f[cols].apply(pd.to_numeric,errors='coerce').fillna(0).eq(1).astype(int)
    return f.groupby('record_id')[cols].max()


def plabel(p): return '' if pd.isna(p) else ('p<0.001' if p<.001 else f'p={p:.3f}')


def site_analysis(flags,sites,tag,source):
    cols=[k for k in sites if k in flags.columns]
    pts=c.drop(columns=cols,errors='ignore').merge(flags[cols],left_on='record_id',right_index=True,how='inner')
    pts=pts.loc[pts[cols].sum(axis=1)>0].copy()
    report(f'\n=== LOCATION SOURCE {tag}: {source} ===')
    report(f'Follow-up patients with >=1 documented site: {len(pts)} of {len(c)} '
           f'(not documented/not applicable: {len(c)-len(pts)})')
    report(f"Multi-site patients: {int((pts[cols].sum(axis=1)>1).sum())} (counted under every site)")
    n_perm=int(pts['fn_perm'].sum()); n_trans=int(pts['fn_trans'].sum())
    n_any=int(pts['any_comp'].sum())
    rows=[]
    for col in cols:
        has=pts[col].eq(1); n=int(has.sum())
        if n==0: continue
        r={'Site':sites[col],'N with site':n,'Small N (<10)':'Yes' if n<10 else ''}
        for v,lab in OUTS.items():
            k=int(pts.loc[has,v].eq(1).sum()); lo,hi=cp_ci(k,n)
            k0=int(pts.loc[~has,v].eq(1).sum()); n0=int((~has).sum())
            r[f'{lab} n']=k; r[f'{lab} %']=100*k/n
            r[f'{lab} CI low']=lo; r[f'{lab} CI high']=hi
            r[f'{lab} (n/N, %, 95% CI)']=fmt(k,n)
            r[f'{lab} p raw']=fisher_exact([[k,n-k],[k0,n0-k0]])[1] if n0 else np.nan
        r['FN unspecified n']=int(pts.loc[has,'fn_cat'].eq('Unspecified').sum())
        r['Share of permanent FN cases']=fmt(r['FN weakness - permanent n'],n_perm)
        r['Share of transient FN cases']=fmt(r['FN weakness - transient n'],n_trans)
        r['Share of any-complication cases']=fmt(r['Any complication n'],n_any)
        rows.append(r)
    res=pd.DataFrame(rows)
    if res.empty:
        report('No documented sites; skipped.'); return res
    res=anat(res)
    # ---- Frequency adjustment ----
    # Raw counts favor commonly infected sites. Two adjustments:
    #  (1) rate per involved patient (k/N with site) - already in '%' columns;
    #  (2) observed/expected (O/E) ratio = site's share of complication cases
    #      divided by site's share of documented patients
    #      = site rate / overall rate in documented patients.
    #      O/E 1.0 = complications occur exactly as often as the site is involved;
    #      >1 = over-represented; <1 = under-represented. 95% CI = exact CI of the
    #      site rate divided by the overall rate (overall rate treated as fixed).
    Ntot=len(pts)
    res['Site frequency (% of documented pts)']=100*res['N with site']/Ntot
    for v,lab in OUTS.items():
        K=int(pts[v].eq(1).sum()); base_rate=K/Ntot if Ntot else np.nan
        res[f'{lab} total cases']=K
        if K==0:
            res[f'{lab} O/E']=np.nan; res[f'{lab} O/E CI low']=np.nan; res[f'{lab} O/E CI high']=np.nan
            continue
        res[f'{lab} O/E']=(res[f'{lab} %']/100)/base_rate
        res[f'{lab} O/E CI low']=(res[f'{lab} CI low']/100)/base_rate
        res[f'{lab} O/E CI high']=(res[f'{lab} CI high']/100)/base_rate
    # No multiple-comparison correction: all site p-values are UNADJUSTED Fisher's exact.

    show=res[['Site','N with site','Any complication (n/N, %, 95% CI)','Any complication p raw',
              'FN weakness - permanent n','FN weakness - transient n','FN unspecified n',
              'Share of permanent FN cases','Share of transient FN cases']]
    report(show.to_string(index=False))
    for lab,key in [('Permanent FN','FN weakness - permanent'),
                    ('Transient FN','FN weakness - transient'),
                    ('Any complication','Any complication')]:
        byn=res.sort_values([f'{key} n',f'{key} %'],ascending=False).head(3)
        byr=res.loc[res['N with site']>=10].sort_values(f'{key} %',ascending=False).head(3)
        report(f'{lab} - most cases: '+'; '.join(f"{s} {k}/{n}" for s,k,n in
               zip(byn['Site'],byn[f'{key} n'],byn['N with site'])))
        report(f'{lab} - highest rate (sites N>=10): '+('; '.join(
               f"{s} {p:.1f}% ({plabel(h)})" for s,p,h in
               zip(byr['Site'],byr[f'{key} %'],byr[f'{key} p raw'])) or 'none'))
    for v,lab in COMP.items():
        if v=='any_comp': continue
        top=res.sort_values(f'{lab} n',ascending=False).iloc[0]
        if top[f'{lab} n']>0:
            report(f"{lab}: most cases at {top['Site']} ({top[f'{lab} (n/N, %, 95% CI)']})")

    report(f'\n--- FREQUENCY-ADJUSTED ({source}) ---')
    report('O/E = (site share of complication cases) / (site share of documented patients).')
    report('1.0 = proportional to how often the site is infected; >1 over-represented. Rows in anatomic order.')
    adj_cols=['Site','N with site','Site frequency (% of documented pts)']
    for lab in ['FN weakness - permanent','FN weakness - transient','Facial nerve weakness','Any complication']:
        adj_cols+= [f'{lab} n',f'{lab} O/E']
    report(res[adj_cols].round(2).to_string(index=False))
    for lab,key in [('Permanent FN','FN weakness - permanent'),
                    ('Transient FN','FN weakness - transient'),
                    ('All FN weakness (combined)','Facial nerve weakness'),
                    ('Any complication','Any complication')]:
        top=res.loc[(res['N with site']>=10)&res[f'{key} O/E'].notna()].sort_values(f'{key} O/E',ascending=False).head(3)
        report(f'{lab} - highest frequency-adjusted O/E (sites N>=10): '+('; '.join(
            f"{s} O/E {oe:.2f} (95% CI {lo:.2f}-{hi:.2f}; {k}/{n}; {plabel(h) or 'p NA'})"
            for s,oe,lo,hi,k,n,h in zip(top['Site'],top[f'{key} O/E'],top[f'{key} O/E CI low'],
                top[f'{key} O/E CI high'],top[f'{key} n'],top['N with site'],top[f'{key} p raw'])) or 'none'))

    # Figure 11: permanent / transient / unspecified FN weakness counts by site
    o=res.iloc[::-1].reset_index(drop=True)   # reversed so Level IA plots at top
    fig,ax=plt.subplots(figsize=(9,max(3.5,.45*len(o)+1.5))); y=np.arange(len(o)); left=np.zeros(len(o))
    for colname,lab,colr in [('FN weakness - permanent n','Permanent','#C44E52'),
                             ('FN weakness - transient n','Transient','#55A868'),
                             ('FN unspecified n','Unspecified','#999999')]:
        ax.barh(y,o[colname],left=left,color=colr,label=lab); left+=o[colname].to_numpy()
    for i,(_,rw) in enumerate(o.iterrows()):
        ax.text(left[i]+.1,i,f"P {rw['FN weakness - permanent n']} / T {rw['FN weakness - transient n']}"
                f" of N={rw['N with site']}",va='center',fontsize=8)
    ax.set_yticks(y,o['Site']); ax.set_xlim(0,max(left.max()*1.6,3))
    ax.set_xlabel('Patients with facial nerve weakness (n)')
    ax.set_title(f'Facial nerve weakness by node site ({source})\nPatients with several sites counted under each')
    ax.legend(frameon=False,fontsize=8,loc='lower right')
    save(fig,f'fig11{tag}_FN_weakness_by_site.png')

    # Figure 12: any-complication rate by site, exact 95% CI
    o=res.iloc[::-1].reset_index(drop=True)   # anatomic, Level IA at top
    fig,ax=plt.subplots(figsize=(9,max(3.5,.45*len(o)+1.5))); y=np.arange(len(o))
    pc=o['Any complication %'].to_numpy()
    ax.barh(y,pc,xerr=[pc-o['Any complication CI low'].to_numpy(),
                       o['Any complication CI high'].to_numpy()-pc],
            capsize=3,color='#4C72B0')
    for i,(_,rw) in enumerate(o.iterrows()):
        ax.text(rw['Any complication CI high']+1,i,
                f"{rw['Any complication n']}/{rw['N with site']} {plabel(rw['Any complication p raw'])}",
                va='center',fontsize=8)
    ax.set_yticks(y,o['Site']); ax.set_xlim(0,125)
    ax.set_xlabel('Any complication (%), exact 95% CI; p = site vs other sites, unadjusted Fisher')
    ax.set_title(f'Any complication by node site ({source})')
    save(fig,f'fig12{tag}_any_complication_by_site.png')

    # Figure 13: heatmap of every complication rate by site
    labs=list(OUTS.values())
    mat=res.set_index('Site')[[f'{l} %' for l in labs]].to_numpy(dtype=float)
    vmax=max(np.nanmax(mat),1)
    fig,ax=plt.subplots(figsize=(1.2*len(labs)+3,.5*len(res)+2))
    im=ax.imshow(mat,cmap='Reds',vmin=0,vmax=vmax,aspect='auto')
    for i in range(len(res)):
        for j,l in enumerate(labs):
            ax.text(j,i,f"{res.iloc[i][f'{l} n']}/{res.iloc[i]['N with site']}",ha='center',
                    va='center',fontsize=7,color='white' if mat[i,j]>vmax*.6 else 'black')
    ax.set_xticks(range(len(labs)),[textwrap.fill(l,14) for l in labs],fontsize=8)
    ax.set_yticks(range(len(res)),res['Site'])
    fig.colorbar(im,ax=ax,label='% of patients with site')
    ax.set_title(f'Complication rates by node site ({source})')
    save(fig,f'fig13{tag}_complication_heatmap_by_site.png')

    # Figure 14: frequency-adjusted FN rates (permanent vs transient per involved patient)
    o=res.iloc[::-1].reset_index(drop=True); y=np.arange(len(o)); h=.38
    fig,ax=plt.subplots(figsize=(9.5,max(4,.55*len(o)+1.5)))
    for off,key,lab,colr in [(h/2,'FN weakness - permanent','Permanent','#C44E52'),
                             (-h/2,'FN weakness - transient','Transient','#55A868')]:
        pc=o[f'{key} %'].to_numpy()
        ax.barh(y+off,pc,h,xerr=[pc-o[f'{key} CI low'].to_numpy(),o[f'{key} CI high'].to_numpy()-pc],
                capsize=2,color=colr,label=lab,error_kw={'elinewidth':.7})
        for i,(_,rw) in enumerate(o.iterrows()):
            ax.text(rw[f'{key} CI high']+1,i+off,f"{rw[f'{key} n']}/{rw['N with site']}",va='center',fontsize=7)
    ax.set_yticks(y,o['Site']); ax.set_xlim(0,max(105,float(o[['FN weakness - permanent CI high','FN weakness - transient CI high']].max().max())+12))
    ax.set_xlabel('Patients with FN weakness among those with site involved (%), exact 95% CI')
    ax.set_title(f'Facial nerve weakness adjusted for site frequency ({source})')
    ax.legend(frameon=False,fontsize=8,loc='lower right')
    save(fig,f'fig14{tag}_FN_rate_adjusted_for_site_frequency.png')

    # Figure 15: O/E forest plot - combined FN weakness and any complication.
    # Significant sites (unadjusted Fisher p<0.05) in red; all others black.
    # Right-hand columns: n/N, O/E (95% CI), p.
    SIG_COLOR='#C0392B'
    keys=[('Facial nerve weakness','Facial nerve weakness (permanent + transient)'),
          ('Any complication','Any complication')]
    fig,axes=plt.subplots(1,2,figsize=(17,max(4.5,.5*len(o)+2)),sharey=True)
    for ax,(key,lab) in zip(axes,keys):
        oe=o[f'{key} O/E'].to_numpy(dtype=float)
        lo=o[f'{key} O/E CI low'].to_numpy(dtype=float); hi=o[f'{key} O/E CI high'].to_numpy(dtype=float)
        pv=o[f'{key} p raw'].to_numpy(dtype=float)
        sig=(pv<0.05)&~np.isnan(pv)
        xmax=max(3,np.nanmax(hi) if np.isfinite(hi).any() else 3)+.3
        for i in range(len(o)):
            colr=SIG_COLOR if sig[i] else 'black'
            if not np.isnan(oe[i]):
                ax.errorbar(oe[i],y[i],xerr=[[oe[i]-lo[i]],[hi[i]-oe[i]]],fmt='o',color=colr,
                            ecolor=colr,capsize=2,ms=5,lw=1.2)
            nn=f"{o[f'{key} n'].iloc[i]}/{o['N with site'].iloc[i]}"
            est='NA' if np.isnan(oe[i]) else f"{oe[i]:.2f} ({lo[i]:.2f}-{hi[i]:.2f})"
            ptxt='NA' if np.isnan(pv[i]) else ('<0.001' if pv[i]<.001 else f"{pv[i]:.3f}")
            w='bold' if sig[i] else 'normal'
            for xpos,txt in [(1.03,nn),(1.17,est),(1.50,ptxt)]:
                ax.text(xpos,y[i],txt,transform=ax.get_yaxis_transform(),va='center',
                        fontsize=8,color=colr,fontweight=w)
        for xpos,txt in [(1.03,'n/N'),(1.17,'O/E (95% CI)'),(1.50,'p')]:
            ax.text(xpos,len(o)-.4,txt,transform=ax.get_yaxis_transform(),va='bottom',
                    fontsize=8.5,fontweight='bold')
        ax.axvline(1,ls='--',color='gray',lw=1)
        tot=o[f'{key} total cases'].iloc[0]
        ax.set_title(f'{lab}\n(total cases={tot})',fontsize=10,loc='left')
        ax.set_xlabel('Observed/expected')
        ax.set_xlim(0,xmax); ax.set_ylim(-.7,len(o)-.1)
    axes[0].set_yticks(y,o['Site'])
    fig.subplots_adjust(wspace=.75)
    fig.text(.5,-.02,'O/E = site share of complication cases / site share of patients; 1 = proportional to how often the site was infected.\n'
             f'Red = p<0.05 (Fisher\'s exact, site vs other documented sites, unadjusted for multiple comparisons). Black = not significant.',
             ha='center',fontsize=9)
    fig.suptitle(f'Complications relative to how often each site was infected ({source})')
    save(fig,f'fig15{tag}_OE_adjusted_for_site_frequency.png')
    return res


site_results={
    'Sites any surgery':site_analysis(site_flags(list(SURG_SITES),[3,4]),SURG_SITES,'b',
                                      'biopsy/incomplete or complete excision'),
    'Sites complete excision':site_analysis(site_flags(list(SURG_SITES),[4]),SURG_SITES,'c',
                                            'complete excision'),
}



with pd.ExcelWriter(OUTDIR/'complications_results.xlsx',engine='openpyxl') as writer:
    fu_tab.to_excel(writer,sheet_name='Followup',index=False)
    overall.to_excel(writer,sheet_name='Overall rates',index=False)
    fnd.to_excel(writer,sheet_name='Facial nerve type',index=False)
    dur_list.to_excel(writer,sheet_name='FN transient duration list',index=False)
    dur_sum.to_excel(writer,sheet_name='FN duration summary',index=False)
    nc.to_excel(writer,sheet_name='FN duration not codable',index=False)
    course_list.to_excel(writer,sheet_name='Patient treatment groups',index=False)
    bygrp.to_excel(writer,sheet_name='By entire treatment course',index=False)
    pw.to_excel(writer,sheet_name='Pairwise vs excision only',index=False)
    fn_g.to_excel(writer,sheet_name='FN type by course')
    def_rates.to_excel(writer,sheet_name='Definitive treatment rates',index=False)
    def_tests.to_excel(writer,sheet_name='Definitive treatment tests',index=False)
    biopsy_rates.to_excel(writer,sheet_name='Prior biopsy rates',index=False)
    biopsy_tests.to_excel(writer,sheet_name='Prior biopsy tests',index=False)
    abx_rates.to_excel(writer,sheet_name='Prior antibiotic rates',index=False)
    abx_tests.to_excel(writer,sheet_name='Prior antibiotic tests',index=False)
    history_summary.to_excel(writer,sheet_name='Complete excision histories',index=False)
    count_summary.to_excel(writer,sheet_name='Pre-excision count summary',index=False)
    fn_detail.to_excel(writer,sheet_name='FN excision details',index=False)
    combo_rates.to_excel(writer,sheet_name='Fig5b-6b rates',index=False)
    combo_tests.to_excel(writer,sheet_name='Fig5b-6b tests',index=False)
    combo_assign.to_excel(writer,sheet_name='Fig5b-6b patient groups',index=False)
    definitive_rates_c.to_excel(writer,sheet_name='Fig5c-6c rates',index=False)
    definitive_tests_c.to_excel(writer,sheet_name='Fig5c-6c tests',index=False)
    definitive_assign.to_excel(writer,sheet_name='Fig5c-6c patient groups',index=False)
    for nm,df in site_results.items():
        df.to_excel(writer,sheet_name=nm[:31],index=False)
(OUTDIR/'complications_results.txt').write_text('\n'.join(log),encoding='utf-8')
report('\nDONE. Results:',OUTDIR)
