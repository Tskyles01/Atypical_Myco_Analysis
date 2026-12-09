"""Analysis 14: pathology-based node distribution and earliest physical exam only.

Run: python 14_lymph_node_analysis.py
Input: IncidenceGeographicD_DATA_2026-12-06_1834.csv (same directory or current directory)
Outputs: 14_lymph_node_analysis/ (CSV tables and PNG figures)

Patient-level denominators are reported explicitly. A checked box means 1; blanks
are missing, not negative. No patient-level symptom is assigned to a particular node.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest, fisher_exact

ROOT = Path(__file__).resolve().parent
DATA_FILE = ROOT / 'IncidenceGeographicD_DATA_2026-12-06_1834.csv'
OUT = ROOT / '14_lymph_node_analysis'
OUT.mkdir(exist_ok=True)
# Remove obsolete outputs from earlier versions of analysis 14.
for pattern in ('14e_most_nodes_exam*', '14g_lymph_appear_comparison*',
                'Fig14d_physical_exam_distribution*', 'Fig14f_lymph_appear_comparison*',
                'Fig14c_physical_exam_distribution*'):
    for obsolete in OUT.glob(pattern):
        if obsolete.is_file(): obsolete.unlink()

PATH_LEVELS = {
    'lvl1a':'Level Ia', 'lvl1b':'Level Ib', 'lvl2a':'Level IIa',
    'lvl2b':'Level IIb', 'lvl3':'Level III', 'lvl4':'Level IV',
    'lvl5a':'Level Va', 'lvl5b':'Level Vb', 'lvl6':'Level VI',
    'pot':'Parotid', 'pph':'Parapharyngeal',
    'smg':'Submandibular gland', 'oth':'Other specimen'
}
# Physical-exam level V is undivided; level 6 is PAROTID, not cervical VI.
PE_LEVELS = {
    'lymph___1a':'Level Ia', 'lymph___1b':'Level Ib',
    'lymph___2a':'Level IIa', 'lymph___2b':'Level IIb',
    'lymph___3':'Level III', 'lymph___4':'Level IV',
    'lymph___5':'Level V (undivided)', 'lymph___6':'Parotid',
    'lymph___7':'Parapharyngeal', 'lymph___8':'Retropharyngeal'
}
FINDINGS = {'1':'Necrotizing granulomas','2':'Non-necrotizing granulomas',
            '3':'Giant cells','4':'AFB+','5':'Granulation tissue',
            '6':'Reactive lymphadenopathy','7':'Salivary gland tissue','9':'Benign'}
SYMPTOMS = {'symptoms___0':'Asymptomatic','symptoms___1':'Fever',
            'symptoms___2':'Malaise','symptoms___3':'Tenderness',
            'symptoms___4':'Fistula','symptoms___5':'Non-tender swelling',
            'symptoms___6':'Non-tender skin color change'}
APPEAR = {'lymph_appear___1':'Nontender','lymph_appear___2':'Tender',
          'lymph_appear___3':'Fluctuant','lymph_appear___4':'Soft',
          'lymph_appear___5':'Firm','lymph_appear___6':'Erythematous',
          'lymph_appear___7':'Fistula','lymph_appear___8':'Violaceous skin discoloration'}


def checked(x):
    return pd.to_numeric(x, errors='coerce').eq(1)


def exact_ci(k, n):
    if not n: return (np.nan, np.nan)
    c = binomtest(int(k), int(n)).proportion_ci(method='exact')
    return (100*c.low, 100*c.high)


def freq_table(flags, eligible, name):
    """Each selected patient counted at most once per level."""
    n = len(eligible)
    rows=[]
    for level in flags.columns:
        k=int(flags.reindex(eligible)[level].fillna(False).sum())
        lo,hi=exact_ci(k,n)
        rows.append({'Level':level,'Patients affected':k,'Denominator':n,
                     'Percent':100*k/n if n else np.nan,
                     '95% CI low':lo,'95% CI high':hi})
    table=pd.DataFrame(rows)
    table.to_csv(OUT / f'{name}_frequency.csv',index=False)
    return table


def bar_figure(t, title, filename, color):
    d=t.copy()
    fig,ax=plt.subplots(figsize=(10,max(5,0.43*len(d)+1.6)))
    y=np.arange(len(d)); p=d['Percent'].fillna(0).to_numpy()
    lo=d['95% CI low'].fillna(0).to_numpy(); hi=d['95% CI high'].fillna(0).to_numpy()
    ax.barh(y,p,color=color)
    if d['Denominator'].iloc[0]:
        ax.errorbar(p,y,xerr=np.vstack([np.maximum(0,p-lo),np.maximum(0,hi-p)]),
                    fmt='none',ecolor='#303030',capsize=3,lw=1)
    n=int(d['Denominator'].iloc[0])
    for i,k in enumerate(d['Patients affected']):
        ax.text(max(hi[i],p[i])+1,i,f'{k}/{n}',va='center',fontsize=8)
    ax.set_yticks(y,labels=d['Level']);ax.invert_yaxis()
    ax.set_xlim(0,max(110, np.nanmax(hi)+18 if len(hi) else 110))
    ax.set_xlabel('Patients with affected level (%)')
    ax.set_title(title,fontsize=10)
    fig.tight_layout();fig.savefig(OUT/filename,dpi=300);plt.close(fig)


def heatmap(t, index, columns, title, filename, cmap='Blues', fmt='{:.0f}'):
    if t.empty or not columns: return
    vals=t[columns].to_numpy(dtype=float)
    fig,ax=plt.subplots(figsize=(max(8,1.15*len(columns)+3),max(4,0.48*len(t)+2)))
    im=ax.imshow(np.ma.masked_invalid(vals),cmap=cmap,vmin=0,vmax=100,aspect='auto')
    ax.set_xticks(np.arange(len(columns)),labels=columns,rotation=35,ha='right')
    ax.set_yticks(np.arange(len(t)),labels=t[index].tolist())
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v=vals[i,j]
            if np.isfinite(v): ax.text(j,i,fmt.format(v),ha='center',va='center',fontsize=8,
                                       color='white' if v>65 else 'black')
    fig.colorbar(im,ax=ax,label='% of eligible patients')
    ax.set_title(title,fontsize=10);fig.tight_layout()
    fig.savefig(OUT/filename,dpi=300);plt.close(fig)


def association_table(flags, eligible, features, prefix, min_affected=5):
    """Exploratory Fisher tests; no adjustment for multiple comparisons."""
    rows=[]
    features=features.reindex(eligible)
    for level in flags.columns:
        pos=flags.reindex(eligible)[level].fillna(False)
        a_n=int(pos.sum());b_n=int((~pos).sum())
        if a_n<min_affected or b_n==0:continue
        for feature in features.columns:
            known=features[feature].notna()
            x=features.loc[known,feature].astype(bool)
            g=pos[known];np_=int(g.sum());nn_=int((~g).sum())
            if not np_ or not nn_:continue
            a=int(x[g].sum());c=int(x[~g].sum())
            odds,p=fisher_exact([[a,np_-a],[c,nn_-c]])
            rows.append({'Level':level,'Finding':feature,
                         'With level k/N':f'{a}/{np_}', 'With level %':100*a/np_,
                         'Without level k/N':f'{c}/{nn_}', 'Without level %':100*c/nn_,
                         'Odds ratio':odds,'Fisher p (unadjusted)':p})
    t=pd.DataFrame(rows,columns=['Level','Finding','With level k/N','With level %',
           'Without level k/N','Without level %','Odds ratio','Fisher p (unadjusted)'])
    t.to_csv(OUT/f'{prefix}_finding_associations.csv',index=False)
    return t


def appearance_summary(exams, prefix):
    """One selected exam per patient; denominator = exams with ANY appearance response."""
    vals=exams[list(APPEAR)].apply(pd.to_numeric,errors='coerce')
    eligible=vals.notna().any(axis=1)
    n=int(eligible.sum());rows=[]
    for col,label in APPEAR.items():
        k=int(vals.loc[eligible,col].eq(1).sum());lo,hi=exact_ci(k,n)
        rows.append({'Finding':label,'Patients':k,'Patients with appearance data':n,
                     'Percent':100*k/n if n else np.nan,'95% CI low':lo,'95% CI high':hi,
                     'Nonmissing responses for this checkbox':int(vals[col].notna().sum())})
    t=pd.DataFrame(rows);t.to_csv(OUT/f'{prefix}_lymph_appear.csv',index=False)
    bar_figure(t.rename(columns={'Finding':'Level','Patients':'Patients affected',
                 'Patients with appearance data':'Denominator'}),
               f'{prefix.replace("_"," ").title()}: node appearance (n={n})',
               f'{prefix}_lymph_appear.png','#55A868')
    return t


def main():
    if not DATA_FILE.exists(): raise FileNotFoundError(f'CSV not found: {DATA_FILE}')
    df=pd.read_csv(DATA_FILE,low_memory=False,dtype={'record_id':str})
    base=df[df.redcap_repeat_instrument.isna()].copy()
    base=base[~checked(base['inclusion_criteria___10'])].drop_duplicates('record_id')
    ids=pd.Index(base.record_id, name='record_id')
    print(f'Eligible patient records (excluding explicit none-of-above): {len(ids)}')

    # PATHOLOGY: any positive finding across intervention instances per patient.
    iv=df[df.redcap_repeat_instrument.eq('interventionsmanagement') & df.record_id.isin(ids)].copy()
    path_cols=[c for c in df if c.startswith('biop_pathread_') and '___' in c]
    path=iv[path_cols].apply(pd.to_numeric,errors='coerce')
    path['record_id']=iv.record_id.values
    pt=path.groupby('record_id')[path_cols].max()
    def pcol(lvl,code):
        return f'biop_pathread_{lvl}___{("8" if lvl=="oth" and code=="9" else code)}'
    def pathflags(codes):
        return pd.DataFrame({label:pt[[pcol(lvl,c) for c in codes if pcol(lvl,c) in pt]].eq(1).any(axis=1)
                for lvl,label in PATH_LEVELS.items()},index=pt.index)
    read=pathflags(list(FINDINGS))
    primary=pathflags(['1','4']);sensitive=pathflags(['1','2','3','4'])
    cohort=read.index[read.any(axis=1)]
    tpath=freq_table(primary,cohort,'14a_pathology_primary')
    tpath['Patients with any read at level']=read.reindex(cohort).sum().to_numpy()
    tpath['Any granulomatous finding']=sensitive.reindex(cohort).sum().to_numpy()
    tpath['% positive among reads at level']=np.where(tpath['Patients with any read at level']>0,
        100*tpath['Patients affected']/tpath['Patients with any read at level'],np.nan)
    tpath.to_csv(OUT/'14a_pathology_primary_frequency.csv',index=False)
    bar_figure(tpath,f'Fig 14a. Pathology: necrotizing granulomas or AFB+ (n={len(cohort)})\nExact 95% CI',
               'Fig14a_pathology_infected_levels.png','#4C72B0')
    nlevel=primary.reindex(cohort).sum(axis=1).value_counts().sort_index()
    nlevel.rename_axis('Number of positive levels').reset_index(name='Patients').to_csv(
        OUT/'14b_pathology_positive_levels_per_patient.csv',index=False)
    findings=[]
    for lvl,label in PATH_LEVELS.items():
        nr=int(read.reindex(cohort)[label].sum())
        row={'Level':label,'Patients with read':nr}
        for code,desc in FINDINGS.items():
            col=pcol(lvl,code)
            k=int(pt.reindex(cohort)[col].eq(1).sum()) if col in pt else 0
            row[desc]=100*k/nr if nr else np.nan
            row[desc+' count']=k
        findings.append(row)
    ft=pd.DataFrame(findings)
    ft.to_csv(OUT/'14c_pathology_findings_by_level.csv',index=False)
    heatmap(ft[ft['Patients with read']>0],'Level',list(FINDINGS.values()),
            'Fig 14b. Pathology findings (% of patients with read at each level)',
            'Fig14b_pathology_findings_heatmap.png')

    # PHYSICAL EXAM: earliest documented exam for each patient only.
    pe=df[df.redcap_repeat_instrument.eq('physical_exam') & df.record_id.isin(ids)].copy()
    pe['_date']=pd.to_datetime(pe.pe_dt,errors='coerce')
    pe['_instance']=pd.to_numeric(pe.redcap_repeat_instance,errors='coerce')
    pe['_row']=np.arange(len(pe))
    level_numeric=pe[list(PE_LEVELS)].apply(pd.to_numeric,errors='coerce')
    pe['_has_node_data']=level_numeric.notna().any(axis=1)
    # Earliest date, then instance, then original CSV order. Missing dates last.
    first=pe.sort_values(['record_id','_date','_instance','_row'],
                         na_position='last',kind='stable').drop_duplicates('record_id').set_index('record_id')
    first[['pe_dt','redcap_repeat_instance','_has_node_data']].to_csv(
        OUT/'14d_first_exam_selected_exams.csv')
    usable=first.index[first['_has_node_data']]
    flags=pd.DataFrame({label:checked(first[col]) for col,label in PE_LEVELS.items()},index=first.index)
    t=freq_table(flags,usable,'14d_first_exam')
    bar_figure(t,f'Fig 14c. Physical exam: earliest documented exam (n={len(usable)})\nExact 95% CI',
               'Fig14c_first_physical_exam_distribution.png','#DD8452')
    appearance_summary(first.loc[usable],'14d_first_exam')
    appearances=first.loc[usable,list(APPEAR)].apply(pd.to_numeric,errors='coerce')
    appearance_known=appearances.notna().any(axis=1)
    features_first=appearances.eq(1).astype(float)
    features_first.loc[~appearance_known,:]=np.nan
    features_first=features_first.rename(columns=APPEAR)
    association_table(flags,usable,features_first,'14d_first_exam',min_affected=5)
    print(f'Earliest physical exam: {len(usable)} patients with usable node data')

    # Retain the original concept: presenting symptoms and exam appearances by
    # PATHOLOGY-defined infected level. For exam findings use EVER documented.
    symptom_cols=list(SYMPTOMS)
    symptoms=base.set_index('record_id')[symptom_cols].apply(pd.to_numeric,errors='coerce')
    symptom_known=symptoms.notna().any(axis=1)
    symptom_flags=symptoms.eq(1).astype(float)
    symptom_flags.loc[~symptom_known,:]=np.nan
    symptom_flags=symptom_flags.rename(columns=SYMPTOMS)
    pe_appear=pe[list(APPEAR)].apply(pd.to_numeric,errors='coerce')
    pe_appear['record_id']=pe.record_id.values
    pe_ever=pe_appear.groupby('record_id')[list(APPEAR)].max()
    ever_known=pe_appear.groupby('record_id')[list(APPEAR)].count().sum(axis=1).gt(0)
    ever_flags=pe_ever.eq(1).astype(float)
    ever_flags.loc[~ever_known.reindex(ever_flags.index).fillna(False),:]=np.nan
    ever_flags=ever_flags.rename(columns={c:'Exam ever: '+lab for c,lab in APPEAR.items()})
    features=pd.concat([symptom_flags,ever_flags],axis=1)
    assoc=association_table(primary,cohort,features,'14f_pathology',min_affected=5)
    # Pathology symptom heatmap: percentages among patients WITH each positive level.
    selected_levels=[l for l in primary.columns if primary.reindex(cohort)[l].sum()>=5]
    heatrows=[]
    for feature in features.columns:
        row={'Finding':feature}
        v=features.reindex(cohort)[feature]
        row['All patients']=100*v.mean() if v.notna().any() else np.nan
        for level in selected_levels:
            g=primary.reindex(cohort)[level]
            row[level]=100*v[g].mean() if v[g].notna().any() else np.nan
        heatrows.append(row)
    heat=pd.DataFrame(heatrows)
    heat.to_csv(OUT/'14f_pathology_symptoms_heatmap_data.csv',index=False)
    heatmap(heat,'Finding',['All patients']+selected_levels,
            'Fig 14e. Presenting symptoms and ever-recorded exam findings by pathology-positive level',
            'Fig14e_pathology_symptoms_heatmap.png',cmap='Oranges')
    print(f'Pathology: {len(cohort)} patients with any pathology read; '
          f'{int(primary.reindex(cohort).any(axis=1).sum())} with a positive level')
    print('\nPathology distribution:\n',tpath[['Level','Patients affected','Denominator','Percent']].to_string(index=False))
    print('\nFirst exam distribution:\n',pd.read_csv(OUT/'14d_first_exam_frequency.csv').to_string(index=False))
    print('\nFirst exam lymph appearance:\n',pd.read_csv(OUT/'14d_first_exam_lymph_appear.csv').to_string(index=False))
    print('\nPathology symptom associations with unadjusted p<0.05:\n',
          assoc[assoc['Fisher p (unadjusted)']<.05].to_string(index=False) if len(assoc) else 'None')
    print(f'\nSaved all outputs to {OUT}')

if __name__=='__main__':
    main()
