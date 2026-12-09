"""Systemic symptoms and CBC/CRP at initial workup.
Run: py 17_systemic_symptoms_labs.py
Requires: pandas numpy matplotlib

The user's plan calls this question 15; this script is numbered 17 to avoid
colliding with their existing Analysis 15.

WORKUP_DAYS=90 is an explicit, editable operational definition, not a REDCap field.
Reference intervals: University of Iowa Pediatric Reference Ranges (see README).
WBC for age >=4 years has NO range in the selected source; not classified.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'IncidenceGeographicD_DATA_2026-12-06_1834.csv'
OUT=ROOT/'17_systemic_symptoms_labs'
OUT.mkdir(exist_ok=True)
WORKUP_DAYS=90
# age intervals in months: [lower,upper), lower/upper in x10^9/L
# University of Iowa Pediatric Reference Ranges. For some ranges the source
# describes 0-1, 1-3, etc. months; boundaries here are operationalized.
REF={
'wbc':[(0,1,9,30),(1,3,5,19.5),(3,12,6,17.5),(12,24,6,17),(24,48,5.5,15.5)],
'neutr_tc':[(0,1,1,20),(1,3,1,9),(3,6,1,8.5),(6,60,1.5,8.5),(60,216,1.7,7.5)],
'lymph_tc':[(0,1,2,11),(1,3,2.5,16.5),(3,6,4,13.5),(6,12,4,10.5),
            (12,24,3,9.5),(24,60,2,8),(60,216,1.25,7)],
'mono_tc':[(0,1,.54,1.8),(1,3,.35,1.365),(3,12,.3,.875),(12,24,.3,.85),
           (24,60,.275,.775),(60,216,.028,.825)],
'eosin_tc':[(0,1,.27,.9),(1,3,.15,.585),(3,12,.18,.525),(12,24,.18,.51),
            (24,60,.165,.465),(60,216,.04,.65)]}
LABELS={'wbc':'White blood cell count','neutr_tc':'Absolute neutrophils',
        'lymph_tc':'Absolute lymphocytes','mono_tc':'Absolute monocytes',
        'eosin_tc':'Absolute eosinophils'}

def exact_ci(k,n):
    if n == 0: return (np.nan,np.nan)
    ci=binomtest(int(k),int(n)).proportion_ci(confidence_level=.95,method='exact')
    return (100*ci.low,100*ci.high)

def numeric(s):return pd.to_numeric(s,errors='coerce')
def date(s):return pd.to_datetime(s,errors='coerce')
def classify(value,months,variable):
    if not np.isfinite(value) or not np.isfinite(months) or months<0:return (np.nan,np.nan,np.nan,'missing value or age')
    for start,end,low,high in REF[variable]:
        if start<=months<end:
            return (low,high,float(value<low or value>high),'below' if value<low else 'above' if value>high else 'normal')
    return (np.nan,np.nan,np.nan,'no reference range for age')

def main():
    d=pd.read_csv(DATA,low_memory=False,dtype={'record_id':str})
    pt=d[d.redcap_repeat_instrument.isna()].drop_duplicates('record_id').copy()
    # Explicit none-of-above is excluded; unchecked is not proof of eligibility.
    pt=pt[numeric(pt.inclusion_criteria___10).ne(1)].set_index('record_id')
    pt['initial_dt']=date(pt.physpresent_dt)
    pt['birth_date']=date(pt.birth_dt)
    pt['cbc_date']=date(pt.cbc_dt)
    pt['crp_date']=date(pt.crp_dt)
    def workup(col):
        delta=(pt[col]-pt.initial_dt).dt.days
        return delta.ge(0)&delta.le(WORKUP_DAYS)
    pt['cbc_in_workup']=workup('cbc_date')
    pt['crp_in_workup']=workup('crp_date')
    pt['age_months_at_cbc']=(pt.cbc_date-pt.birth_date).dt.days/30.4375
    # Fever/malaise: denominator only patients with any documented symptom checkbox.
    symptom_cols=[f'symptoms___{i}' for i in range(7)]
    symptom=pt[symptom_cols].apply(numeric)
    symptom_known=symptom.notna().any(axis=1)
    rows=[]
    for col,label in [('symptoms___1','Fever'),('symptoms___2','Malaise')]:
        n=int(symptom_known.sum());k=int(symptom.loc[symptom_known,col].eq(1).sum())
        low,high=exact_ci(k,n)
        rows.append({'Finding':label,'Positive':k,'Denominator':n,'95% CI low':low,'95% CI high':high,
                     'Percent':100*k/n if n else np.nan,'Missing/undocumented':len(pt)-n})
    # CRP: binary elevated only, not a quantitative CRP result.
    crp=numeric(pt.crp_elevate)
    eligible=pt.crp_in_workup & crp.isin([0,1])
    n=int(eligible.sum());k=int(crp.loc[eligible].eq(1).sum())
    low,high=exact_ci(k,n)
    rows.append({'Finding':'Elevated CRP (recorded within workup window)','Positive':k,'95% CI low':low,'95% CI high':high,
                 'Denominator':n,'Percent':100*k/n if n else np.nan,
                 'Missing/undocumented':len(pt)-n})
    symptom_summary=pd.DataFrame(rows)
    symptom_summary.to_csv(OUT/'17_symptoms_CRP_summary.csv',index=False)
    audit=pt[['initial_dt','birth_date','cbc_date','crp_date','cbc_in_workup',
              'crp_in_workup','age_months_at_cbc']].copy()
    audit['symptoms_documented']=symptom_known
    audit['CRP_elevated']=crp.where(eligible)
    labrows=[]
    category_rows=[]
    for variable,label in LABELS.items():
        values=numeric(pt[variable]).where(pt.cbc_in_workup)
        valid=values.dropna();n=len(valid)
        out=[classify(values.loc[idx],pt.loc[idx,'age_months_at_cbc'],variable)
             for idx in pt.index]
        lo,hi,abnormal,status=zip(*out)
        audit[variable]=values
        audit[variable+'_lower_ref']=lo
        audit[variable+'_upper_ref']=hi
        audit[variable+'_abnormal']=abnormal
        audit[variable+'_status']=status
        categories=pd.Series(status,index=pt.index)
        den=int(categories.isin(['below','normal','above']).sum())
        counts={c:int(categories.eq(c).sum()) for c in ['below','normal','above']}
        names={'wbc':('Leukopenia','Leukocytosis'),
               'neutr_tc':('Neutropenia','Neutrophilia'),
               'lymph_tc':('Lymphopenia','Lymphocytosis'),
               'mono_tc':('Monocytopenia','Monocytosis'),
               'eosin_tc':('Eosinopenia','Eosinophilia')}
        for category in ['below','normal','above']:
            k=counts[category];cl,ch=exact_ci(k,den)
            term=names[variable][0] if category=='below' else names[variable][1] if category=='above' else 'Normal'
            category_rows.append({'Variable':variable,'Lab':label,'Category':category,
                                  'Clinical term':term,'Count':k,'Denominator':den,
                                  'Percent':100*k/den if den else np.nan,
                                  '95% CI low':cl,'95% CI high':ch,
                                  'N with workup value':n,'N unclassifiable':n-den})
        assessable=pd.Series(abnormal,index=pt.index).dropna()
        nabn=int(assessable.sum());den=len(assessable)
        low,high=exact_ci(nabn,den)
        labrows.append({'Lab':label,'N with workup value':n,'95% CI low':low,'95% CI high':high,
                        'Median (x10^9/L)':valid.median(),
                        'Q1':valid.quantile(.25),'Q3':valid.quantile(.75),
                        'N with applicable age range':den,'N outside age range':nabn,
                        'Percent outside age range':100*nabn/den if den else np.nan,
                        'N unclassifiable despite value':n-den})
    categories=pd.DataFrame(category_rows)
    categories.to_csv(OUT/'17_CBC_low_normal_high_95CI.csv',index=False)
    counts_table=categories.pivot(index='Lab',columns='Category',values='Count').reset_index()
    counts_table['N with age-specific reference']=counts_table[['below','normal','above']].sum(axis=1)
    counts_table.to_csv(OUT/'17_CBC_evaluated_counts.csv',index=False)
    labs=pd.DataFrame(labrows)

    labs.to_csv(OUT/'17_CBC_median_IQR_age_adjusted.csv',index=False)
    audit.to_csv(OUT/'17_patient_level_audit.csv')
    # Figures
    fig,ax=plt.subplots(figsize=(8,4.5))
    percentages=symptom_summary.Percent.fillna(0).to_numpy()
    ci_lo=symptom_summary['95% CI low'].fillna(0).to_numpy()
    ci_hi=symptom_summary['95% CI high'].fillna(0).to_numpy()
    ax.barh(symptom_summary.Finding,percentages,color='#4C72B0',
            xerr=np.vstack([np.maximum(0,percentages-ci_lo),np.maximum(0,ci_hi-percentages)]),capsize=4)
    for i,row in symptom_summary.iterrows():
        ax.text(row['95% CI high']+1 if np.isfinite(row['95% CI high']) else 1,i,
                f"{int(row.Positive)}/{int(row.Denominator)}",va='center')
    ax.set_xlim(0,max(100,float(symptom_summary.Percent.max())+20))
    ax.set_xlabel('% of patients with documented data');ax.invert_yaxis()
    ax.set_title('Fig 17a. Systemic symptoms and elevated CRP (exact 95% CI)')
    fig.tight_layout();fig.savefig(OUT/'Fig17a_symptoms_CRP.png',dpi=300);plt.close(fig)
    # Figure 17b: stacked low / normal / high (mutually exclusive).
    fig,ax=plt.subplots(figsize=(10,5.5))
    y=np.arange(len(LABELS))
    names=list(LABELS.values())
    left=np.zeros(len(names))
    for cat,color in [('below','#4477AA'),('normal','#66AA88'),('above','#CC6677')]:
        subset=categories[categories.Category.eq(cat)].set_index('Lab').reindex(names)
        values=subset.Percent.fillna(0).to_numpy()
        ax.barh(y,values,left=left,label=cat.title(),color=color)
        for j,v in enumerate(values):
            if v>=8:ax.text(left[j]+v/2,j,f'{v:.0f}%',ha='center',va='center',fontsize=9,color='white' if cat!='normal' else 'black')
        left+=values
    denominators=categories[categories.Category.eq('normal')].set_index('Lab').reindex(names).Denominator
    ax.set_yticks(y,labels=[f'{lab} (n={int(n)})' for lab,n in zip(names,denominators)])
    ax.invert_yaxis();ax.set_xlim(0,105);ax.legend(loc='lower right')
    ax.set_xlabel('% of patients with classifiable CBC values')
    ax.set_title('Fig 17b. CBC below / within / above age-adjusted ranges')
    fig.tight_layout();fig.savefig(OUT/'Fig17b_abnormal_CBC.png',dpi=300);plt.close(fig)
    # Figure 17d: grouped low, normal and high bars, each with exact 95% CI.
    fig,ax=plt.subplots(figsize=(11,6))
    groups=[('below',-.24,'#4477AA','Below normal'),
            ('normal',0,'#66AA88','Normal'),
            ('above',.24,'#CC6677','Above normal')]
    for cat,offset,color,legend in groups:
        sub=categories[categories.Category.eq(cat)].set_index('Lab').reindex(names)
        values=sub.Percent.fillna(0).to_numpy()
        low=sub['95% CI low'].fillna(0).to_numpy()
        high=sub['95% CI high'].fillna(0).to_numpy()
        ax.barh(y+offset,values,height=.22,color=color,label=legend,
                xerr=np.vstack([np.maximum(0,values-low),np.maximum(0,high-values)]),capsize=3)
    ax.set_yticks(y,labels=[f'{lab} (n={int(n)})' for lab,n in zip(names,denominators)])
    ax.invert_yaxis();ax.set_xlim(0,105)
    ax.set_xlabel('Patients (%) with exact 95% confidence intervals')
    ax.legend(loc='lower right')
    ax.set_title('Fig 17d. CBC values below, within, and above age-adjusted ranges')
    fig.tight_layout();fig.savefig(OUT/'Fig17d_CBC_low_high_95CI.png',dpi=300);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5))
    ax.errorbar(labs['Median (x10^9/L)'],y,
                xerr=np.vstack([labs['Median (x10^9/L)']-labs.Q1,
                                labs.Q3-labs['Median (x10^9/L)']]),
                fmt='o',capsize=4,color='#55A868')
    ax.set_yticks(y,labels=[f"{lab} (n={n})" for lab,n in zip(labs.Lab,labs['N with workup value'])]);ax.invert_yaxis()
    ax.set_xlabel('x10^9/L; median and IQR');ax.set_title('Fig 17c. CBC values during initial workup')
    fig.tight_layout();fig.savefig(OUT/'Fig17c_CBC_median_IQR.png',dpi=300);plt.close(fig)
    # Optional sensitivity analysis: alternative site/lab-specific ranges.
    # Provide CSV columns: variable,age_start_months,age_end_months,lower,upper
    altfile=ROOT/'alternative_pediatric_CBC_reference_ranges.csv'
    if altfile.exists():
        alt=pd.read_csv(altfile)
        required={'variable','age_start_months','age_end_months','lower','upper'}
        if not required.issubset(alt.columns):
            raise ValueError(f'Alternative ranges must contain: {sorted(required)}')
        altrows=[]
        for variable,label in LABELS.items():
            subset=alt[alt.variable.eq(variable)].copy()
            for category in ['below','normal','above']:
                altrows.append({'Lab':label,'Category':category,'Count':0,'Denominator':0})
            for idx in pt.index:
                value=audit.loc[idx,variable]
                age=audit.loc[idx,'age_months_at_cbc']
                if not np.isfinite(value) or not np.isfinite(age):continue
                matches=subset[(numeric(subset.age_start_months)<=age)&(age<numeric(subset.age_end_months))]
                if len(matches)>1:raise ValueError(f'Overlapping alternative intervals for {variable} at age {age}')
                if matches.empty:continue
                row=matches.iloc[0];lo=float(row.lower);hi=float(row.upper)
                if not (np.isfinite(lo) and np.isfinite(hi) and lo<=hi):raise ValueError('Invalid alternative range')
                cat='below' if value<lo else 'above' if value>hi else 'normal'
                for entry in altrows[-3:]:
                    entry['Denominator']+=1
                    if entry['Category']==cat:entry['Count']+=1
        alt_table=pd.DataFrame(altrows)
        alt_table['Percent']=np.where(alt_table.Denominator>0,100*alt_table.Count/alt_table.Denominator,np.nan)
        cis=[exact_ci(k,n) for k,n in zip(alt_table.Count,alt_table.Denominator)]
        alt_table['95% CI low']=[x[0] for x in cis]
        alt_table['95% CI high']=[x[1] for x in cis]
        alt_table.to_csv(OUT/'17_alternative_reference_sensitivity.csv',index=False)
        print('Alternative reference sensitivity completed from',altfile)
    else:
        (OUT/'17_alternative_reference_status.txt').write_text(
            'Not run: alternative_pediatric_CBC_reference_ranges.csv was not supplied.\n'
            'To run, place it next to the script with columns: '
            'variable,age_start_months,age_end_months,lower,upper.\n'
            'Units for lower and upper must be x10^9/L. Use validated site-specific intervals.\n')
    print(f'Included patient records: {len(pt)}; workup window: 0-{WORKUP_DAYS} days')
    print('\nSYMPTOMS/CRP\n',symptom_summary.to_string(index=False))
    print('\nCBC\n',labs.to_string(index=False))
    print('\nOutputs:',OUT)

if __name__=='__main__':main()
