"""Analysis 18: loss to follow-up after any recorded management, including observation.
Run: py 18_lost_to_followup.py
Requires pandas, numpy, scipy, matplotlib.

Literature comparison is performed ONLY when a verified benchmark is supplied.
Optional: create literature_ltfu_benchmark.csv beside script with columns:
source,ltfu_n,total_n
One or more rows. Summing numerators/denominators gives a crude aggregate,
NOT a random-effects meta-analysis or a published pooled estimate.
Alternatively set LITERATURE_RATE to a verified published pooled proportion.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest, chi2_contingency

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'IncidenceGeographicD_DATA_2026-12-06_1834.csv'
OUT=ROOT/'18_lost_to_followup'
OUT.mkdir(exist_ok=True)
LITERATURE_RATE=None  # Example: 0.10 ONLY if independently verified; no default assumed.
SITE_COLUMN=None  # Set to a verified site variable if your export contains one.
COUNTRY_LABELS={'USA':'United States','CAN':'Canada','BEL':'Belgium'}

def ci(k,n):
    if not n:return (np.nan,np.nan)
    r=binomtest(int(k),int(n)).proportion_ci(confidence_level=.95,method='exact')
    return (100*r.low,100*r.high)

def main():
    df=pd.read_csv(DATA,dtype={'record_id':str},low_memory=False)
    base=df[df.redcap_repeat_instrument.isna()].drop_duplicates('record_id').set_index('record_id')
    iv=df[df.redcap_repeat_instrument.eq('interventionsmanagement')].copy()
    iv['int_type_num']=pd.to_numeric(iv.int_type,errors='coerce')
    # Require at least one actual intervention type 1,2,3,4; mere instance presence is insufficient.
    managed=set(iv.loc[iv.int_type_num.isin([1,2,3,4]),'record_id'])
    none=pd.to_numeric(base.inclusion_criteria___10,errors='coerce').eq(1)
    cohort=base.loc[base.index.isin(managed)&~none].copy()
    follow=pd.to_numeric(cohort.followup,errors='coerce')
    cohort['LTFU']=follow.map({0:1,1:0})
    cohort['followup_status']=np.select([follow.eq(0),follow.eq(1)],
                                        ['no_followup','followup_documented'],default='missing_followup_status')
    cohort['country_group']=cohort.country.map(COUNTRY_LABELS).fillna(cohort.country)
    group='country_group'
    if SITE_COLUMN is not None:
        if SITE_COLUMN not in cohort:raise ValueError(f'SITE_COLUMN not found: {SITE_COLUMN}')
        group=SITE_COLUMN
    audit=cohort[['country','state','followup','LTFU','followup_status',group]].copy()
    audit.to_csv(OUT/'18_patient_level_audit.csv')
    observed=cohort[cohort.LTFU.notna()].copy()
    n=len(observed);k=int(observed.LTFU.sum());low,high=ci(k,n)
    summary={'Managed eligible patients':len(cohort),'Known followup status':n,
             'LTFU':k,'Followed up':n-k,'Missing followup status':len(cohort)-n,
             'LTFU percent':100*k/n if n else np.nan,'95% CI low':low,'95% CI high':high}
    pd.DataFrame([summary]).to_csv(OUT/'18_overall_ltfu.csv',index=False)
    rows=[]
    for g,sub in observed.groupby(group,dropna=False):
        nn=len(sub);kk=int(sub.LTFU.sum());lo,hi=ci(kk,nn)
        rows.append({'Group':str(g) if pd.notna(g) else 'Unknown',
                     'N':nn,'LTFU':kk,'Followed up':nn-kk,
                     'LTFU percent':100*kk/nn,'95% CI low':lo,'95% CI high':hi})
    tab=pd.DataFrame(rows).sort_values('N',ascending=False)
    tab.to_csv(OUT/'18_group_ltfu.csv',index=False)
    # Chi-square by country/site, with diagnostic for sparse expected cells.
    test=tab[tab.Group.ne('Unknown')]
    if len(test)>=2 and n:
        contingency=test[['LTFU','Followed up']].to_numpy()
        if np.all(contingency.sum(axis=0)>0):
            chi,p,dof,expected=chi2_contingency(contingency,correction=False)
            min_expected=float(expected.min());sparse=int((expected<5).sum())
        else:chi=p=dof=min_expected=np.nan;sparse=np.nan
    else:chi=p=dof=min_expected=np.nan;sparse=np.nan
    pd.DataFrame([{'Grouping':group,'Chi_square':chi,'df':dof,'p_value':p,
                   'Minimum_expected_cell':min_expected,'Cells_expected_below_5':sparse,
                   'Interpretation_warning':'Sparse expected counts: asymptotic chi-square p may be unreliable' if pd.notna(sparse) and sparse else ''}]).to_csv(
                       OUT/'18_group_chisquare.csv',index=False)
    # Literature: no invented pooled rate. Optional supplied study counts or verified rate.
    literature=ROOT/'literature_ltfu_benchmark.csv'
    benchmark=LITERATURE_RATE;source='User-specified verified pooled rate'
    if literature.exists():
        lit=pd.read_csv(literature)
        if not {'source','ltfu_n','total_n'}.issubset(lit):
            raise ValueError('Literature CSV needs source,ltfu_n,total_n columns')
        lit['ltfu_n']=pd.to_numeric(lit.ltfu_n,errors='raise')
        lit['total_n']=pd.to_numeric(lit.total_n,errors='raise')
        if ((lit.ltfu_n<0)|(lit.total_n<=0)|(lit.ltfu_n>lit.total_n)).any():
            raise ValueError('Invalid literature study counts')
        benchmark=lit.ltfu_n.sum()/lit.total_n.sum()
        source='Crude aggregate of supplied study counts (NOT meta-analytic pooled estimate)'
    if benchmark is not None and not (0<=benchmark<=1):
        raise ValueError('LITERATURE_RATE must be between 0 and 1')
    p_lit=binomtest(k,n,p=benchmark,alternative='two-sided').pvalue if n and benchmark is not None else np.nan
    pd.DataFrame([{'Our_LTFU_n':k,'Our_N':n,'Our_rate':k/n if n else np.nan,
                   'Literature_rate':benchmark,'Literature_source':source if benchmark is not None else 'Not supplied',
                   'Exact_one_sample_binomial_p':p_lit}]).to_csv(OUT/'18_literature_comparison.csv',index=False)
    # Figure 16a: overall estimate and exact CI
    fig,ax=plt.subplots(figsize=(7,3.5))
    if n:
        rate=100*k/n
        ax.barh([0],[rate],color='#4C72B0',height=.4)
        ax.errorbar(rate,0,xerr=[[rate-low],[high-rate]],fmt='none',ecolor='black',capsize=5)
        ax.text(min(99,high+2),0,f'{k}/{n} ({rate:.1f}%)',va='center')
    ax.set_xlim(0,105);ax.set_yticks([0],['LTFU']);ax.set_xlabel('Patients (%)')
    ax.set_title('Fig 18a. Lost to follow-up (exact 95% CI)')
    fig.tight_layout();fig.savefig(OUT/'Fig18a_overall_LTFU.png',dpi=300);plt.close(fig)
    # Figure 16b: by country or site
    if len(tab):
        fig,ax=plt.subplots(figsize=(9,max(3.5,.6*len(tab)+1)))
        yy=np.arange(len(tab));rates=tab['LTFU percent'].to_numpy()
        ax.barh(yy,rates,color='#55A868')
        ax.errorbar(rates,yy,xerr=np.vstack([np.maximum(0,rates-tab['95% CI low'].to_numpy()),
                  np.maximum(0,tab['95% CI high'].to_numpy()-rates)]),fmt='none',ecolor='black',capsize=4)
        ax.set_yticks(yy,labels=[f'{g} (n={nn})' for g,nn in zip(tab.Group,tab.N)])
        ax.invert_yaxis();ax.set_xlim(0,105)
        ax.set_xlabel('LTFU (%) with exact 95% CI')
        ax.set_title(f'Fig 18b. Lost to follow-up by {group}')
        fig.tight_layout();fig.savefig(OUT/'Fig18b_LTFU_by_group.png',dpi=300);plt.close(fig)
    # Figure 16c: benchmark only if supplied
    if benchmark is not None:
        fig,ax=plt.subplots(figsize=(7,4))
        ax.bar(['Registry','Literature benchmark'],[100*k/n,100*benchmark],color=['#4C72B0','#DD8452'])
        ax.errorbar(0,100*k/n,yerr=[[100*k/n-low],[high-100*k/n]],fmt='none',ecolor='black',capsize=5)
        ax.set_ylabel('LTFU (%)');ax.set_title(f'Fig 18c. Registry vs literature; exact binomial p={p_lit:.3g}')
        fig.tight_layout();fig.savefig(OUT/'Fig18c_LTFU_vs_literature.png',dpi=300);plt.close(fig)
    else:
        (OUT/'18_literature_benchmark_needed.txt').write_text(
            'No literature rate was supplied. Exact one-sample binomial comparison not run.\n'
            'Provide a verified pooled rate via LITERATURE_RATE, or a literature_ltfu_benchmark.csv\n'
            'with source,ltfu_n,total_n (crude aggregate only; not formal meta-analysis).\n')
    print('Analysis 18: LTFU\n',pd.DataFrame([summary]).to_string(index=False))
    print('\nBy group:\n',tab.to_string(index=False))
    print(f'\nChi-square p={p}; minimum expected cell={min_expected}; sparse cells={sparse}')
    print(f'Literature benchmark={benchmark}; binomial p={p_lit}')
    print('Saved to',OUT)

if __name__=='__main__':main()
