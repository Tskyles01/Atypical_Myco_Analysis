"""Analysis 16: delay from first physician visit to first ENT/ID visit.
Run: py 16_delay_to_specialist_care.py
Requires: pandas, numpy, scipy, matplotlib.
One row per patient; no invented dates or outcomes.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import kruskal, spearmanr, mannwhitneyu
import statsmodels.api as sm

HERE = Path(__file__).resolve().parent
DATA = HERE / 'IncidenceGeographicD_DATA_2026-12-06_1834.csv'
OUT = HERE / '16_delay_to_specialist_care'
OUT.mkdir(exist_ok=True)
MIN_GROUP = 2
PHYS = {1:'ENT',2:'General surgery',3:'OMFS',4:'Pediatrics/Family Medicine',
        5:'EM/Urgent Care',10:'Other'}
COUNTRY = {'USA':'United States','CAN':'Canada','BEL':'Belgium'}

def num(s):
    return pd.to_numeric(s,errors='coerce')

def dt(s):
    return pd.to_datetime(s,errors='coerce')

def median_iqr(s):
    x=num(s).dropna()
    if x.empty: return {'n':0,'median':np.nan,'q1':np.nan,'q3':np.nan}
    return {'n':len(x),'median':x.median(),'q1':x.quantile(.25),'q3':x.quantile(.75)}

def grouped(data,col,name):
    rows=[];groups=[];names=[]
    for group,part in data.groupby(col,dropna=False):
        if pd.isna(group):continue
        x=part.delay_days.dropna()
        rows.append({'Group':group,**median_iqr(x)})
        if len(x)>=MIN_GROUP and x.nunique()>0:
            groups.append(x.to_numpy());names.append(group)
    table=pd.DataFrame(rows,columns=['Group','n','median','q1','q3']).sort_values('n',ascending=False)
    table.to_csv(OUT/f'16_{name}_summary.csv',index=False)
    if len(groups)>=2:
        try:
            stat,p=kruskal(*groups)
        except ValueError:
            stat,p=np.nan,np.nan
    else:stat,p=np.nan,np.nan
    return table,{'comparison':name,'groups_tested':len(groups),'group_names':'; '.join(map(str,names)),
                  'Kruskal_Wallis_H':stat,'p_value':p}

def spearman(data,col,label):
    d=data[['delay_days',col]].dropna()
    if len(d)<3 or d.delay_days.nunique()<2 or d[col].nunique()<2:
        return {'Outcome':label,'n':len(d),'rho':np.nan,'p_value':np.nan}
    r,p=spearmanr(d.delay_days,d[col])
    return {'Outcome':label,'n':len(d),'rho':r,'p_value':p}

def main():
    if not DATA.exists():raise FileNotFoundError(f'CSV not found: {DATA}')
    df=pd.read_csv(DATA,dtype={'record_id':str},low_memory=False)
    base=df[df.redcap_repeat_instrument.isna()].copy()
    base=base[num(base.inclusion_criteria___10).ne(1)].drop_duplicates('record_id')
    base=base.set_index('record_id')
    pe=df[df.redcap_repeat_instrument.eq('physical_exam')].copy()
    ent=pe[num(pe.pe_phys).eq(1)].copy()
    ent['ENT_date']=dt(ent.pe_dt)
    earliest_ent=ent.groupby('record_id')['ENT_date'].min()
    patient=base.copy()
    patient['initial_date']=dt(patient.physpresent_dt)
    patient['ID_date']=dt(patient.idpresent_dt)
    patient['ENT_date']=earliest_ent.reindex(patient.index)
    patient['first_specialist_date']=patient[['ID_date','ENT_date']].min(axis=1)
    patient['first_physician_type']=num(patient.phys).map(PHYS)
    patient['country_label']=patient.country.map(COUNTRY).fillna(patient.country)
    # Codebook phys=1 means initial visit was ENT: zero-day delay.
    first_ent=num(patient.phys).eq(1)
    patient['delay_days']=(patient.first_specialist_date-patient.initial_date).dt.days.astype(float)
    patient.loc[first_ent & patient.initial_date.notna(),'delay_days']=0
    patient.loc[first_ent & patient.initial_date.notna(),'first_specialist_date']=patient.loc[
        first_ent & patient.initial_date.notna(),'initial_date']
    patient['delay_status']='eligible'
    patient.loc[patient.initial_date.isna(),'delay_status']='missing_initial_date'
    patient.loc[patient.initial_date.notna() & patient.delay_days.isna(),'delay_status']='no_dated_ENT_or_ID_visit'
    # Negative intervals signal contradictory dates; do not silently clamp to zero.
    patient.loc[patient.delay_days.lt(0),'delay_status']='negative_delay_date_conflict'
    patient.loc[patient.delay_status.ne('eligible'),'delay_days']=np.nan
    # Outcome at last follow-up, patient-level, not intervention-specific.
    follow=num(patient.followup).eq(1)
    patient['time_res_months']=num(patient.time_res).where(follow)
    patient['persistent_at_followup']=num(patient.persistent_disease).where(follow)
    compcols=[f'comp___{i}' for i in range(1,6)]
    comp=patient[compcols].apply(num)
    patient['any_complication']=comp.eq(1).any(axis=1).astype(float)
    patient.loc[~follow | ~comp.notna().any(axis=1),'any_complication']=np.nan
    # Any documented failure in any intervention instance (not final patient failure).
    iv=df[df.redcap_repeat_instrument.eq('interventionsmanagement')].copy()
    iv['txfail_numeric']=num(iv.txfail)
    agg=iv.groupby('record_id').txfail_numeric.agg(
        lambda s: float(s.eq(1).any()) if s.notna().any() else np.nan)
    patient['any_intervention_failure']=agg.reindex(patient.index)
    patient['fistula_complication']=num(patient['comp___2']).where(follow)
    patient['age_at_presentation']=num(patient.age)

    # Export patient-level audit file, including missing/negative-delay flags.
    cols=['country','state','phys','first_physician_type','initial_date','ID_date',
          'ENT_date','first_specialist_date','delay_days','delay_status',
          'followup','time_res_months','persistent_at_followup',
          'any_complication','any_intervention_failure','fistula_complication','age_at_presentation']
    patient[cols].to_csv(OUT/'16_patient_level_delay_audit.csv')
    valid=patient[patient.delay_status.eq('eligible')].copy()
    overall=median_iqr(valid.delay_days)
    pd.DataFrame([{'Eligible patients':len(patient),'Valid delays':len(valid),
                   **overall,'Negative-date conflicts':patient.delay_status.eq('negative_delay_date_conflict').sum(),
                   'Missing initial date':patient.delay_status.eq('missing_initial_date').sum(),
                   'No specialist date':patient.delay_status.eq('no_dated_ENT_or_ID_visit').sum()}]
                 ).to_csv(OUT/'16_overall_summary.csv',index=False)
    by_country,kw_country=grouped(valid,'country_label','country')
    by_phys,kw_phys=grouped(valid,'first_physician_type','initial_physician')
    pd.DataFrame([kw_country,kw_phys]).to_csv(OUT/'16_kruskal_wallis.csv',index=False)
    correlations=pd.DataFrame([
        spearman(valid,'time_res_months','Time from presentation to last known disease identification (months)'),
        spearman(valid,'persistent_at_followup','Persistent/recurrent disease at last follow-up (0/1)'),
        spearman(valid,'any_complication','Any complication recorded at follow-up (0/1)'),
        spearman(valid,'any_intervention_failure','Any intervention instance with treatment failure (0/1)')])
    correlations.to_csv(OUT/'16_spearman_outcomes.csv',index=False)
    # Plots
    fig,ax=plt.subplots(figsize=(8,5))
    if len(valid):ax.hist(valid.delay_days,bins=min(25,max(5,int(np.sqrt(len(valid))))),color='#4C72B0',edgecolor='white')
    ax.set(xlabel='Days from initial physician visit to first ENT/ID visit',ylabel='Patients',
           title=f'Fig 16a. Specialist care delay (n={len(valid)})')
    fig.tight_layout();fig.savefig(OUT/'Fig16a_delay_distribution.png',dpi=300);plt.close(fig)
    for table,filename,title in [(by_country,'Fig16b_delay_by_country.png','Fig 16b. Delay by country'),
                                  (by_phys,'Fig16c_delay_by_initial_physician.png','Fig 16c. Delay by initial physician')]:
        if table.empty:continue
        t=table.iloc[::-1]
        fig,ax=plt.subplots(figsize=(9,max(3,0.6*len(t)+1.5)))
        ax.barh(t.Group.astype(str),t['median'],color='#55A868')
        for y,(_,row) in enumerate(t.iterrows()):
            ax.text(row['median']+1,y,f"n={int(row['n'])}; IQR {row['q1']:.0f}-{row['q3']:.0f}",va='center',fontsize=8)
        ax.set_xlim(left=0,right=max(10,float(t['median'].max())*1.55+10))
        ax.set_xlabel('Median delay (days)');ax.set_title(title)
        fig.tight_layout();fig.savefig(OUT/filename,dpi=300);plt.close(fig)
    scatter=valid[['delay_days','time_res_months']].dropna()
    fig,ax=plt.subplots(figsize=(7,5))
    ax.scatter(scatter.delay_days,scatter.time_res_months,alpha=.55)
    if len(scatter)>=3 and scatter.delay_days.nunique()>1 and scatter.time_res_months.nunique()>1:
        rho,pval=spearmanr(scatter.delay_days,scatter.time_res_months)
        ptext=f'{pval:.3g}' if pval>=0.001 else '<0.001'
        stat_text=f'Spearman rho = {rho:.3f}\np = {ptext}\nn = {len(scatter)}'
    else:
        stat_text=f'Spearman test unavailable\nn = {len(scatter)}'
    ax.text(0.98,0.98,stat_text,transform=ax.transAxes,ha='right',va='top',
            bbox=dict(boxstyle='round',facecolor='white',edgecolor='gray',alpha=0.95),fontsize=10)
    ax.set(xlabel='Delay to specialist care (days)',
           ylabel='Time from presentation to last known disease identification (months)',
           title=f'Fig 16d. Delay vs disease duration (n={len(scatter)})')
    fig.tight_layout();fig.savefig(OUT/'Fig16d_delay_vs_time_res.png',dpi=300);plt.close(fig)
    # Figures 16e-16g: patient-level binary outcomes. Show distributions,
    # descriptive medians, and unadjusted Spearman p-values (not causal effects).
    binary_outcomes = [
        ('persistent_at_followup','Persistent/recurrent disease','Fig16e_delay_vs_persistent_disease.png'),
        ('any_complication','Any documented complication','Fig16f_delay_vs_complications.png'),
        ('any_intervention_failure','Any intervention instance failed','Fig16g_delay_vs_intervention_failure.png'),
        ('fistula_complication','Fistula complication','Fig16h_delay_vs_fistula.png')]
    binary_rows=[]
    for column,label,filename in binary_outcomes:
        d=valid[['delay_days',column]].dropna()
        d=d[d[column].isin([0,1])]
        a=d.loc[d[column].eq(0),'delay_days']; b=d.loc[d[column].eq(1),'delay_days']
        if len(d)>=3 and d.delay_days.nunique()>1 and d[column].nunique()>1:
            rho,p=spearmanr(d.delay_days,d[column])
        else:rho,p=np.nan,np.nan
        binary_rows.append({'Outcome':label,'N':len(d),'N_no':len(a),'N_yes':len(b),
                            'Median_no_days':a.median(),'Median_yes_days':b.median(),
                            'Spearman_rho':rho,'Spearman_p':p})
        fig,ax=plt.subplots(figsize=(7,5))
        if len(a) and len(b):
            ax.boxplot([a,b],showfliers=True)
            ax.set_xticks([1,2])
            ax.set_xticklabels([f'No (n={len(a)})',f'Yes (n={len(b)})'])
        else:
            ax.text(.5,.5,'Insufficient data for two groups',ha='center',va='center',transform=ax.transAxes)
            ax.set_xticks([1,2],['No','Yes'])
        ax.set_ylabel('Days to first ENT/ID visit')
        stat=f'Spearman rho={rho:.3f}, p={p:.3g}' if np.isfinite(p) else 'Spearman test unavailable'
        ax.set_title(f'{label}\n{stat}; n={len(d)}',fontsize=11)
        fig.tight_layout();fig.savefig(OUT/filename,dpi=300);plt.close(fig)
    pd.DataFrame(binary_rows).to_csv(OUT/'16_binary_outcome_figure_statistics.csv',index=False)

    # Sensitivity analysis: exclude patients whose first physician was ENT.
    referral=valid[num(valid.phys).ne(1)]
    sensitivity=[]
    for col,label in [('time_res_months','Disease duration'),
                      ('persistent_at_followup','Persistent disease'),
                      ('any_complication','Any complication'),
                      ('any_intervention_failure','Any intervention failure'),
                      ('fistula_complication','Fistula complication')]:
        sensitivity.append(spearman(referral,col,label))
    st=pd.DataFrame(sensitivity)
    st.to_csv(OUT/'16_sensitivity_excluding_initial_ENT.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,5))
    labels=st.Outcome.tolist(); ys=np.arange(len(st))
    vals=st.rho.to_numpy(dtype=float)
    ax.barh(ys,np.nan_to_num(vals),color='#8172B3')
    ax.set_yticks(ys,labels=labels);ax.invert_yaxis()
    ax.axvline(0,color='black',lw=.8);ax.set_xlabel('Spearman rho (initial ENT excluded)')
    for i,row in st.iterrows():
        if np.isfinite(row.rho):
            ax.text(row.rho+(.012 if row.rho>=0 else -.012),i,
                    f'p={row.p_value:.3g}; n={int(row.n)}',
                    va='center',ha='left' if row.rho>=0 else 'right',fontsize=8)
    ax.set_xlim(min(-.4,np.nanmin(vals)-.18),max(.4,np.nanmax(vals)+.24))
    ax.set_title('Fig 16i. Sensitivity: exclude patients initially seen by ENT')
    fig.tight_layout();fig.savefig(OUT/'Fig16i_sensitivity_excluding_initial_ENT.png',dpi=300);plt.close(fig)

    # Adjusted exploratory logistic models, baseline age and first-physician
    # specialty; exclude treatment modality (potential post-delay mediator).
    # Full physician categories can be sparse, so collapse to ENT vs non-ENT.
    model_rows=[]
    for col,label,filename in [
        ('any_complication','Any complication','Fig16j_adjusted_complications.png'),
        ('fistula_complication','Fistula complication','Fig16k_adjusted_fistula.png')]:
        d=valid[['delay_days','age_at_presentation','phys',col]].copy()
        d['initial_ENT']=num(d.phys).eq(1).astype(float)
        d['delay_30d']=d.delay_days/30.0
        d=d[['delay_30d','age_at_presentation','initial_ENT',col]].dropna()
        d=d[d[col].isin([0,1])]
        result={'Outcome':label,'N':len(d),'Events':int(d[col].sum()),
                'Adjusted_OR_per_30d':np.nan,'CI_low':np.nan,'CI_high':np.nan,
                'p_value':np.nan,'Status':'insufficient data'}
        if len(d)>=30 and d[col].sum()>=10 and (1-d[col]).sum()>=10 and d.delay_30d.nunique()>1:
            try:
                X=sm.add_constant(d[['delay_30d','age_at_presentation','initial_ENT']],has_constant='add')
                fit=sm.GLM(d[col],X,family=sm.families.Binomial()).fit()
                beta=fit.params['delay_30d'];ci=fit.conf_int().loc['delay_30d']
                result.update({'Adjusted_OR_per_30d':np.exp(beta),'CI_low':np.exp(ci.iloc[0]),
                               'CI_high':np.exp(ci.iloc[1]),'p_value':fit.pvalues['delay_30d'],
                               'Status':'fitted'})
            except (ValueError, np.linalg.LinAlgError, OverflowError) as exc:
                result['Status']=f'model failed: {type(exc).__name__}'
        model_rows.append(result)
        fig,ax=plt.subplots(figsize=(7,3.5))
        if result['Status']=='fitted' and np.isfinite(result['CI_high']):
            odds=result['Adjusted_OR_per_30d']
            ax.errorbar(odds,0,xerr=[[odds-result['CI_low']],[result['CI_high']-odds]],
                        fmt='o',capsize=5,color='#4C72B0')
            ax.set_xscale('log');ax.axvline(1,color='gray',linestyle='--')
            ax.set_yticks([0],['Delay per 30 days'])
            ax.set_xlabel('Adjusted odds ratio (95% CI), logarithmic scale')
            ax.set_title(f"{label}: OR {odds:.2f} ({result['CI_low']:.2f}-{result['CI_high']:.2f}); "
                         f"p={result['p_value']:.3g}; n={len(d)}")
        else:
            ax.text(.5,.5,result['Status'],ha='center',va='center',transform=ax.transAxes)
            ax.set_axis_off()
        fig.tight_layout();fig.savefig(OUT/filename,dpi=300);plt.close(fig)
    pd.DataFrame(model_rows).to_csv(OUT/'16_adjusted_logistic_models.csv',index=False)
    print('\nBinary outcome plots:\n',pd.DataFrame(binary_rows).to_string(index=False))
    print('\nSensitivity excluding initial ENT:\n',st.to_string(index=False))
    print('\nExploratory adjusted logistic models:\n',pd.DataFrame(model_rows).to_string(index=False))
    print('ANALYSIS 16: DELAY TO SPECIALIST CARE')
    print('Overall:',overall,'of',len(patient),'eligible records')
    print('\nExclusion/quality flags:\n',patient.delay_status.value_counts().to_string())
    print('\nBy country:\n',by_country.to_string(index=False))
    print('\nBy initial physician:\n',by_phys.to_string(index=False))
    print('\nKruskal-Wallis:\n',pd.DataFrame([kw_country,kw_phys]).to_string(index=False))
    print('\nSpearman correlations (exploratory):\n',correlations.to_string(index=False))
    print('\nOutputs:',OUT)

if __name__=='__main__':main()
