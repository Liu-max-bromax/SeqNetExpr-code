from pathlib import Path
import itertools, json, sys
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
D=Path(__file__).resolve().parent
data=pd.read_csv(D/'matched.tsv.gz',sep='\t')
assert np.isfinite(data[['observed','seq','graph','covered']]).all().all()
assert not data.duplicated(['task','seed','condition','gene']).any()
assert set(data.seed)=={42,456,1024} and data.task.nunique()==18
assert data.observed.min()>=0
def metrics(y,p):
    r=np.corrcoef(y,p)[0,1]
    rs=np.corrcoef(rankdata(y),rankdata(p))[0,1]
    return r,1-np.sum((y-p)**2)/np.sum((y-y.mean())**2),rs
rows=[]
for (task,seed,condition),g in data.groupby(['task','seed','condition'],sort=True):
    y,s,p,c=[g[k].to_numpy() for k in ('observed','seq','graph','covered')]
    c=c.astype(bool)
    y0=y-y.mean()
    zero=(y==0).mean(); low=(y<=1).mean()
    original={k:metrics(y,v) for k,v in [('seq',s),('graph',p)]}
    for pct in (5,10,20):
        threshold=np.quantile(y,1-pct/100)
        hi=y>=threshold
        row=dict(task=task,seed=seed,condition=condition,top_pct=pct,n_genes=len(y),n_high=hi.sum(),n_covered=c.sum(),zero_fraction=zero,low_including_zero=low,median_label=np.median(y),mean_label=y.mean(),q90_label=np.quantile(y,.90),high_cut=threshold,high_fraction=hi.mean(),coverage=c.mean(),coverage_high=c[hi].mean(),coverage_rest=c[~hi].mean(),sst_share=np.sum(y0[hi]**2)/np.sum(y0**2))
        for name,v in [('seq',s),('graph',p)]:
            cross=y0*(v-v.mean())
            row[name+'_cov_share']=np.sum(cross[hi])/np.sum(cross)
            row[name+'_r_component_high']=row[name+'_cov_share']*original[name][0]
            ry,rv=rankdata(y),rankdata(v)
            rp=(ry-ry.mean())*(rv-rv.mean())
            row[name+'_rank_cov_share']=rp[hi].sum()/rp.sum()
            row[name+'_rho_component_high']=row[name+'_rank_cov_share']*original[name][2]
            for j,metric in enumerate(('r','r2','rho')):
                row[f'{name}_{metric}']=original[name][j]
            for which,msk in [('rest',~hi),('high',hi)]:
                scores=metrics(y[msk],v[msk])
                for metric,num in zip(('r','r2','rho'),scores):
                    row[f'{name}_{metric}_{which}']=num
        for metric in ('r','r2','rho'):
            for extra in ('','_rest','_high'):
                row['delta_'+metric+extra]=row['graph_'+metric+extra]-row['seq_'+metric+extra]
        row['cover_excess']=row['coverage_high']-row['coverage_rest']
        for metric in ('r','rho'):
            row['delta_'+metric+'_component_high']=row['graph_'+metric+'_component_high']-row['seq_'+metric+'_component_high']
        se_gain=(y-s)**2-(y-p)**2
        row['delta_r2_component_high']=se_gain[hi].sum()/(y0@y0)
        assert np.isclose(se_gain.sum()/(y0@y0),row['delta_r2'])
        for tag,msk in [('high_cov',hi&c),('high_uncov',hi&~c),('rest_cov',~hi&c),('rest_uncov',~hi&~c)]:
            row['n_'+tag]=msk.sum()
            row['mae_gain_'+tag]=np.mean(np.abs(s[msk]-y[msk])-np.abs(p[msk]-y[msk])) if msk.any() else np.nan
        # Within the high group compare at a common observed-expression distribution.
        bins=np.unique(np.quantile(y[hi],np.linspace(0,1,6)[1:-1]))
        stratum=np.searchsorted(bins,y,side='right')
        err_gain=np.abs(s-y)-np.abs(p-y)
        common=[]
        for b in np.unique(stratum[hi]):
            mask=hi&(stratum==b)
            cc,uu=mask&c,mask&~c
            if cc.sum()>=5 and uu.sum()>=5:
                common.append((mask.sum(),err_gain[cc].mean(),err_gain[uu].mean()))
        row['high_bins_matched']=len(common)
        row['high_matched_fraction']=sum(v[0] for v in common)/hi.sum()
        for idx,flag in ((1,'covered'),(2,'uncovered')):
            row['matched_mae_gain_'+flag]=sum(v[0]*v[idx] for v in common)/sum(v[0] for v in common) if common else np.nan
        rows.append(row)
details=pd.DataFrame(rows)
def avg(df,keys):
    return df.drop(columns=['seed','condition'],errors='ignore').groupby(keys).mean(numeric_only=True).reset_index()
split=details.drop(columns='condition').groupby(['top_pct','task','seed']).mean(numeric_only=True).reset_index()
tasks=avg(split,['top_pct','task'])
tasks['species']=tasks.task.str.split('_').str[0]
tasks['group']=np.where(tasks.species.isin(['human','mouse','zebrafish','crayfish']),'animal','plant')
species=avg(tasks,['top_pct','group','species'])
checks=[]
ref_file=D/'reference_metrics.json'
refs=json.loads(ref_file.read_text(encoding='utf8'))
for row in tasks[tasks.top_pct==10].to_dict('records'):
    for model in ('seq','graph'):
        for metric,k in [('r','pearson'),('r2','r2'),('rho','spearman')]:
            expected=refs[row['task']][model][k]
            actual=row[model+'_'+metric]
            checks.append(dict(task=row['task'],model=model,metric=k,reference=expected,actual=actual,difference=actual-expected))
checkframe=pd.DataFrame(checks)
assert len(checkframe)==108 and checkframe.difference.abs().max()<1e-6
assert len(split[split.top_pct==10])==54 and len(details[details.top_pct==10])==126
checkframe.to_csv(D/'reference_check.csv',index=False)
def assoc(frame,x,y):
    return spearmanr(frame[x],frame[y]).statistic
assocrows=[]
for pct in (5,10,20):
    sp=species[species.top_pct==pct].reset_index(drop=True)
    tk=tasks[tasks.top_pct==pct]
    animals=sp.group=='animal'
    for x in ('coverage_high','cover_excess','coverage'):
        for y in ('delta_r','delta_r2','delta_rho'):
            xs=np.concatenate([rankdata(sp.loc[m,x])-np.mean(rankdata(sp.loc[m,x])) for m in (animals,~animals)])
            yr=[rankdata(sp.loc[m,y])-np.mean(rankdata(sp.loc[m,y])) for m in (animals,~animals)]
            base=np.dot(xs,np.concatenate(yr))
            perm=np.array([np.dot(xs,np.array(a+b)) for a in itertools.permutations(yr[0]) for b in itertools.permutations(yr[1])])
            stat=base/np.sqrt((xs@xs)*sum(v@v for v in yr))
            assocrows.append(dict(top_pct=pct,predictor=x,outcome=y,rho_tasks=assoc(tk,x,y),rho_species=assoc(sp,x,y),rho_animals=assoc(sp[animals],x,y),rho_plants=assoc(sp[~animals],x,y),rho_within_groups=stat,p_within_groups=np.mean(np.abs(perm)>=abs(base)-1e-10),n_permutations=len(perm)))
for f,n in [(tasks,'tasks'),(split,'splits'),(details,'conditions'),(species,'species'),(pd.DataFrame(assocrows),'associations')]:
    f.to_csv(D/(n+'.csv'),encoding='utf-8-sig',index=False,float_format='%.9g')
print('Largest deviations',checkframe.reindex(checkframe.difference.abs().sort_values(ascending=False).index).head(7).to_string(index=False))
t=tasks[tasks.top_pct==10]
print(t[['task','zero_fraction','low_including_zero','coverage_high','coverage_rest','graph_cov_share','sst_share','graph_r','graph_r_rest','delta_r','delta_r_rest']].round(4).to_string(index=False))
print('Summary')
for k in ['zero_fraction','low_including_zero','graph_cov_share','seq_cov_share','sst_share','delta_r','delta_r_rest','graph_r','graph_r_rest','graph_rho','graph_rho_rest','graph_r2','graph_r2_rest','delta_r2','delta_r2_rest','delta_rho','delta_rho_rest']:
    print(k,*(round(v,5) for v in [t[k].min(),t[k].median(),t[k].max()]))
print(pd.DataFrame(assocrows).query("outcome=='delta_r'").round(4).to_string(index=False))
print('observations',len(data),'conditions',len(details[details.top_pct==10]),'highcov>rest',sum(t.coverage_high>t.coverage_rest),'delta_r_rest>0',sum(t.delta_r_rest>0))
