"""Compare the formation gate to random blocks with the same window count."""
import pandas as pd, numpy as np
from study import net
d=pd.read_csv('results/daily.csv')
rng=np.random.default_rng(20261222)
rows=[]
for pair,g in d.groupby('pair'):
    folds=pd.Series(np.log1p(net(g,10,False)),index=g.fold).groupby(level=0).sum()
    n=g.loc[g.eligible,'fold'].nunique()
    actual=np.expm1(np.log1p(net(g,10,True)).sum())
    draws=rng.random((10000,len(folds))).argsort(axis=1)[:,:n]
    sim=np.expm1(folds.to_numpy()[draws].sum(axis=1))
    rows.append(dict(pair=pair,windows=n,actual=actual,median=np.median(sim),p10=np.quantile(sim,.1),p90=np.quantile(sim,.9),at_least=np.mean(sim>=actual)))
df=pd.DataFrame(rows)
print(df.round(4).to_string(index=False))
df.to_csv('results/placebo.csv',index=False)
