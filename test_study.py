from study import run, inputs, net
import numpy as np
import pandas as pd

def test_execution_and_boundaries():
    d,f=run(inputs().iloc[:520],'PEP/KO')
    assert (f.train_end<f['first']).all()
    assert d.entry.sum()>0
    for _,g in d.groupby('fold'):
        assert g.iloc[0].target==0 and g.iloc[-1].target==0
        assert g.held.equals(g.target.shift(fill_value=0))
        assert (g.loc[g.held==0,'gross']==0).all()
    assert np.all(net(d,20,False)<=net(d,10,False))
    assert (net(d,10,True)[~d.eligible]==0).all()

def test_no_same_close_or_future_signal():
    p=inputs().iloc[:520].copy()
    d,_=run(p,'PEP/KO')
    k=d.index[d.entry==1][0]
    p.loc[d.date[k]:,'PEP']*=1.4
    changed,_=run(p,'PEP/KO')
    pd.testing.assert_frame_equal(d.iloc[:k+1],changed.iloc[:k+1])
