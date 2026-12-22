"""Fixed universe. Estimate on past prices, execute at the NEXT close."""
from pathlib import Path
from importlib.metadata import distribution
import numpy as np
import pandas as pd
from pairs_lab import fit_formation, Config, position_from_z

PAIRS=['PEP/KO','AAPL/MSFT','JPM/BAC','XOM/CVX','MRK/PFE']
def inputs():
    path=distribution('skfolio').locate_file('skfolio/datasets/data')
    def read(name):
        return pd.read_csv(path/(name+'.csv.gz'),index_col='Date',parse_dates=True)
    return read('sp500_dataset').join(read('sp500_index'),how='inner').loc['2000':]

def run(frame,pair,window=252):
    y,x=pair.split('/')
    p=frame[[y,x,'SP500']]
    assert p.index.is_unique and p.index.is_monotonic_increasing and np.isfinite(p).all().all() and (p>0).all().all()
    cfg=Config()
    prices=p[[y,x]].to_numpy()
    market=p.SP500.to_numpy()
    # Daily pre-trade state classification based on trailing index closes.
    log=np.log(prices)
    out=[];folds=[]
    for start in range(window,len(p),63):
        end=min(start+63,len(p))
        model=fit_formation(p.iloc[start-window:start],y,x)
        ok=model['coint_p']<.05
        beta=model['beta']
        unit=np.array([1.,-beta])/(1+abs(beta))
        spread=pd.Series(log[start-30:end,0]-beta*log[start-30:end,1])
        z=((spread-spread.rolling(30).mean())/spread.rolling(30).std()).to_numpy()[30:]
        # t: earn previous holdings' return, then execute t-1 signal at t close.
        held=queued=0
        weights=np.zeros(2)
        for t in range(start,end):
            asset_return=prices[t]/prices[t-1]-1
            gross=float(weights@asset_return)
            drift=weights*(1+asset_return)/(1+gross)
            target=queued if t<end-1 else 0
            new=unit*target
            turn=float(np.abs(new-drift).sum())
            out.append([p.index[t],pair,start,ok,market[t-1]>=market[t-64],held,target,int(target!=0 and held==0),gross,turn])
            held=target;weights=new
            queued=position_from_z(z[t-start],held,cfg) if t<end-2 else 0
        folds.append(dict(pair=pair,train_end=p.index[start-1],first=p.index[start],last=p.index[end-1],eligible=ok,**model))
    return pd.DataFrame(out,columns='date pair fold eligible rising held target entry gross turnover'.split()),pd.DataFrame(folds)

def net(d,bps,gate):
    gross=d.gross.to_numpy()
    traded=d.turnover.to_numpy()
    return np.where(d.eligible if gate else True,gross-bps/10000*traded,0.)

def metrics(r):
    eq=np.cumprod(np.r_[1,1+r])
    return dict(total=eq[-1]-1,cagr=eq[-1]**(252/len(r))-1,drawdown=(eq/np.maximum.accumulate(eq)-1).min(),
                sharpe=np.sqrt(252)*r.mean()/r.std(ddof=1) if r.std()>0 else None)
def main():
    p=inputs();path=Path('results');path.mkdir(exist_ok=True)
    daily=[];windows=[];table=[];regimes=[];series={}
    for pair in PAIRS:
        d,f=run(p,pair)
        daily.append(d);windows.append(f)
        for gate in [False,True]:
            active=d.eligible if gate else np.ones(len(d),dtype=bool)
            for cost in [0,5,10,20,30]:
                r=net(d,cost,gate)
                base=dict(pair=pair,gate=gate,bps=cost)
                table.append(dict(**base,**metrics(r),windows=len(f),enabled=int(f.eligible.sum()) if gate else len(f),
                                  trades=d.entry[active].sum(),exposure=(active & d.held.ne(0)).mean()))
                for up in [True,False]:
                    part=r[d.rising.to_numpy()==up]
                    regimes.append(dict(**base,rising=up,days=len(part),mean_bps=part.mean()*1e4,compound=np.prod(1+part)-1))
                eq=np.cumprod(1+r)
                series[f'{pair}_{int(gate)}_{cost}']=[round(float(v),5) for v in eq[::21]]+[round(float(eq[-1]),5)]
    for name,df in [('daily',pd.concat(daily)),('folds',pd.concat(windows)),('metrics',pd.DataFrame(table)),('regimes',pd.DataFrame(regimes))]:
        df.to_csv(path/(name+'.csv'),index=False)
    import json
    series['dates']=list(d.date.dt.strftime('%Y-%m-%d')[::21])+[str(d.date.iloc[-1].date())]
    (path/'series.json').write_text(json.dumps(series))
    print(d.date.min(),d.date.max(),len(d))
    print(pd.DataFrame(table).query('bps==10')[['pair','gate','total','drawdown','enabled','windows','trades']].round(4))
if __name__=='__main__':main()
