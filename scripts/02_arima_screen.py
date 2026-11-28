"""AICc exploration versus restricted final candidate set; no Prophet needed."""
import warnings
import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.stats.diagnostic import acorr_ljungbox
from common import load_data,RESULTS
RESTRICTED=[(0,1,0),(1,1,0),(0,1,1),(2,1,0),(0,1,2),(1,1,1)]
EXTENDED=[(p,d,q) for d in (0,1) for p in range(3) for q in range(3) if not (p==q==0 and d==0)]

def aicc(fitted):
    # statsmodels' aicc uses nobs_effective after differencing.
    return float(fitted.aicc)

def fit_arima(values,order):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return ARIMA(np.asarray(values,dtype=float),order=order,trend='t' if order[1]==1 else 'ct',enforce_stationarity=True,enforce_invertibility=True).fit()

def select(values,candidates=RESTRICTED):
    fits=[]
    for order in candidates:
        try:
            res=fit_arima(values,order)
            if not np.isfinite(aicc(res)):continue
            fits.append((order,aicc(res),res))
        except (ValueError,TypeError,RuntimeError,ZeroDivisionError): pass
    if not fits:raise RuntimeError('No estimable ARIMA candidate')
    return min(fits,key=lambda item:item[1])

def main():
    d=load_data();rows=[]
    for sex in ('female','male'):
        x=d[f'{sex}_rate'].values
        # Screen all candidate orders using drift if d=1, linear time trend if d=0.
        for order in EXTENDED:
            try:
                res=fit_arima(x,order)
                lb=float(acorr_ljungbox(res.resid,lags=[5],return_df=True)['lb_pvalue'].iloc[-1])
                rows.append(dict(gender=sex,order=str(order),aic=res.aic,aicc=aicc(res),lb_p_lag5=lb))
            except (ValueError,TypeError,RuntimeError,ZeroDivisionError):pass
        order,score,_=select(x)
        print(f'{sex} restricted final selection: {order}; AICc={score:.4f}')
    pd.DataFrame(rows).sort_values(['gender','aicc']).to_csv(RESULTS/'arima_extended_screen.csv',index=False)
if __name__=='__main__':main()
