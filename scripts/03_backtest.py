"""Nested expanding-window 2017-2024; evaluate horizons <=2025, 21 pairs / gender.
CAUTION: Expensive (Prophet inner CV repeated across origins). No future observations
are used for hyperparameter selection at an outer origin. Run from scripts/ folder
or `python scripts/03_backtest.py` from the repository root.
"""
import warnings
import numpy as np
import pandas as pd
from prophet import Prophet
from common import load_data,RESULTS,accuracy
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
spec=spec_from_file_location('arima_screen',Path(__file__).with_name('02_arima_screen.py'))
arima=module_from_spec(spec);spec.loader.exec_module(arima)
PROPHET_GRID=[(n,cp) for n in (2,5) for cp in (0.01,0.05,0.10)]

def prophet_model(train,settings,horizon,interval_width=0.95):
    n,cp=settings
    dat=pd.DataFrame({'ds':pd.to_datetime(train.year.astype(str)+'-01-01'),'y':train.value.values})
    m=Prophet(growth='linear',n_changepoints=n,changepoint_prior_scale=cp,
      yearly_seasonality=False,weekly_seasonality=False,daily_seasonality=False,
      interval_width=interval_width,uncertainty_samples=1000)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore'); m.fit(dat)
    future=pd.DataFrame({'ds':pd.date_range(f'{train.year.max()+1}-01-01',periods=horizon,freq='YS')})
    f=m.predict(future)
    return f[['yhat','yhat_lower','yhat_upper']].reset_index(drop=True)

def select_prophet(train, max_h=3):
    # Inner chronological origins from 2015 (>=8 training obs) up to the
    # calendar year BEFORE the outer forecast origin; compare only observed targets.
    origin_year=int(train.year.max())
    scores=[]
    for setting in PROPHET_GRID:
        actual=[];pred=[]
        for origin in range(2015,origin_year):
            tr=train[train.year<=origin]
            h=min(max_h,origin_year-origin)
            if h<1:continue
            try:
                got=prophet_model(tr,setting,h)
            except Exception:continue
            actual.extend(train.set_index('year').loc[list(range(origin+1,origin+h+1)),'value'].tolist())
            pred.extend(got.yhat.tolist())
        scores.append((accuracy(actual,pred)['MAE'],setting))
    return min(scores,key=lambda x:(np.inf if np.isnan(x[0]) else x[0],x[1]))[1]

def predictions(data, gender):
    vals=data.set_index('year')[f'{gender}_rate'];out=[]
    for origin in range(2017,2025):
        train=pd.DataFrame({'year':vals.loc[:origin].index,'value':vals.loc[:origin].values})
        h=min(3,2025-origin)
        order,_,res=arima.select(train.value.values)
        af=res.get_forecast(steps=h); api=af.conf_int(alpha=0.05)
        ap=np.asarray(af.predicted_mean); ali=np.asarray(api)[:,0];aui=np.asarray(api)[:,1]
        setting=select_prophet(train)
        pf=prophet_model(train,setting,h)
        for j,year in enumerate(range(origin+1,origin+h+1)):
            common=dict(gender=gender,origin=origin,year=year,horizon=j+1,actual=float(vals.loc[year]))
            out.append(dict(**common,model='ARIMA',forecast=ap[j],lower=ali[j],upper=aui[j],configuration=str(order)))
            out.append(dict(**common,model='Prophet',forecast=float(pf.yhat.iloc[j]),lower=float(pf.yhat_lower.iloc[j]),upper=float(pf.yhat_upper.iloc[j]),configuration=str(setting)))
            out.append(dict(**common,model='Naive',forecast=float(train.value.iloc[-1]),lower=np.nan,upper=np.nan,configuration='Last observed value'))
    return out

def main():
    d=load_data()
    rows=predictions(d,'female')+predictions(d,'male')
    pd.DataFrame(rows).to_csv(RESULTS/'backtest_predictions.csv',index=False)
    metrics=[]
    for (sex,model),a in pd.DataFrame(rows).groupby(['gender','model']):
        metrics.append(dict(gender=sex,model=model,**accuracy(a.actual,a.forecast),
            nominal_95_PI_coverage=(a.actual.between(a.lower,a.upper).mean() if model!='Naive' else np.nan)))
    pd.DataFrame(metrics).to_csv(RESULTS/'backtest_metrics.csv',index=False)
    print(pd.DataFrame(metrics).round(4).to_string(index=False))
if __name__=='__main__':main()
