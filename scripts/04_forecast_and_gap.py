"""2026-28 gender-specific final forecasts and direct gap Linear Drift.
Uses restricted ARIMA selection on entire observed window and Prophet inner CV.
"""
import numpy as np
import pandas as pd
from importlib.util import spec_from_file_location,module_from_spec
from pathlib import Path
from common import load_data,RESULTS
spec=spec_from_file_location('backtest',Path(__file__).with_name('03_backtest.py'))
bt=module_from_spec(spec);spec.loader.exec_module(bt)

def main():
    d=load_data();rows=[]
    for gender in ('female','male'):
        x=d[f'{gender}_rate']
        order,aicc,res=bt.arima.select(x.values)
        p=res.get_forecast(steps=3);pi=np.asarray(p.conf_int(alpha=0.05))
        train=pd.DataFrame({'year':d.year,'value':x})
        setting=bt.select_prophet(train)
        q=bt.prophet_model(train,setting,3)
        for j,year in enumerate(range(2026,2029)):
            rows.extend([
                dict(gender=gender,year=year,model='ARIMA',forecast=float(p.predicted_mean[j]),lower=pi[j,0],upper=pi[j,1],configuration=str(order)),
                dict(gender=gender,year=year,model='Prophet',forecast=q.yhat.iloc[j],lower=q.yhat_lower.iloc[j],upper=q.yhat_upper.iloc[j],configuration=str(setting)),
                dict(gender=gender,year=year,model='Naive',forecast=float(x.iloc[-1]),lower=np.nan,upper=np.nan,configuration='Last observed value')])
    forecasts=pd.DataFrame(rows);forecasts.to_csv(RESULTS/'future_forecasts.csv',index=False)
    gap=[]
    for (year,model),gr in forecasts.groupby(['year','model']):
        v=gr.set_index('gender').forecast
        gap.append(dict(year=year,model=model,gap_pp=float(v['male']-v['female'])))
    initial=float(d.gender_gap_pp.iloc[0]);last=float(d.gender_gap_pp.iloc[-1]);slope=(last-initial)/(2025-2008)
    for year in range(2026,2029):gap.append(dict(year=year,model='Linear Drift',gap_pp=last+(year-2025)*slope))
    pd.DataFrame(gap).to_csv(RESULTS/'future_gender_gap.csv',index=False)
    print(forecasts[['gender','year','model','forecast','configuration']].to_string(index=False))
if __name__=='__main__':main()
