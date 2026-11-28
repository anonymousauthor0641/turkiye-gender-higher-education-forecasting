"""Compare gender-gap predictions without pretending gap PIs are calibrated.
This script is run AFTER 03_backtest.py. 21 paired (origin,horizon) points.
"""
import pandas as pd
from common import load_data,RESULTS,accuracy

def main():
    d=load_data();data=pd.read_csv(RESULTS/'backtest_predictions.csv')
    p=data.pivot(index=['origin','year','horizon','model'],columns='gender',values=['forecast','actual'])
    x=pd.DataFrame({'actual':p['actual']['male']-p['actual']['female'],
                    'forecast':p['forecast']['male']-p['forecast']['female']}).reset_index()
    extra=[];obs=d.set_index('year').gender_gap_pp
    for origin in range(2017,2025):
        history=obs.loc[:origin];slope=(history.iloc[-1]-history.iloc[0])/(len(history)-1)
        for h in range(1,min(3,2025-origin)+1):
            extra.append(dict(origin=origin,year=origin+h,horizon=h,model='Linear Drift',
                actual=float(obs.loc[origin+h]),forecast=float(history.iloc[-1]+h*slope)))
    gap=pd.concat([x,pd.DataFrame(extra)],ignore_index=True)
    gap.to_csv(RESULTS/'backtest_gender_gap.csv',index=False)
    met=[dict(model=model,**accuracy(gr.actual,gr.forecast)) for model,gr in gap.groupby('model')]
    pd.DataFrame(met).to_csv(RESULTS/'gender_gap_metrics.csv',index=False)
    print(pd.DataFrame(met).round(4).to_string(index=False))
if __name__=='__main__':main()
