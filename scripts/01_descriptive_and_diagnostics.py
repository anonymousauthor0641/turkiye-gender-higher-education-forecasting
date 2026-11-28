"""Dataset QA, ADF, ACF (the ACF plot is descriptive, not proof of stationarity)."""
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf
from common import load_data, RESULTS, FIGURES

def main():
    d=load_data()
    d['gender_gap_pp']=d.male_rate-d.female_rate
    rows=[]
    for sex in ['female','male']:
        series=d[f'{sex}_rate']
        for label, x, regression in [('level_constant',series,'c'),('level_trend',series,'ct'),('first_difference',series.diff().dropna(),'c')]:
            stat,p,*_=adfuller(x,maxlag=2,autolag='AIC',regression=regression)
            rows.append(dict(gender=sex,specification=label,adf_statistic=stat,p_value=p))
    pd.DataFrame(rows).to_csv(RESULTS/'adf_results.csv',index=False)
    fig,ax=plt.subplots(2,2,figsize=(12,7),sharex=True)
    for i,sex in enumerate(['female','male']):
        x=d[f'{sex}_rate']
        plot_acf(x,lags=6,alpha=0.05,ax=ax[i,0],title=f'{sex.title()} - Original Series')
        plot_acf(x.diff().dropna(),lags=6,alpha=0.05,ax=ax[i,1],title=f'{sex.title()} - First Difference')
        for a in ax[i]: a.set_xlabel('Lag (Years)');a.set_ylabel('Autocorrelation')
    fig.tight_layout();fig.savefig(FIGURES/'acf_original_and_first_difference.png',dpi=220);plt.close(fig)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
