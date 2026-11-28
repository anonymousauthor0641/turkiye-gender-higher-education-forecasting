"""Matplotlib publication figures drawn from actual CSV and reproduced forecasts."""
import pandas as pd
import matplotlib.pyplot as plt
from common import load_data,RESULTS,FIGURES

def main():
    d=load_data()
    fig,ax=plt.subplots(figsize=(9,4.8))
    ax.plot(d.year,d.female_rate,'o-',label='Female (Observed)')
    ax.plot(d.year,d.male_rate,'s-',label='Male (Observed)')
    ax.set(xlabel='Year',ylabel='Higher Education Graduation Rate (%)')
    ax.legend();ax.grid(alpha=.25);fig.tight_layout();fig.savefig(FIGURES/'figure_historical_rates.png',dpi=240);plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.5));ax.plot(d.year,d.gender_gap_pp,'o-')
    ax.axhline(0,linewidth=.8,color='black');ax.set(xlabel='Year',ylabel='Male − Female (percentage points)')
    ax.grid(alpha=.25);fig.tight_layout();fig.savefig(FIGURES/'figure_historical_gender_gap.png',dpi=240);plt.close(fig)
    f=RESULTS/'future_forecasts.csv'
    if not f.exists():return
    f=pd.read_csv(f)
    fig,axs=plt.subplots(1,2,figsize=(13,4.6),sharey=True)
    for ax,model in zip(axs,('ARIMA','Prophet')):
        for gender,marker in [('female','o'),('male','s')]:
            ax.plot(d.year,d[f'{gender}_rate'],marker=marker,markersize=3,label=f'{gender.title()} (Observed)')
            z=f[(f.model==model)&(f.gender==gender)].sort_values('year')
            ax.plot(z.year,z.forecast,marker=marker,linestyle='--',label=f'{gender.title()} (Forecasted)')
            ax.fill_between(z.year,z.lower,z.upper,alpha=.12)
        ax.axvline(2025,linestyle='--',color='gray');ax.set_title(model)
        ax.set_xlabel('Year');ax.set_ylabel('Higher Education Graduation Rate (%)')
        ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(FIGURES/'figure_arima_prophet_forecast.png',dpi=250);plt.close(fig)
if __name__=='__main__':main()
