from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "turkiye_gender_higher_education_2008_2025.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures" / "reproduced"
RESULTS.mkdir(exist_ok=True, parents=True)
FIGURES.mkdir(exist_ok=True, parents=True)

def load_data():
    df = pd.read_csv(RAW)
    assert list(df.year) == list(range(2008, 2026))
    assert not df.isna().any().any()
    assert np.allclose(df.male_rate - df.female_rate, df.gender_gap_pp)
    return df

def accuracy(actual, forecast):
    a=np.asarray(actual,dtype=float); p=np.asarray(forecast,dtype=float)
    mask=np.isfinite(a)&np.isfinite(p); a=a[mask];p=p[mask]
    if len(a)==0:return dict(n=0,MAE=np.nan,RMSE=np.nan,sMAPE=np.nan)
    return dict(n=len(a),MAE=np.mean(abs(a-p)),RMSE=np.sqrt(np.mean((a-p)**2)),sMAPE=100*np.mean(2*abs(a-p)/(abs(a)+abs(p))))
