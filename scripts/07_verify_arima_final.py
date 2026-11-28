"""Independently verify the article's reported final ARIMA 2026-2028 forecasts.
No Prophet dependency required. Uses only restricted AICc selection.
"""
import pandas as pd
import numpy as np
from importlib.util import spec_from_file_location, module_from_spec
from pathlib import Path
from common import load_data,RESULTS
spec=spec_from_file_location('arima',Path(__file__).with_name('02_arima_screen.py'))
arima=module_from_spec(spec);spec.loader.exec_module(arima)

def main():
    d=load_data();out=[]
    for gender in ('female','male'):
        x=d[f'{gender}_rate'].values
        order,score,res=arima.select(x)
        f=res.get_forecast(3)
        ci=np.asarray(f.conf_int(alpha=.05))
        for h,year in enumerate(range(2026,2029)):
            out.append(dict(gender=gender,year=year,order=str(order),aicc=score,
                            forecast_percent=float(f.predicted_mean[h]),
                            lower_nominal_95_PI=float(ci[h,0]),upper_nominal_95_PI=float(ci[h,1])))
    out=pd.DataFrame(out)
    out.to_csv(RESULTS/'verified_arima_final_2026_2028.csv',index=False)
    print(out.round(4).to_string(index=False))
if __name__=='__main__':main()
