# Model design and interpretation

## Data
Observed percentages: female 4.6→16.8 and male 7.1→17.3 (2008→2025). Gender gap = male − female (percentage points), 2.5→0.5.

## Rolling origins
Training includes 2008 through origin (inclusive). Eight origins 2017..2024. Observed test years stop at 2025, producing 21 forecast/observed comparisons per model and gender.

## ARIMA: avoid confusing model identification stages
The initial exploratory extended screen produced female ARIMA(1,1,2) AICc 10.7373 and male (0,1,0) AICc 17.0566. The **restricted** candidate set for rolling validation/future forecasts is `(0,1,0), (1,1,0), (0,1,1), (2,1,0), (0,1,2), (1,1,1)` with a drift. This excludes (1,1,2). Avoid narrating the broad winner as the final forecast order. An independent output-specific re-run is needed to verify exact forecasts.

## Prophet
Candidate combinations: 2 or 5 changepoints × prior scale .01/.05/.10. Low regularization flexibility .01 vs baseline .05 vs higher .10; no special days or seasonality. The final selected full-sample reported settings were female `(5,.05)`, male `(5,.10)`.

## Gap and uncertainty
ARIMA/Prophet/Naive produce separately forecasted female and male rates, then gap = male − female. Linear Drift models historical gap directly. Error score for gap is distinct from error score for rates. Confidence *interval* (parameter) and prediction *interval* (future observation) should not be confused. Female first-differenced ADF in original analyses had p=.2223, so avoid asserting stationarity was proven.
