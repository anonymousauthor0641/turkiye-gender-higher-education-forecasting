# Pre-publication reproduction checklist

- [ ] Verify every CSV observation against original TurkStat table (category, population denominator, access date).
- [ ] Add authoritative TurkStat source URL and formal citation to README.
- [ ] Execute all scripts in a pinned Colab session, capture Python/library versions.
- [ ] Compare AICc computation conventions with original Colab (statsmodels AICc, enforce_stationarity/invertibility, trend).
- [ ] Confirm restricted ARIMA selection and final female ARIMA(0,1,2) in original Colab code.
- [ ] Compare Prophet inner validation settings and selected final configurations.
- [ ] Compare regenerated 2026–28 forecasts, gap, validation metrics and PI coverage to `data/reference/`.
- [ ] Report differences openly; do not edit reference CSVs to match without provenance.
- [ ] Include final manuscript citation and DOI once available.
- [ ] Choose appropriate license after reviewing TurkStat data redistribution terms.
