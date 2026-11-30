# Time Series Backtester

Measures forecasting baselines at several horizons using a rolling-origin split. It compares last value, trailing mean, and seasonal-naive predictions on dated daily demand.

Use Python 3.10 or newer.

```bash
python backtest.py examples/daily.csv --period 7 --minimum 14 --horizon 3 --step 3
python -m unittest -v
```

The CLI requires contiguous daily input with `date,units`. Each forecast sees only rows before its origin. Reports include predictions and actuals by fold, MAE and WAPE by horizon, and the evaluation count. WAPE is null when actual demand sums to zero. Overlapping horizons are permitted when step is shorter than horizon. The checked-in example uses a short synthetic weekly pattern.

[Example report](examples/report.json)

**Türkçe:** İleri tarihleri eğitimde kullanmadan üç tahmin yöntemini yürüyen test pencereleriyle değerlendirir. Yapay zekâ destekli portfolyo projesidir.
