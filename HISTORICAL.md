# Estimating historical parameters
Run locally with Python 3 (standard library). Data stays on your computer.
The input can be Dataset.zip or its extracted BOJ_Master_Dataset.csv.

    py estimate_history.py Dataset.zip --base 2026Q1 --eta 7 --price CPI
    py estimate_history.py Dataset.zip --extra extra_quarterly.csv --base 2026Q1 --eta 7 --price CPI

The eta argument is retained for compatibility and does not enter these regressions. The first command audits the master; the second adds your local series by quarter. Copy extra_template.csv, supply actual observations, and add a row for each quarter. Blank cells mean unavailable. The master ends in 2026Q2. To add a later quarter, first extend the local master. Dates accept YYYYQn or year/month/day or year-month-day.

- Money_Stock: quarterly average nominal money stock; choose a consistent BOJ series. A monetary-base shock and an M2 shock are different experiments. By default supply GDP_Deflator in the supplement; alternatively select --price CPI to use the master's CPI as a price-level proxy.
- Real_Investment: real investment spending (not the capital stock). Use the same currency scale, flow frequency/annualization, price basis and seasonal convention as Real_GDP. Define private versus total investment consistently with government purchases.
- Expected_Inflation_QoQ_pct: expected inflation over the coming quarter, available at the observation date, in percent (0.5 means 0.5%). Historical realized inflation is not a direct observation of expectations. Document any forecasting proxy and avoid future data.
- For chi, use the four columns supplied by sources/chi_quarterly.csv (definitions in CHI.md).

Y, P and nominal M are each divided by their own reference-quarter value (each equals 1 at baseline). Investment and consumption are divided by reference GDP. Use the same scaling in the app. Rates quoted in annual percent are divided by 400 (simple quarterly convention). Each regression uses its own complete quarters. Lambda is the through-origin slope of normalized real balances on normalized output/(1+i). A2 is four times the square root of the through-origin slope of normalized investment on 1/(1+i-expected inflation)^2. These are descriptive fits, not causal effects. Check sample dates, regressor range and RMSE (in normalized dependent-variable units). Chi is the historical wage-equation slope (see CHI.md). No estimates of beta, eta or mu are produced.

For historical event tests, set --end to the last pre-event quarter and choose --base no later than that cutoff. Historical slope estimates need not reproduce the reference equilibrium exactly. Run the app solver separately to check that fit.
