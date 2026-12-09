# Structural event and policy simulation

Each quarter re-solves the course model jointly. The goods market includes an additive net external demand wedge; the price equation multiplies real marginal cost by one plus the cost wedge. The financing wedge is applied symmetrically to the Euler and investment conditions:
```
Y = C + K + G + NX
r_fin = i - expected_inflation + financing_wedge
K = A2² / [16 (1 + r_fin)²]
C2 = A2 sqrt(K) / 2
1/C = beta (1 + r_fin)/C2
Y = A1 L
P = mu P_sticky / [1 - (1-mu) eta/(eta-1) (1 + cost_wedge) chi C / (A1-Y)]
M/P = lambda Y / (1+i)
```
All comparisons start from the same initial state for the selected experiment. Lagged prices partly feed into the sticky price anchor; previous incremental JGB holdings run off by a fixed share. These are assumed transition rules. Consumption, investment and jobs are solved anew each quarter; there is no capital accumulation, endogenous expectation formation, external balance or banking model. Inflation is the quarterly change in the price level. An A₂ announcement can enter before implementation; a later A₁ path is a separate change. Oil shocks enter through marginal costs, lower confidence through the saving preference, recession through external demand, foreign yields through a financing spread, and capacity loss through A₁. Contributions to a common shock channel are added before solving the equations jointly.

| User-selected instrument | Closure and transmission |
| --- | --- |
| Overnight target | Short rate fixed at the requested rate; broad money adjusts to clear the money market. |
| OMO | A net liquidity balance changes modeled reserves and, via a separate assumption, broad money. |
| QE / QQE | Incremental net additions build a JGB holdings stock. Its stock effect changes the term premium; a reserve-creation channel is separate. Under an overnight peg, the money supply adjusts to the rate rather than counting the extra reserves a second time. |
| YCC | Sets an annual upper yield ceiling. If it binds, solve for JGB purchases (up to ¥100tn per quarter in this model). It cannot overlap a fixed QE purchase flow. |
| Government purchases | Adjusts G; no tax or debt feedback. |

The annual long-rate proxy is the pre-event/baseline observed JGB yield plus the term-premium shift plus overnight-to-long pass-through times the short-rate change. The private financing wedge is the configured share of the quarterly equivalent of the term-premium shift; the short rate already enters the model directly. The term-premium shift includes the external financing shock and the JGB stock effect. Reserve amounts are in ¥tn; broad money remains in normalized units. Rates displayed as annual use effective annual equivalents of the quarterly model rates. Dated flows and rate changes are weighted by days active. YCC is applied as a level. The historical 2022 Q4 ceiling is an explicit day-weighted approximation of the regime change. Target solving searches for a feasible crossing within user bounds, choosing the smallest absolute magnitude among crossings found; it is not a global optimizer.

The **Historical Baseline** uses 68 quarters from 2000 Q1–2016 Q4. The **Future Baseline** uses 10 quarters from 2024 Q1–2026 Q2, the latest complete data in the checked-in master. Each baseline averages quarterly government spending shares, labor shares, converted short rates and converted lagged inflation expectations, then reverse-calibrates one consistent equilibrium with normalized GDP, prices and money. The long rate is the window-average observed 10-year JGB yield. The Main Model reset buttons switch the active reference and clear all shocks.

Historical Shocks displays the historical period benchmark separately from the event-specific replay reference. Each replay and its alternatives start from the same pre-event quarter (2008 Q2 or 2014 Q3) so observed outcomes can be indexed to the correct period. The 2022 replay definition is retained for testing but does not appear in the 2000–2016 event menu. The app links to BOJ decisions and identifies omitted measures. The 2008 replay models announced outright purchase increments as net additions; the 2014 replay uses the incremental JGB holdings guideline. Neither reconstructs realized flows. Observations from the checked-in master are used for validation and are never imposed on model paths. The source inputs include revised data and reconstructed early expectations; the replay is not a real-time forecast. See [JAPAN.md](JAPAN.md) for quarter calibration.

All newly added transmission coefficients are editable scenario assumptions, not empirical estimates. Defaults are in `scenario_engine.py`; vary them under **Transmission assumptions and sensitivity**. The application checks market clearing, price setting, production and household/investment optimality each quarter. For historical comparisons, the observed GDP and CPI are indexed to the same pre-event reference as the model. The short-rate observation is the project’s policy-rate proxy. No observed consumption, investment or labor overlays are supplied by the comparison table.
