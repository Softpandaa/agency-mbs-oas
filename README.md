# Option-Adjusted Spread and Interest Rate Risk of an Agency MBS under the LIBOR Market Model

This study builds the option-adjusted spread (OAS) of a 30-year agency pass-through step by step from market quotes, and uses it to ask how prepayment changes the interest rate risk. The interest rate paths come from a three-factor LIBOR market model calibrated to SOFR futures options and swaptions, and the simulated 10-year swap rate drives prepayment.

## Findings

The calibrated model fits the swaptions with a root mean squared error of 1.05 basis points (bp) and the futures options with 0.58 bp. At an assumed price of 100, the OAS is 101 bp. Prepayment cuts the dollar value of 1 bp (DV01) by 53% relative to the same mortgage without prepayment. The share of the DV01 at maturities of 20 to 30 years falls from 71% to 20%, and the convexity turns from 198 to -61. The size of these effects depends on the prepayment parameters, which are assumed.

## Layout

```
data/     committed discount curve, option quotes and forward rate history
src/      analysis modules, every parameter declared once in config.py
report.pdf
```

The report is distributed as a compiled PDF. Its typesetting source is not included.

## Data

`data/discount_curve.csv` holds monthly SOFR discount factors up to 30 years on 31 August 2026, fitted to federal funds futures, SOFR futures and SOFR swap rates from Bloomberg. `data/historical_forwards.csv` holds the daily forward rates of the SOFR curve from 1 May to 31 August 2026, used for the historical correlation.

`data/futures_options.csv` holds 28 put quotes on 10 contracts of 3-month SOFR futures, and `data/swaption_vols.csv` the normal volatilities of 32 at-the-money swaptions, both from Bloomberg on 31 August 2026. The 21 swaptions that end within 30 years enter the calibration.

## Reproducing

Python 3.13.

```
pip install -r requirements.txt
python src/main.py
```

This prints the calibration, OAS and risk results of the report and draws its key rate DV01 figure.
