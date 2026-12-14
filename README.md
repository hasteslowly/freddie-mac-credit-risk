# Mortgage Credit Risk and Expected Loss

This course project applies credit-risk models to Freddie Mac single-family mortgage data. It trains on 2015-2020 loans, validates estimates on a held-out sample, then scores active 2023-2026 loans in a Streamlit dashboard.

For each active loan, the code estimates probability of default (PD), loss given default (LGD), and exposure at default (EAD), then calculates:

```text
Expected Loss = PD x LGD x EAD
```

The dashboard compares the current book under baseline, moderate, and severe stress scenarios.

## What the analysis found

The calibration sample included 300,000 origination records and 16,159,070 monthly performance records. Logistic regression had an AUC of 0.865 after special missing-value codes were handled; the random-forest comparison had an AUC of 0.628. The LGD model's holdout R-squared was 0.082, based on 193 usable loss observations, so LGD estimates have substantial uncertainty.

The current-book files contained 162,500 originations. The dashboard retained 136,077 loans with positive latest observed balances. Portfolio expected loss was estimated at $3.421 million under baseline assumptions, $5.351 million under moderate stress, and $7.702 million under severe stress.

![Estimated expected loss by stress scenario](stress_scenario_expected_loss.svg)

The severe macro shock sizes follow the Federal Reserve's 2026 severely adverse scenario: unemployment rises 5.5 percentage points and house prices fall 30%. The moderate scenario uses half those macro shocks. The PD multipliers and LGD increases applied to the two stress scenarios are sensitivity assumptions chosen for this project; the loan-level model does not estimate macroeconomic effects on PD or LGD. These are hypothetical scenario results, not forecasts.

## Data

The Freddie Mac loan-level files are not included in this repository. Download or access them through Freddie Mac's [Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset), subject to its current terms. Do not commit the raw files, loan-level score tables, or other outputs that could reveal or reconstruct individual records.

From the repository root, the script expects this local directory structure:

```text
project/
└── data/
    └── raw/
        ├── calibration_2015_2020/
        │   ├── 2015/sample_orig_2015.txt
        │   ├── 2015/sample_perf_2015.txt
        │   └── ...
        └── current_book_2023_2026/
            ├── 2023/sample_orig_2023.txt
            ├── 2023/sample_perf_2023.txt
            └── ...
```

Each year from 2015 through 2020 needs its calibration origination and performance files. Each year from 2023 through 2026 needs its current-book origination and performance files. Keep `project/data/raw/` out of Git.

## Run the dashboard

Install the packages:

```powershell
python -m pip install -r requirements.txt
```

From the repository root, start the dashboard:

```powershell
python -m streamlit run .\Final_Project_Credit_Risk_Dashboard.py
```

The full calibration step reads large monthly performance files, so the first dashboard load may take a few minutes.

## Methods and validation

- PD: logistic regression; random forest is retained as a comparison model.
- LGD: linear regression trained on loans with recorded losses; predictions are clipped to the 0-1 range.
- Historical EAD validation: average balance remaining at default as a share of original balance.
- Current-book EAD: each active loan's latest observed positive unpaid principal balance.
- Expected-loss validation: compare PD, LGD, and EAD estimates with the held-out historical sample, then group loans by expected loss to review risk ranking.
- Stress analysis: apply stated PD multipliers and LGD increases, with the macro shock sizes shown in the dashboard.

## Limitations

The LGD model has weak holdout fit, and the default sample is small relative to the full calibration set. The unemployment and house-price paths provide external scenario context, but the PD and LGD responses are not estimated from Freddie Mac data. The results should be read as a course-project sensitivity analysis, not as a lending decision tool or an economic forecast.

## References

- Freddie Mac, [Single-Family Loan-Level Dataset](https://www.freddiemac.com/research/datasets/sf-loanlevel-dataset).
- Federal Reserve Board, [2026 Stress Test Scenarios](https://www.federalreserve.gov/publications/2026-stress-test-scenarios.htm).


## Model validation chart

![PD and LGD model validation summary](model_validation.svg)

The PD chart compares held-out AUC for logistic regression (0.865) and random forest (0.628); 0.50 is random ranking. LGD holdout R² is 0.082 from 193 usable observations, indicating weak fit.
