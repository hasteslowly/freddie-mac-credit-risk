"""FIN 5633 Computational Finance
Final project: Freddie Mac mortgage credit risk and expected loss

This end-to-end script loads the 2015-2020 calibration sample, fits the
probability-of-default and loss-given-default models, estimates exposure at
default, validates expected loss, and scores the 2023-2026 current book.
It uses each active current-book loan's latest observed unpaid balance and
displays baseline, moderate, and severe stress scenarios in Streamlit.

The dashboard applies defined baseline, moderate, and severe macro scenarios.
The scenario-to-PD/LGD mapping is a transparent sensitivity assumption, not a
relationship estimated from a macroeconomic time-series model. Model limitations
are described in the final project write-up.

Run from the repository root. Place the Freddie Mac files in the folder structure
described in README.md; do not commit the source data or loan-level score exports.
"""

#Import needed Library
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


# Local Freddie Mac data folder, relative to the repository root.
DATA_PATH = "project/data/raw"
CALIBRATION_YEARS = [2015, 2016, 2017, 2018, 2019, 2020]
CURRENT_BOOK_YEARS = [2023, 2024, 2025, 2026]
ORIG_COLUMNS = [
    "credit_score", "first_payment_date", "first_time_homebuyer_flag", "maturity_date",
    "msa", "mi_pct", "num_units", "occupancy_status", "cltv", "dti", "original_upb",
    "ltv", "interest_rate", "channel", "ppm_flag", "amortization_type", "property_state",
    "property_type", "postal_code", "loan_id", "loan_purpose", "original_loan_term",
    "num_borrowers", "seller_name", "super_conforming_flag", "pre_harp_loan_id",
    "special_eligibility_program", "harp_indicator", "property_valuation_method",
    "io_indicator", "vantage_score",
]

PERF_COLUMNS = [
    "loan_id", "period", "current_upb", "delinquency_status", "loan_age",
    "months_to_maturity", "defect_settlement_date", "modification_flag",
    "zero_balance_code", "zero_balance_date", "current_interest_rate",
    "non_interest_bearing_upb", "ddlpi", "mi_recoveries", "net_sales_proceeds",
    "non_mi_recoveries", "total_expenses", "legal_costs", "maintenance_costs",
    "taxes_insurance", "misc_expenses", "actual_loss", "cumulative_mod_cost",
    "interest_rate_step_indicator", "payment_deferral_flag", "eltv",
    "zero_balance_removal_upb", "delinquent_accrued_interest",
    "delinquency_disaster_flag", "borrower_assistance_plan",
    "current_period_mod_cost", "interest_bearing_upb", "mi_cancellation_indicator",
    "servicer_name", "bankruptcy_cramdown_costs",
]

#loading the data
def load_year(folder, year):
    orig_path = f"{DATA_PATH}/{folder}/{year}/sample_orig_{year}.txt"
    perf_path = f"{DATA_PATH}/{folder}/{year}/sample_perf_{year}.txt"

    # Files are pipe-delimited and have no header row
    orig = pd.read_csv(orig_path, sep="|", names=ORIG_COLUMNS)
    perf = pd.read_csv(perf_path, sep="|", names=PERF_COLUMNS)

    return orig, perf


def load_all(folder, years):
    orig_list = []  # will hold each year's orig DataFrame
    perf_list = []  # will hold each year's perf DataFrame
    for year in years:
        # reuse load_year for each individual year
        orig, perf = load_year(folder, year)
        orig_list.append(orig)
        perf_list.append(perf)

    # glue all years together into one big table each
    orig_all = pd.concat(orig_list, ignore_index=True)
    perf_all = pd.concat(perf_list, ignore_index=True)

    return orig_all, perf_all


def is_default_code(zero_balance_code):
    """Recognize default codes stored as 3/9, '3'/'9', or '03'/'09'."""
    codes = zero_balance_code.astype("string").str.strip()
    codes = codes.str.replace(r"\.0$", "", regex=True).str.lstrip("0")
    return codes.isin(["3", "9"])


def build_default_flag(perf_all):
    # Freddie Mac codes 03 and 09 indicate a completed default resolution.
    is_default_row = is_default_code(perf_all["zero_balance_code"])

    # for each loan, check if ANY of its rows were flagged as default
    default_flag = is_default_row.groupby(perf_all["loan_id"]).any()

    return default_flag


if __name__ == "__main__":
    orig_all, perf_all = load_all("calibration_2015_2020", CALIBRATION_YEARS)
    print(orig_all.shape)
    print(perf_all.shape)

    # test the new function
    default_flag = build_default_flag(perf_all)
    print(default_flag.value_counts())

    # attach the default label onto the loan-level table using loan_id as the lookup key
    orig_all["default_flag"] = orig_all["loan_id"].map(default_flag)
    print(orig_all["default_flag"].value_counts())

    # count missing values in each column
    print(orig_all.isnull().sum())
        # features going into the PD model
    FEATURES = [
        "credit_score", "dti", "cltv", "ltv", "interest_rate", "mi_pct",
        "num_units", "num_borrowers", "original_upb", "occupancy_status",
        "loan_purpose", "channel", "property_type", "first_time_homebuyer_flag",
        "amortization_type",
    ]

    X = orig_all[FEATURES]
    y = orig_all["default_flag"]
    print(X.dtypes)
    X = pd.get_dummies(X)
        # split into training data (80%) and test data (20%), keeping the same default rate in both
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    print(X_train.shape, X_test.shape)
    print(X.shape)
    print(X.dtypes)
        # msa missing = property is not in a metro area; 0 means "no MSA"
    orig_all["msa"] = orig_all["msa"].fillna(0)

    # special_eligibility_program missing = not enrolled in any special program
    orig_all["special_eligibility_program"] = orig_all["special_eligibility_program"].fillna("none")

    # pre_harp_loan_id is just a link to another loan's ID, not a risk factor — drop it
    orig_all = orig_all.drop(columns=["pre_harp_loan_id"])

    print(orig_all.isnull().sum())

    # fit a logistic regression model on the training data
    log_reg = LogisticRegression(max_iter=1000)
    log_reg.fit(X_train, y_train)

    # get each test loan's predicted probability of default
    y_pred_proba = log_reg.predict_proba(X_test)[:, 1]

    # AUC: how well the model ranks actual defaults above non-defaults
    auc = roc_auc_score(y_test, y_pred_proba)
    print("Logistic Regression AUC:", auc)

    # fit a random forest model on the same training data
    rf = RandomForestClassifier(random_state=42)
    rf.fit(X_train, y_train)

    y_pred_proba_rf = rf.predict_proba(X_test)[:, 1]
    auc_rf = roc_auc_score(y_test, y_pred_proba_rf)
    print("Random Forest AUC:", auc_rf)
    #isolate the exact performance row where each loan's default/loss was recorded
    default_rows = perf_all[is_default_code(perf_all["zero_balance_code"])]
    print(default_rows.shape)

    default_rows = perf_all[is_default_code(perf_all["zero_balance_code"])].copy()
#loss severity = actual loss / loan balance at the moment of default
    default_rows["lgd"] = default_rows["actual_loss"] / default_rows["zero_balance_removal_upb"]
    print(default_rows["lgd"].describe())

# drop the 10 loans where severity couldn't be computed
    default_rows = default_rows.dropna(subset=["lgd"])
# pull in loan-level features for just these defaulted loans
    lgd_data = default_rows[["loan_id", "lgd"]].merge(orig_all, on="loan_id")
    print(lgd_data.shape)
    # same feature set style as the PD model, now predicting severity instead of default
    LGD_FEATURES = [
        "credit_score", "dti", "cltv", "ltv", "interest_rate", "mi_pct",
        "num_units", "num_borrowers", "original_upb", "occupancy_status",
        "loan_purpose", "channel", "property_type", "first_time_homebuyer_flag",
        "amortization_type",
    ]

    X_lgd = pd.get_dummies(lgd_data[LGD_FEATURES])
    y_lgd = lgd_data["lgd"]

    # split into train/test (no stratify here — lgd is a continuous number, not a category)
    X_lgd_train, X_lgd_test, y_lgd_train, y_lgd_test = train_test_split(
        X_lgd, y_lgd, test_size=0.2, random_state=42
    )

    lgd_model = LinearRegression()
    lgd_model.fit(X_lgd_train, y_lgd_train)

    y_lgd_pred = lgd_model.predict(X_lgd_test)
    r2 = r2_score(y_lgd_test, y_lgd_pred)
    print("LGD model R²:", r2)


    # =====================================================================
    # =====================================================================
    # PROJECT UPDATE 3 STARTS HERE
    # (everything above this line is Project Update 2, unchanged)
    # =====================================================================
    # =====================================================================
    # Update 2 gave us two of the three pieces:
    #     PD  = log_reg    -> chance a loan defaults
    #     LGD = lgd_model  -> share of the balance we lose if it defaults
    # Update 3 adds the third piece and joins them:
    #     EAD = dollars still owed at the moment the loan defaults
    #     Expected Loss = PD x LGD x EAD      (dollars, one number per loan)
    # Why multiply?  If the loan defaults we lose LGD x EAD dollars.
    #                If it does not default we lose 0.
    #                Expected value = probability x amount = PD x (LGD x EAD)

    # ---------------------------------------------------------------------
    # STEP 1: FIX THE "NOT AVAILABLE" CODES (this improves the PD model)
    # ---------------------------------------------------------------------
    # Checking Update 2 we found a problem. Freddie Mac writes "not available" as a
    # fake big number instead of leaving it empty:
    #     credit_score 9999,  dti 999,  ltv 999,  cltv 999
    # The model reads 9999 as a super-high credit score and gives some loans a PD near 98%.
    # Fix: replace each fake number with the median of the real values.
    # For dti we also add a 0/1 column, dti_missing, so the model still knows it was missing.
    MISSING_CODES = [("credit_score", 9999), ("dti", 999), ("ltv", 999), ("cltv", 999)]
    for col, code in MISSING_CODES:
        print(col, "- loans coded", code, ":", (orig_all[col] == code).sum())

    clean = orig_all.copy()  # work on a copy so orig_all stays as Update 2 left it
    clean["dti_missing"] = (clean["dti"] == 999).astype(int)  # 1 = dti was "not available"
    for col, code in MISSING_CODES:
        real_median = clean.loc[clean[col] != code, col].median()  # middle of the real values
        clean[col] = clean[col].replace(code, real_median)  # swap the fake number for the median

    X_clean = pd.get_dummies(clean[FEATURES + ["dti_missing"]])
    # Same split as Update 2 (same y, same test_size, same random_state), so the same loans land in train and test
    X_train2, X_test2, y_train2, y_test2 = train_test_split(
        X_clean, y, test_size=0.2, stratify=y, random_state=42
    )
    log_reg2 = LogisticRegression(max_iter=1000)
    log_reg2.fit(X_train2, y_train2)
    # PD of every test loan: a Series-like array of numbers between 0 and 1, one per test loan
    pd_test = pd.Series(log_reg2.predict_proba(X_test2)[:, 1], index=X_test2.index)
    print("Logistic Regression AUC before the fix (Update 2):", auc)
    print("Logistic Regression AUC after the fix:            ", roc_auc_score(y_test2, pd_test))

    # ---------------------------------------------------------------------
    # STEP 2: LGD FOR EVERY TEST LOAN
    # ---------------------------------------------------------------------
    # lgd_model (Update 2) learned from the loans that defaulted. Now we ask it a
    # "what if" question for every test loan: "if THIS loan defaulted, what share would we lose?"
    # Its input table must have exactly the same columns, in the same order, as the table it learned from (X_lgd).
    X_all_lgd = pd.get_dummies(orig_all[LGD_FEATURES])
    X_all_lgd = X_all_lgd.reindex(columns=X_lgd.columns, fill_value=0)
    lgd_test = pd.Series(lgd_model.predict(X_all_lgd.loc[X_test2.index]), index=X_test2.index)
    lgd_test = lgd_test.clip(0, 1)  # a share of the balance must stay between 0% and 100%

    # ---------------------------------------------------------------------
    # STEP 3: EAD  (dollars still owed when the loan defaults)
    # ---------------------------------------------------------------------
    # A mortgage pays out its full amount on day 1 (there is no unused credit line to add later),
    # so EAD is simply the balance still owed at default.
    # We measure it from loans that defaulted: what share of the ORIGINAL balance was still owed?
    #       ead_ratio = balance owed at default / original balance
    # Then for any loan:    EAD = original_upb x ead_ratio
    ead_data = default_rows[["loan_id", "zero_balance_removal_upb"]].merge(
        orig_all[["loan_id", "original_upb"]], on="loan_id"
    )
    ead_data["ratio"] = ead_data["zero_balance_removal_upb"] / ead_data["original_upb"]
    print(ead_data["ratio"].describe())

    # Learn the ratio from TRAINING loans only, so the test loans stay unseen
    train_ids = orig_all.loc[X_train2.index, "loan_id"]
    test_ids = orig_all.loc[X_test2.index, "loan_id"]
    ead_ratio = ead_data.loc[ead_data["loan_id"].isin(train_ids), "ratio"].mean()
    print("EAD ratio (share of the original balance still owed at default):", ead_ratio)

    # EAD of every test loan, in dollars
    ead_test = orig_all.loc[X_test2.index, "original_upb"] * ead_ratio

    # Check: on test loans that really defaulted, how close is our EAD to the real balance?
    ead_check = ead_data[ead_data["loan_id"].isin(test_ids)]
    ead_pred = ead_check["original_upb"] * ead_ratio
    ead_error = ((ead_pred - ead_check["zero_balance_removal_upb"]).abs() / ead_check["zero_balance_removal_upb"]).median()
    print("EAD typical error on", len(ead_check), "test defaults:", ead_error)

    # ---------------------------------------------------------------------
    # STEP 4: EXPECTED LOSS = PD x LGD x EAD  (one row per test loan)
    # ---------------------------------------------------------------------
    results = pd.DataFrame({"PD": pd_test, "LGD": lgd_test, "EAD": ead_test})
    results["EL"] = results["PD"] * results["LGD"] * results["EAD"]
    print(results.describe())

    # ---------------------------------------------------------------------
    # STEP 5: VALIDATION  (compare our numbers with what really happened on the test loans)
    # ---------------------------------------------------------------------
    results["defaulted"] = y_test2  # True / False: did the loan really default?
    loss_by_loan = default_rows.set_index("loan_id")["actual_loss"]  # dollars really lost
    results["real_loss"] = test_ids.map(loss_by_loan).fillna(0).values  # no default -> 0 dollars

    # Check 1: the numbers make sense (the program stops with an error if one fails)
    assert results[["PD", "LGD", "EAD", "EL"]].notna().all().all()
    assert results["PD"].between(0, 1).all()
    assert results["LGD"].between(0, 1).all()
    assert (results["EL"] <= results["EAD"]).all()
    print("Check 1 passed: no empty values, PD and LGD between 0 and 1, EL never above the balance")

    # Check 2: is the average PD close to the real default rate?
    print("Check 2 - average PD:", results["PD"].mean(), " real default rate:", results["defaulted"].mean())

    # Check 3: is the total Expected Loss close to the total real loss?
    print("Check 3 - total Expected Loss:", results["EL"].sum(), " real total loss:", results["real_loss"].sum())
    print("          ratio (predicted / real):", results["EL"].sum() / results["real_loss"].sum())

    # Check 4: do the loans we rank as riskiest really lose the most?
    # Split the test loans into 5 equal groups by Expected Loss (group 5 = highest)
    results["group"] = pd.qcut(results["EL"].rank(method="first"), 5, labels=[1, 2, 3, 4, 5])
    group_table = results.groupby("group", observed=True).agg(
        loans=("EL", "size"),
        predicted_EL=("EL", "sum"),
        real_loss=("real_loss", "sum"),
        real_default_rate=("defaulted", "mean"),
    )
    print(group_table)
    top_share = results.loc[results["group"] == 5, "real_loss"].sum() / results["real_loss"].sum()
    print("Check 4 - the top 20% of loans by Expected Loss hold", top_share, "of the real loss (random would be 0.20)")




    # =====================================================================
    # PROJECT UPDATE 4: CURRENT BOOK AND STRESS SCENARIOS
    # =====================================================================
    import streamlit as st

    CURRENT_BOOK_FOLDER = "current_book_2023_2026"

    # Load the current-book origination files and monthly performance balances
    current_orig_list = []
    current_perf_list = []
    for year in CURRENT_BOOK_YEARS:
        orig_path = (
            f"{DATA_PATH}/{CURRENT_BOOK_FOLDER}/{year}/sample_orig_{year}.txt"
        )
        current_orig = pd.read_csv(orig_path, sep="|", names=ORIG_COLUMNS)
        current_orig_list.append(current_orig)

        perf_path = (
            f"{DATA_PATH}/{CURRENT_BOOK_FOLDER}/{year}/sample_perf_{year}.txt"
        )
        current_perf = pd.read_csv(
            perf_path,
            sep="|",
            names=PERF_COLUMNS,
            usecols=["loan_id", "period", "current_upb"],
            low_memory=False,
        )
        current_perf_list.append(current_perf)

    current_raw = pd.concat(current_orig_list, ignore_index=True)
    current_perf = pd.concat(current_perf_list, ignore_index=True)

    # For each loan, keep the balance from its latest observed performance month.
    current_perf["period"] = pd.to_numeric(current_perf["period"], errors="coerce")
    latest_upb = (
        current_perf.sort_values("period")
        .drop_duplicates("loan_id", keep="last")
        .set_index("loan_id")["current_upb"]
    )

    current_book = current_raw.copy()
    current_book["current_upb"] = current_book["loan_id"].map(latest_upb)

    # A paid-off or liquidated loan has no current exposure, so score active loans only.
    active_mask = pd.to_numeric(current_book["current_upb"], errors="coerce").gt(0)
    current_book = current_book.loc[active_mask].copy()
    current_raw = current_raw.loc[current_book.index].copy()
    current_book.reset_index(drop=True, inplace=True)
    current_raw.reset_index(drop=True, inplace=True)
    total_originations = sum(len(frame) for frame in current_orig_list)
    print(f"Current-book originations loaded: {total_originations:,}")
    print(f"Active loans with a positive latest balance: {len(current_book):,}")

    # Apply the same missing-code treatment used for PD in Update 3
    current_book["dti_missing"] = (current_book["dti"] == 999).astype(int)

    for col, code in MISSING_CODES:
        calibration_median = clean[col].median()
        current_book[col] = current_book[col].replace(code, calibration_median)
        current_book[col] = current_book[col].fillna(calibration_median)

    # Score the current-book loans for probability of default
    X_current = pd.get_dummies(current_book[FEATURES + ["dti_missing"]])
    X_current = X_current.reindex(columns=X_train2.columns, fill_value=0)
    pd_current = log_reg2.predict_proba(X_current)[:, 1]

    # Predict LGD. Use the same raw feature format used to train lgd_model.
    X_current_lgd = pd.get_dummies(current_raw[LGD_FEATURES])
    X_current_lgd = X_current_lgd.reindex(columns=X_lgd.columns, fill_value=0)
    lgd_current = pd.Series(lgd_model.predict(X_current_lgd)).clip(0, 1)

    # For a current loan, EAD is its latest observed unpaid principal balance.
    ead_current = current_book["current_upb"]

    # One row per current-book loan
    scores = pd.DataFrame({
        "loan_id": current_book["loan_id"],
        "PD": pd_current,
        "LGD": lgd_current,
        "EAD": ead_current,
    })
    scores["EL"] = scores["PD"] * scores["LGD"] * scores["EAD"]

    # Macroeconomic shock sizes use the Federal Reserve's 2026 severely adverse
    # scenario. Moderate stress uses half of the severe unemployment/HPI shocks.
    # The translation from those macro shocks to PD and LGD is a sensitivity
    # assumption, not an elasticity estimated by this loan-level model.
    SCENARIOS = {
        # unemployment change (percentage points), home-price change (%),
        # PD multiplier, LGD increase (fraction)
        "Baseline": (0.0, 0.0, 1.00, 0.00),
        "Moderate stress": (2.75, -15.0, 1.25, 0.05),
        "Severe stress": (5.5, -30.0, 1.50, 0.10),
    }

    scenario_rows = []

    for scenario_name, (unemployment_change, home_price_change,
                        pd_multiplier, lgd_increase) in SCENARIOS.items():
        stressed_pd = (scores["PD"] * pd_multiplier).clip(0, 1)
        stressed_lgd = (scores["LGD"] + lgd_increase).clip(0, 1)
        stressed_el = stressed_pd * stressed_lgd * scores["EAD"]

        scenario_rows.append({
            "Scenario": scenario_name,
            "Unemployment change (pp)": unemployment_change,
            "Home-price change (%)": home_price_change,
            "PD multiplier": pd_multiplier,
            "LGD increase (pp)": lgd_increase * 100,
            "Average PD": stressed_pd.mean(),
            "Average LGD": stressed_lgd.mean(),
            "Portfolio Expected Loss": stressed_el.sum(),
        })

    scenario_summary = pd.DataFrame(scenario_rows)
    print("\nStress scenario summary:")
    print(scenario_summary.to_string(index=False))

    # Display the dashboard
    st.title("Freddie Mac Expected Loss Dashboard")
    st.write("Active current-book loans scored with the PD and LGD models and latest observed UPB.")
    st.caption(
        "Macro shock sizes follow the Federal Reserve 2026 severely adverse scenario; PD/LGD translations are sensitivity assumptions."
    )

    baseline_loss = scenario_summary.loc[
        scenario_summary["Scenario"] == "Baseline",
        "Portfolio Expected Loss"
    ].iloc[0]

    st.metric("Active current-book loans", f"{len(scores):,}")
    st.metric("Baseline portfolio Expected Loss", f"${baseline_loss:,.2f}")

    st.subheader("Stress scenario results")
    st.bar_chart(
        scenario_summary.set_index("Scenario")["Portfolio Expected Loss"]
    )
    st.dataframe(scenario_summary, hide_index=True)

    st.subheader("First 20 scored loans")
    st.dataframe(scores.head(20), hide_index=True)
