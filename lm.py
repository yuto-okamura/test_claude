import sys

import pandas as pd
import statsmodels.api as sm

DEP_COL = "dep"
IND_COLS = ["ind_1", "ind_2", "ind_3"]


def run_regression(file_path):
    df = pd.read_csv(file_path)
    data = df[[DEP_COL] + IND_COLS].dropna()

    y = data[DEP_COL]
    X = sm.add_constant(data[IND_COLS])

    model = sm.OLS(y, X).fit()
    print(model.summary())


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("使い方: python lm.py <csvファイル名>")
        sys.exit(1)
    run_regression(sys.argv[1])
