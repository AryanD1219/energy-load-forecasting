import pandas as pd
from train_linear_regression import train_linear
from train_svr import train_svr

def run_evaluation():
    lin_rmse, lin_r2 = train_linear()
    svr_rmse, svr_r2 = train_svr()

    results = pd.DataFrame({
        "Model": ["Linear Regression", "SVR"],
        "RMSE": [lin_rmse, svr_rmse],
        "R2": [lin_r2, svr_r2]
    })

    results.to_csv("results/metrics_comparison.csv", index=False)
    print(results)


if __name__ == "__main__":
    run_evaluation()
