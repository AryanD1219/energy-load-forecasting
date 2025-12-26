import pandas as pd
from sklearn.ensemble import RandomForestRegressor

def select_features(df, target="total load actual", n_features=6):
    X = df.drop(columns=["time", target])
    y = df[target]

    rf = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X, y)

    importances = (
        pd.DataFrame({
            "feature": X.columns,
            "importance": rf.feature_importances_
        })
        .sort_values("importance", ascending=False)
    )

    top_features = importances.head(n_features)["feature"].tolist()
    return top_features, importances
