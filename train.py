"""Train the price-estimation model.  Run:  python train.py"""
import json
import joblib
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from features import build_features

df = pd.read_csv("data.csv")
TARGET = "listed_ticket_price_inr"   # base price the model estimates (fees/discounts are kept separate)

X, y = build_features(df), df[TARGET]
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=10, random_state=42, n_jobs=-1).fit(X_tr, y_tr)
lin = LinearRegression().fit(X_tr, y_tr)
cb = CatBoostRegressor(iterations=800, learning_rate=0.05, depth=6, loss_function="RMSE",
                       random_seed=42, verbose=0).fit(X_tr, y_tr, eval_set=(X_te, y_te), use_best_model=False)

def score(pred):
    return {"MAE": round(mean_absolute_error(y_te, pred), 2),
            "RMSE": round(float(np.sqrt(mean_squared_error(y_te, pred))), 2)}

metrics = {"CatBoost (used in app)": score(cb.predict(X_te)),
           "Random Forest": score(rf.predict(X_te)),
           "Linear baseline": score(lin.predict(X_te)),
           "Mean baseline": score(np.full(len(y_te), y_tr.mean()))}

# group one-hot columns back to the original feature for the "price drivers" chart
imp = pd.Series(cb.feature_importances_, index=X.columns)
imp = imp / imp.sum()
groups = imp.groupby(lambda c: next((p for p in ["theatre", "format", "seat_category", "day_of_week"]
                                     if c.startswith(p + "_")), c)).sum().sort_values(ascending=False)

joblib.dump({"model": cb, "columns": list(X.columns)}, "model.joblib", compress=3)
json.dump({"metrics": metrics, "importance": groups.round(4).to_dict(), "rows": len(df)}, open("model_info.json", "w"), indent=2)
print(json.dumps(metrics, indent=2))
