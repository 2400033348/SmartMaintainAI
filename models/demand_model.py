import pandas as pd, numpy as np, joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

FEATURES = ["lag1", "lag2", "lag3", "roll3", "machine_hours", "production_units", "month"]

def build_features(cons):
    cons = cons.sort_values(["part_id", "month"]).copy()
    g = cons.groupby("part_id")["units_used"]
    cons["lag1"] = g.shift(1)
    cons["lag2"] = g.shift(2)
    cons["lag3"] = g.shift(3)
    cons["roll3"] = g.transform(lambda s: s.shift(1).rolling(3).mean())
    return cons.dropna()

def train():
    cons = pd.read_csv("data/consumption.csv")
    df = build_features(cons)
    train_df, test_df = df[df.month <= 20], df[df.month > 20]
    model = RandomForestRegressor(n_estimators=200, random_state=42)
    model.fit(train_df[FEATURES], train_df["units_used"])
    pred = model.predict(test_df[FEATURES])
    mae_model = mean_absolute_error(test_df["units_used"], pred)
    mae_base = mean_absolute_error(test_df["units_used"], test_df["roll3"])
    print(f"Random Forest MAE: {mae_model:.2f}")
    print(f"Baseline MAE:      {mae_base:.2f}")
    model.fit(df[FEATURES], df["units_used"])
    joblib.dump(model, "models/demand_model.pkl")
    return mae_model, mae_base

def forecast_next_month():
    cons = pd.read_csv("data/consumption.csv")
    inv = pd.read_csv("data/inventory.csv")
    model = joblib.load("models/demand_model.pkl")
    rows = []
    for pid, g in cons.sort_values("month").groupby("part_id"):
        u = g["units_used"].values
        rows.append({
            "part_id": pid, "lag1": u[-1], "lag2": u[-2], "lag3": u[-3],
            "roll3": u[-3:].mean(), "machine_hours": g["machine_hours"].mean(),
            "production_units": g["production_units"].mean(),
            "month": (g["month"].max() % 12) + 1})
    f = pd.DataFrame(rows)
    f["predicted_demand"] = model.predict(f[FEATURES]).round(0)
    return inv.merge(f[["part_id", "predicted_demand"]], on="part_id")

if __name__ == "__main__":
    train()
    print(forecast_next_month().head())
