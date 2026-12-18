import pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score, cross_val_predict

FEATURES = ["age_years", "operating_hours", "temperature",
            "vibration", "last_maintenance_days"]


def _safe_cv(y):
    # stratified CV needs at least `cv` samples in the smaller class
    smallest = int(y.value_counts().min())
    return max(2, min(5, smallest))


def train():
    m = pd.read_csv("data/machines.csv")
    clf = RandomForestClassifier(n_estimators=200, random_state=42,
                                 class_weight="balanced")
    cv = _safe_cv(m["failed_recently"])
    acc = cross_val_score(clf, m[FEATURES], m["failed_recently"],
                          cv=cv, scoring="accuracy").mean()
    clf.fit(m[FEATURES], m["failed_recently"])
    joblib.dump(clf, "models/maintenance_model.pkl")
    print(f"Cross-validated accuracy: {acc:.2f}")
    return acc


def get_risk_ranking():
    m = pd.read_csv("data/machines.csv")
    clf = joblib.load("models/maintenance_model.pkl")

    # out-of-sample probabilities, so scores are not inflated
    cv = _safe_cv(m["failed_recently"])
    proba = cross_val_predict(clf, m[FEATURES], m["failed_recently"],
                              cv=cv, method="predict_proba")[:, 1]
    m["risk_score"] = (proba * 100).round(0)
       # relative priority: top 20% High, next 30% Medium, rest Low
    rank = m.risk_score.rank(pct=True, method="first")
    m["priority"] = pd.cut(rank, [0, 0.5, 0.8, 1.0],
                           labels=["Low", "Medium", "High"])

    # top contributing factor per machine
    z = (m[FEATURES] - m[FEATURES].mean()) / m[FEATURES].std()
    m["top_factor"] = (z * clf.feature_importances_).idxmax(axis=1)
    return m.sort_values("risk_score", ascending=False)


if __name__ == "__main__":
    train()
    print(get_risk_ranking().head())