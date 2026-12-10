"""Monitor your own model in a few lines.

Swap in your model and data. Any tree model SHAP's TreeExplainer supports
(scikit-learn, XGBoost, LightGBM, CatBoost) works without extra setup.
"""

from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from shapdrift import ExplanationMonitor

data = load_breast_cancer()
X_train, X_rest, y_train, _ = train_test_split(data.data, data.target, test_size=0.5, random_state=0)
X_reference, X_new = X_rest[:200], X_rest[200:]

model = RandomForestClassifier(n_estimators=200, random_state=0).fit(X_train, y_train)

# Reference data = data you trust the model on, e.g. its validation set.
monitor = ExplanationMonitor(model, X_reference, feature_names=data.feature_names)

# Later, in production: check each incoming batch. No labels needed.
report = monitor.check(X_new[:50])
print(report.summary())
print("top features now:", report.top_features_current)

# Simulate a sensor that starts reading 25% high on the "worst ..." measurements.
shifted = X_new[:50].copy()
shifted[:, [i for i, n in enumerate(data.feature_names) if n.startswith("worst")]] *= 1.25
print(monitor.check(shifted).summary())
