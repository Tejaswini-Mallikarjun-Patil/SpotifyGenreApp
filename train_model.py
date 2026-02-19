# =========================================
# ADVANCED MUSIC GENRE CLASSIFICATION MODEL
# =========================================

import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_class_weight

from xgboost import XGBClassifier

print("🚀 Starting training pipeline...")

# -------------------------------
# 1. LOAD DATA
# -------------------------------
df = pd.read_csv("dataset.csv")
print("Dataset Loaded:", df.shape)

# -------------------------------
# 2. CLEAN DATA
# -------------------------------
drop_cols = ["Unnamed: 0","track_id","artists","album_name","track_name"]
df = df.drop(columns=drop_cols, errors="ignore")

df["explicit"] = df["explicit"].astype(int)

# fill missing values
df = df.fillna(df.median(numeric_only=True))

# -------------------------------
# 3. GENRE GROUPING
# -------------------------------
def map_genre(g):
    g = str(g).lower()
    if "rock" in g: return "Rock"
    elif "pop" in g: return "Pop"
    elif "hip hop" in g or "rap" in g: return "HipHop"
    elif "electronic" in g or "edm" in g or "house" in g or "techno" in g: return "Electronic"
    elif "jazz" in g: return "Jazz"
    elif "classical" in g: return "Classical"
    elif "metal" in g: return "Metal"
    elif "country" in g: return "Country"
    elif "folk" in g: return "Folk"
    else: return "Other"

df["track_genre"] = df["track_genre"].apply(map_genre)

print("\nGenre Distribution:\n", df["track_genre"].value_counts())

# -------------------------------
# 4. ENCODE LABELS
# -------------------------------
le = LabelEncoder()
df["track_genre"] = le.fit_transform(df["track_genre"])

X = df.drop("track_genre", axis=1)
y = df["track_genre"]

# -------------------------------
# 5. TRAIN TEST SPLIT
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# -------------------------------
# 6. SCALE FEATURES
# -------------------------------
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# -------------------------------
# 7. HANDLE CLASS IMBALANCE
# -------------------------------
classes = np.unique(y_train)
weights = compute_class_weight(class_weight='balanced', classes=classes, y=y_train)
class_weights = dict(zip(classes, weights))

# -------------------------------
# 8. HYPERPARAMETER TUNING
# -------------------------------
print("\n🔍 Tuning model...")

params = {
    'n_estimators':[200,400],
    'max_depth':[6,8],
    'learning_rate':[0.05,0.1]
}

xgb = XGBClassifier(
    objective="multi:softprob",
    eval_metric="mlogloss",
    tree_method="hist"
)

grid = GridSearchCV(xgb, params, cv=3, scoring='accuracy', verbose=1)
grid.fit(X_train, y_train)

model = grid.best_estimator_

print("Best Parameters:", grid.best_params_)

# -------------------------------
# 9. EVALUATE
# -------------------------------
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)
print("\n🎯 Final Accuracy:", round(acc,4))

print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -------------------------------
# 10. CONFUSION MATRIX
# -------------------------------
plt.figure(figsize=(10,7))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt='d', cmap="Blues")
plt.title("Confusion Matrix")
plt.show()

# -------------------------------
# 11. FEATURE IMPORTANCE
# -------------------------------
importance = model.feature_importances_
features = X.columns

plt.figure(figsize=(8,5))
sns.barplot(x=importance, y=features)
plt.title("Feature Importance")
plt.show()

# -------------------------------
# 12. SAVE MODEL
# -------------------------------
joblib.dump(model, "genre_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(le, "label_encoder.pkl")

print("\n✅ Best model saved successfully!")

