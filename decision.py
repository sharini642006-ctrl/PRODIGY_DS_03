# ============================
# Step 1: Import Libraries
# ============================
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ============================
# Step 2: Load Dataset
# ============================
data = pd.read_csv("bank-additional-full.csv", sep=";")
print("Dataset Shape:", data.shape)
print(data.head())

# ============================
# Step 3: Preprocess Data
# ============================
label_encoders = {}
for col in data.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    label_encoders[col] = le

X = data.drop("y", axis=1)
y = data["y"]

# ============================
# Step 4: Train-Test Split
# ============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# ============================
# Step 5: Build Decision Tree
# ============================
dt = DecisionTreeClassifier(criterion="entropy", max_depth=5, random_state=42)
dt.fit(X_train, y_train)

# ============================
# Step 6: Evaluate Model
# ============================
y_pred = dt.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# ============================
# Step 7: Visualize Decision Tree
# ============================
plt.figure(figsize=(20,10))
plot_tree(dt, feature_names=X.columns, class_names=["No", "Yes"], filled=True)
plt.savefig("results/decision_tree.png")
plt.show()

# ============================
# Step 8: Hyperparameter Tuning
# ============================
param_grid = {
    "max_depth": [3, 5, 7, None],
    "min_samples_split": [2, 5, 10],
    "criterion": ["gini", "entropy"]
}

grid = GridSearchCV(DecisionTreeClassifier(random_state=42), param_grid, cv=5)
grid.fit(X_train, y_train)

print("Best Parameters:", grid.best_params_)

best_dt = grid.best_estimator_
best_dt.fit(X_train, y_train)

y_best_pred = best_dt.predict(X_test)
print("Optimized Accuracy:", accuracy_score(y_test, y_best_pred))
