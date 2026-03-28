import pandas as pd
import numpy as np

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.model_selection import RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, f1_score

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import joblib
import warnings
warnings.filterwarnings("ignore")

df = pd.read_csv("data/hackathon_dataset.csv")

print(df.head())
print(df.info())
print(df.isnull().sum())
sns.countplot(x='high_value_purchase', data=df)
plt.title("Target Distribution")
plt.show()
df.hist(figsize=(12,10))
plt.show()
plt.figure(figsize=(10,8))
numeric_df = df.select_dtypes(include=['number'])

sns.heatmap(numeric_df.corr(), cmap='coolwarm')
plt.show()
plt.show()
# Numeric
for col in df.select_dtypes(include=np.number):
    df[col] = df[col].fillna(df[col].median())

# Categorical
for col in df.select_dtypes(include='object'):
    df[col] = df[col].fillna(df[col].mode()[0])
    le = LabelEncoder()

for col in df.select_dtypes(include='object'):
    df[col] = le.fit_transform(df[col])
for col in df.select_dtypes(include=np.number):
    q1 = df[col].quantile(0.25)
    q3 = df[col].quantile(0.75)
    iqr = q3 - q1
    
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    
    df[col] = np.clip(df[col], lower, upper)
    # Example features (edit names if needed)

if 'transaction_amount' in df.columns:
    df['total_spend'] = df['transaction_amount']

if 'num_transactions' in df.columns:
    df['purchase_frequency'] = df['num_transactions']

if 'days_since_last_purchase' in df.columns:
    df['recency'] = df['days_since_last_purchase']

# Engagement
engagement_cols = [col for col in df.columns if 'visit' in col or 'click' in col or 'time' in col]

if engagement_cols:
    df['engagement_score'] = df[engagement_cols].sum(axis=1)

# Avg value
if 'total_spend' in df.columns and 'purchase_frequency' in df.columns:
    df['avg_transaction_value'] = df['total_spend'] / (df['purchase_frequency'] + 1)
X = df.drop('high_value_purchase', axis=1)
y = df['high_value_purchase']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

lr = LogisticRegression(max_iter=500)
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)

rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

gb = GradientBoostingClassifier()
gb.fit(X_train, y_train)
y_pred_gb = gb.predict(X_test)

def evaluate(y_true, y_pred, name):
    print(f"\n{name}")
    print(classification_report(y_true, y_pred))
    
    print("F1 Score:", f1_score(y_true, y_pred))
    print("ROC AUC:", roc_auc_score(y_true, y_pred))
    
    sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt='d')
    plt.title(name)
    plt.show()

evaluate(y_test, y_pred_lr, "Logistic Regression")
evaluate(y_test, y_pred_rf, "Random Forest")
evaluate(y_test, y_pred_gb, "Gradient Boosting")

param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [3, 5],
    'learning_rate': [0.05, 0.1]
}

search = RandomizedSearchCV(
    GradientBoostingClassifier(),
    param_grid,
    n_iter=5,
    scoring='f1',
    cv=3,
    random_state=42
)

search.fit(X_train, y_train)

best_model = search.best_estimator_

joblib.dump(best_model, "final_model.pkl")
joblib.dump(scaler, "scaler.pkl")

model = joblib.load("final_model.pkl")
scaler = joblib.load("scaler.pkl")

sample = X.iloc[0:1]

sample_scaled = scaler.transform(sample)

print("Prediction:", model.predict(sample_scaled))

#importances = best_model.feature_importances_

# plt.barh(range(len(importances)), importances)
# plt.title("Feature Importance")
# plt.show()
search.fit(X_train, y_train)

best_model = search.best_estimator_
# 🔥 Feature Importance (Clean Version)
importances = best_model.feature_importances_
features = X.columns

plt.figure(figsize=(10,6))
plt.barh(features, importances)
plt.title("Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.show()