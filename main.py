import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns
import time

# Load and inspect data
df = pd.read_csv('sim_interview_dataset.csv')
print(f"Dataset shape: {df.shape}")

# Separate features and target
X = df.drop('outcome', axis=1)
y = df['outcome']

# Encode categorical features
categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = X[col].fillna('Missing')
    X[col] = le.fit_transform(X[col])

# Fill missing values with median for numerical columns
numerical_cols = X.select_dtypes(include=[np.number]).columns.tolist()
for col in numerical_cols:
    if X[col].isnull().sum() > 0:
        X[col] = X[col].fillna(X[col].median())

# Train-test split with stratification to preserve class distribution
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Handle class imbalance
neg_count = (y_train == 0).sum()
pos_count = (y_train == 1).sum()
# scale_pos_weight = pos_count / neg_count
scale_pos_weight = 1.0

print(f"\nClass distribution - Negative: {neg_count}, Positive: {pos_count}")
print(f"Scale pos weight: {scale_pos_weight:.2f}")
print("\nTraining XGBoost model...")

model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    random_state=42,
    eval_metric='logloss'
)

start = time.time()
model.fit(X_train, y_train)
train_time = time.time() - start
print(f"Training completed in {train_time:.2f}s")

y_pred = model.predict(X_test)
y_pred_proba = model.predict_proba(X_test)[:, 1]

print("\nModel Evaluation:")

accuracy = accuracy_score(y_test, y_pred)
auc = roc_auc_score(y_test, y_pred_proba)
cm = confusion_matrix(y_test, y_pred)

print(f"Accuracy: {accuracy:.4f}")
print(f"ROC-AUC: {auc:.4f}\n")
print(classification_report(y_test, y_pred))

feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=False)

print("Top 10 Features:")
print(feature_importance.head(10).to_string(index=False))

plt.rcParams['font.family'] = 'Times New Roman'
plt.rcParams['font.size'] = 11

# Generate visualizations
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Confusion Matrix
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0], cbar_kws={'label': 'Count'})
axes[0, 0].set_title('Confusion Matrix', fontsize=14, fontweight='bold', fontfamily='Times New Roman')
axes[0, 0].set_ylabel('Actual', fontsize=12, fontfamily='Times New Roman')
axes[0, 0].set_xlabel('Predicted', fontsize=12, fontfamily='Times New Roman')
axes[0, 0].tick_params(labelsize=10)

# Feature Importance
top_features = feature_importance.head(10)
bars = axes[0, 1].barh(range(len(top_features)), top_features['Importance'], color='steelblue')
axes[0, 1].set_yticks(range(len(top_features)))
axes[0, 1].set_yticklabels(top_features['Feature'], fontsize=10, fontfamily='Times New Roman')
axes[0, 1].set_xlabel('Importance', fontsize=12, fontfamily='Times New Roman')
axes[0, 1].set_title('Top 10 Features', fontsize=14, fontweight='bold', fontfamily='Times New Roman')
axes[0, 1].invert_yaxis()
axes[0, 1].tick_params(labelsize=10)
# Add value labels on bars
for i, (bar, value) in enumerate(zip(bars, top_features['Importance'])):
    axes[0, 1].text(value, bar.get_y() + bar.get_height()/2, f'{value:.4f}',
                    va='center', ha='left', fontsize=9, fontfamily='Times New Roman', fontweight='bold')

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
axes[1, 0].plot(fpr, tpr, linewidth=2.5, label=f'AUC = {auc:.4f}', color='darkblue', marker='o', markersize=3, markevery=5)
axes[1, 0].plot([0, 1], [0, 1], 'k--', alpha=0.3, linewidth=1.5, label='Random Classifier')
axes[1, 0].set_xlabel('False Positive Rate', fontsize=12, fontfamily='Times New Roman')
axes[1, 0].set_ylabel('True Positive Rate', fontsize=12, fontfamily='Times New Roman')
axes[1, 0].set_title('ROC Curve', fontsize=14, fontweight='bold', fontfamily='Times New Roman')
axes[1, 0].legend(fontsize=11, loc='lower right', framealpha=0.95)
axes[1, 0].grid(alpha=0.2)
axes[1, 0].tick_params(labelsize=10)
# Add text annotation for AUC
axes[1, 0].text(0.5, 0.3, f'AUC = {auc:.4f}', fontsize=12, fontfamily='Times New Roman',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8), fontweight='bold')

# Prediction Distribution
n_neg = (y_test == 0).sum()
n_pos = (y_test == 1).sum()
n, bins, patches = axes[1, 1].hist([y_pred_proba[y_test == 0], y_pred_proba[y_test == 1]],
                                    bins=30, label=['Negative', 'Positive'], alpha=0.7, color=['#ff7f0e', '#1f77b4'])
axes[1, 1].set_xlabel('Predicted Probability', fontsize=12, fontfamily='Times New Roman')
axes[1, 1].set_ylabel('Count', fontsize=12, fontfamily='Times New Roman')
axes[1, 1].set_title('Prediction Distribution', fontsize=14, fontweight='bold', fontfamily='Times New Roman')
axes[1, 1].legend(fontsize=11, framealpha=0.95)
axes[1, 1].tick_params(labelsize=10)
# Add count values on top of each histogram bar
for patch_list in patches:
    for patch in patch_list:
        height = patch.get_height()
        if height > 0:  # Only label non-empty bars
            axes[1, 1].text(patch.get_x() + patch.get_width()/2, height,
                           f'{int(height)}', ha='center', va='bottom', fontsize=7, fontfamily='Times New Roman')

plt.tight_layout()
plt.savefig('results/xgboost_results.png', dpi=300, bbox_inches='tight')
