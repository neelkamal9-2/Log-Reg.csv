from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. File paths (relative to your project root folder)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / 'cleaned_dataset.csv'
MODEL_PATH = PROJECT_ROOT / 'model' / 'logistic_regression_model.pkl'
FIGURE_PATH = PROJECT_ROOT / 'figure' / 'confusion_matrix.png'

# 2. Load the cleaned dataset
df = pd.read_csv(DATA_PATH)

# 3. Set your target column (CHANGE THIS to the column you want to predict)
# Note: clean_data.py converts column names to lowercase with underscores
target_col = 'condition'

if target_col not in df.columns:
  raise ValueError(
      f"Column '{target_col}' not found! Available columns: {list(df.columns)}"
  )

X = df.drop(columns=[target_col])
y = df[target_col]

# 4. Train-Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 5. Identify numerical and categorical columns
num_cols = X_train.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X_train.select_dtypes(
    include=['object', 'category', 'bool']
).columns.tolist()

# 6. Build preprocessing + Logistic Regression pipeline
# Scaling is important for Logistic Regression to converge properly
preprocessor = ColumnTransformer(
    transformers=[
        (
            'num',
            Pipeline([
                ('imputer', SimpleImputer(strategy='median')),
                ('scaler', StandardScaler()),
            ]),
            num_cols,
        ),
        (
            'cat',
            Pipeline([
                ('imputer', SimpleImputer(strategy='most_frequent')),
                ('encoder', OneHotEncoder(handle_unknown='ignore')),
            ]),
            cat_cols,
        ),
    ]
)

model = Pipeline(
    steps=[
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=1000, random_state=42)),
    ]
)

# 7. Train the model
print('Training Logistic Regression model...')
model.fit(X_train, y_train)

# 8. Make predictions and evaluate
y_pred = model.predict(X_test)

print('\n--- MODEL EVALUATION ---')
print(f'Accuracy: {accuracy_score(y_test, y_pred):.4f}')
print('\nClassification Report:')
print(classification_report(y_test, y_pred))

# 9. Save the Confusion Matrix plot to your 'figure/' folder
FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Logistic Regression - Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.savefig(FIGURE_PATH)
plt.show()
print(f'Confusion matrix saved to: {FIGURE_PATH}')

# 10. Save the trained model to your 'model/' folder
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(model, MODEL_PATH)
print(f'Trained model saved to: {MODEL_PATH}')