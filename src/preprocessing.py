import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# 1. Load the cleaned dataset
df = pd.read_csv('C:\\Users\\ASUS\\Downloads\\Log Reg.csv\\cleaned_dataset.csv')

# 2. Separate features (X) and target (y)
# Replace 'target_column' with the name of the column you want to predict
target_col = 'condition'
X = df.drop(columns=[target_col])
y = df[target_col]

# 3. Identify numerical and categorical columns automatically
num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
cat_cols = X.select_dtypes(
    include=['object', 'category', 'bool']
).columns.tolist()

print(f'Numerical columns ({len(num_cols)}): {num_cols}')
print(f'Categorical columns ({len(cat_cols)}): {cat_cols}\n')

# 4. Split data BEFORE scaling/encoding to prevent data leakage
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Define preprocessing pipelines for each column type
num_pipeline = Pipeline(
    steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler()),  # Scales features to mean=0, std=1
    ]
)

cat_pipeline = Pipeline(
    steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        (
            'encoder',
            OneHotEncoder(handle_unknown='ignore', sparse_output=False),
        ),
    ]
)

# 6. Combine both pipelines using ColumnTransformer
preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols),
    ]
)

# 7. Fit on training data ONLY, then transform both train and test sets
X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# 8. Convert back to DataFrames (optional, useful for inspection)
feature_names = preprocessor.get_feature_names_out()
X_train_df = pd.DataFrame(X_train_processed, columns=feature_names)
X_test_df = pd.DataFrame(X_test_processed, columns=feature_names)

print('--- PREPROCESSING COMPLETE ---')
print(f'X_train_processed shape: {X_train_df.shape}')
print(f'X_test_processed shape:  {X_test_df.shape}')