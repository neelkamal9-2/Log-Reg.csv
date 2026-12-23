from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

# Load the cleaned dataset from the project root folder
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "cleaned_dataset.csv"
df = pd.read_csv(DATA_PATH)

# Print columns so you can verify your target_col name
print("Available columns:", list(df.columns))

# Define your target column (CHANGE THIS to the actual column name you want to predict)
target_col = "condition"

X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"Training set: {X_train.shape[0]} rows")
print(f"Testing set:  {X_test.shape[0]} rows")