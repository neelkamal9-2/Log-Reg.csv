import pandas as pd

# 1. Load your dataset
# Replace 'your_file.csv' with your actual file path (use pd.read_excel() for Excel files)
df = pd.read_csv(r'C:\Users\ASUS\Downloads\Log Reg.csv\data\healthcare_messy_data (3).csv')

print("--- 1. DATASET SHAPE ---")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}\n")

print("--- 2. FIRST 5 ROWS ---")
print(df.head(), "\n")

print("--- 3. COLUMN NAMES & DATA TYPES ---")
print(df.info(), "\n")

print("--- 4. MISSING VALUES ---")
missing = df.isnull().sum()
missing_percent = (missing / len(df)) * 100
missing_df = pd.DataFrame({'Missing Count': missing, 'Percentage (%)': missing_percent.round(2)})
print(missing_df[missing_df['Missing Count'] > 0], "\n")

print("--- 5. DUPLICATE ROWS ---")
print(f"Total duplicate rows: {df.duplicated().sum()}\n")

print("--- 6. STATISTICAL SUMMARY (NUMERICAL) ---")
print(df.describe(), "\n")

print("--- 7. STATISTICAL SUMMARY (CATEGORICAL/TEXT) ---")
print(df.describe(include=['object', 'category']), "\n")

print("--- 8. UNIQUE VALUES PER COLUMN ---")
print(df.nunique(), "\n")

# Optional: Check value counts for specific categorical columns
# for col in df.select_dtypes(include=['object']).columns:
#     if df[col].nunique() < 15:  # Only print if fewer than 15 unique values
#         print(f"\nValue counts for '{col}':")
#         print(df[col].value_counts())