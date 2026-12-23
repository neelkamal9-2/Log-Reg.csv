import pandas as pd
import numpy as np

def clean_data(input_path, output_path='cleaned_dataset.csv', file_type='csv'):
    """
    A comprehensive, reusable data cleaning pipeline for tabular datasets.
    
    Steps performed:
    1. Load the dataset (CSV or Excel)
    2. Standardize column names (lowercase, strip whitespace, replace spaces with underscores)
    3. Remove completely empty rows and columns
    4. Remove duplicate rows
    5. Clean text/object columns (strip leading/trailing whitespace, standardize empty strings to NaN)
    6. Handle missing values:
       - Drops columns with > 50% missing data (configurable)
       - Imputes numerical columns with the median
       - Imputes categorical columns with the mode (most frequent value)
    7. Cap extreme outliers using the IQR method (optional/commented out by default)
    8. Save the cleaned dataset
    """
    
    print("--- 1. LOADING DATASET ---")
    if file_type.lower() == 'csv':
        df = pd.read_csv(input_path)
    elif file_type.lower() in ['xls', 'xlsx', 'excel']:
        df = pd.read_excel(input_path)
    else:
        raise ValueError("Unsupported file_type. Use 'csv' or 'excel'.")
        
    print(f"Initial shape: {df.shape[0]} rows, {df.shape[1]} columns")

    print("\n--- 2. STANDARDIZING COLUMN NAMES ---")
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(' ', '_', regex=False)
        .str.replace(r'[^\w]', '', regex=True)
    )
    print(f"Standardized columns: {list(df.columns)}")

    print("\n--- 3. REMOVING EMPTY ROWS & COLUMNS ---")
    df.dropna(how='all', axis=0, inplace=True)
    df.dropna(how='all', axis=1, inplace=True)

    print("\n--- 4. REMOVING DUPLICATES ---")
    dups_before = df.duplicated().sum()
    df.drop_duplicates(inplace=True)
    print(f"Removed {dups_before} duplicate rows.")

    print("\n--- 5. CLEANING TEXT COLUMNS ---")
    obj_cols = df.select_dtypes(include=['object', 'string']).columns
    for col in obj_cols:
        # Strip whitespace and turn empty/whitespace-only strings into NaN
        df[col] = df[col].astype(str).str.strip()
        df[col] = df[col].replace({'': np.nan, 'nan': np.nan, 'None': np.nan, 'NULL': np.nan, 'N/A': np.nan})

    print("\n--- 6. HANDLING MISSING VALUES ---")
    # Drop columns where more than 50% of values are missing
    missing_ratio = df.isnull().mean()
    cols_to_drop = missing_ratio[missing_ratio > 0.50].index.tolist()
    if cols_to_drop:
        df.drop(columns=cols_to_drop, inplace=True)
        print(f"Dropped columns with >50% missing values: {cols_to_drop}")

    # Impute numerical columns with median (robust to outliers)
    num_cols = df.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        if df[col].isnull().sum() > 0:
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"Filled missing values in '{col}' (numeric) with median: {median_val}")

    # Impute categorical columns with mode
    cat_cols = df.select_dtypes(include=['object', 'category', 'string']).columns
    for col in cat_cols:
        if df[col].isnull().sum() > 0:
            mode_val = df[col].mode()[0] if not df[col].mode().empty else 'Unknown'
            df[col] = df[col].fillna(mode_val)
            print(f"Filled missing values in '{col}' (categorical) with mode: '{mode_val}'")

    # --- 7. OPTIONAL: CAP OUTLIERS (IQR METHOD) ---
    # Uncomment the lines below if you want to cap extreme numerical outliers
    # for col in num_cols:
    #     Q1 = df[col].quantile(0.25)
    #     Q3 = df[col].quantile(0.75)
    #     IQR = Q3 - Q1
    #     lower_bound = Q1 - 1.5 * IQR
    #     upper_bound = Q3 + 1.5 * IQR
    #     df[col] = df[col].clip(lower=lower_bound, upper=upper_bound)

    print("\n--- 8. RESETTING INDEX & SAVING ---")
    df.reset_index(drop=True, inplace=True)
    df.to_csv(output_path, index=False)
    print(f"Final shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print(f"Cleaned dataset saved to: {output_path}")
    
    return df

if __name__ == "__main__":
    # Replace 'your_file.csv' with the path to your raw dataset
    input_file = 'your_file.csv'
    output_file = 'cleaned_dataset.csv'
    
    try:
        cleaned_df = clean_dataset(input_file, output_file, file_type='csv')
    except FileNotFoundError:
        print(f"Please make sure '{input_file}' exists in your directory before running.")
