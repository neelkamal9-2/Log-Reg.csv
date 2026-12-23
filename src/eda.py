import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load the cleaned dataset
df = pd.read_csv('C:\\Users\\ASUS\\Downloads\\Log Reg.csv\\cleaned_dataset.csv')

# Set a clean visual style
sns.set_theme(style="whitegrid")

# 1. Target variable distribution (replace 'target_column' with yours)
target_col = 'condition'  # Replace with your actual target column name
plt.figure(figsize=(6, 4))
if df[target_col].dtype == 'object' or df[target_col].nunique() < 10:
    sns.countplot(x=target_col, data=df)
    plt.title(f'Class Distribution of {target_col}')
else:
    sns.histplot(df[target_col], kde=True)
    plt.title(f'Distribution of {target_col}')
plt.show()

# 2. Histograms for all numerical features
num_cols = df.select_dtypes(include=['int64', 'float64']).columns
df[num_cols].hist(figsize=(12, 8), bins=20, edgecolor='black')
plt.suptitle('Numerical Feature Distributions')
plt.tight_layout()
plt.show()

# 3. Boxplots to check for outliers
plt.figure(figsize=(12, 6))
sns.boxplot(data=df[num_cols])
plt.xticks(rotation=45)
plt.title('Boxplots of Numerical Features')
plt.tight_layout()
plt.show()

# 4. Correlation Heatmap (numerical columns only)
plt.figure(figsize=(10, 8))
corr_matrix = df[num_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', linewidths=0.5)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()