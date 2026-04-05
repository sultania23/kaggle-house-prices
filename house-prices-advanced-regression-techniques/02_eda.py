import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def run_eda(train_path, output_dir='eda_results'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"Loading data from {train_path}...")
    df = pd.read_csv(train_path)
    
    # 1. Basic Stats
    print("\n--- Basic Statistics (Numerical Features) ---")
    stats = df.describe().T
    print(stats.head(10)) # Print first few for console
    stats.to_csv(os.path.join(output_dir, 'numerical_stats.csv'))

    # 2. Missing Values
    print("\n--- Missing Values Analysis ---")
    missing_count = df.isnull().sum()
    missing_percent = (missing_count / len(df)) * 100
    missing_data = pd.concat([missing_count, missing_percent], axis=1, keys=['Total', 'Percent'])
    missing_data = missing_data[missing_data['Total'] > 0].sort_values('Percent', ascending=False)
    print(missing_data.head(20))
    missing_data.to_csv(os.path.join(output_dir, 'missing_values.csv'))

    # 3. Target Variable Analysis (SalePrice)
    print("\n--- Target Variable Analysis ---")
    print(f"SalePrice Skewness: {df['SalePrice'].skew()}")
    print(f"SalePrice Kurtosis: {df['SalePrice'].kurt()}")
    
    # Simple Plotting (for reference, though I can't see images directly, 
    # the script could technically generate them if I had a display)
    # plt.figure(figsize=(10, 6))
    # sns.histplot(df['SalePrice'], kde=True)
    # plt.title('SalePrice Distribution')
    # plt.savefig(os.path.join(output_dir, 'saleprice_dist.png'))

    # 4. Correlations
    print("\n--- Correlation with SalePrice ---")
    # Only numerical columns for correlation
    numerical_cols = df.select_dtypes(include=[np.number])
    correlations = numerical_cols.corr()['SalePrice'].sort_values(ascending=False)
    print(correlations.head(15))
    correlations.to_csv(os.path.join(output_dir, 'correlations.csv'))

    # 5. Categorical Column Inspection
    print("\n--- Categorical Columns (Cardiality) ---")
    cat_cols = df.select_dtypes(include=['object']).columns
    cat_info = []
    for col in cat_cols:
        cat_info.append({'Column': col, 'Unique Values': df[col].nunique(), 'Example': df[col].dropna().unique()[:3]})
    cat_df = pd.DataFrame(cat_info).sort_values('Unique Values', ascending=False)
    print(cat_df)
    cat_df.to_csv(os.path.join(output_dir, 'categorical_info.csv'))

    print(f"\nEDA completed. Results saved in {output_dir}/")

if __name__ == "__main__":
    train_file = 'data/train.csv'
    if os.path.exists(train_file):
        run_eda(train_file)
    else:
        print(f"Error: {train_file} not found.")
