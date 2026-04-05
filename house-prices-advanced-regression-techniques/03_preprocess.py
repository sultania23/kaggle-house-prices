import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib
import os

def preprocess_data(train_path, test_path, output_dir='preprocessed_data'):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print("Loading data...")
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    
    # Save IDs for submission later
    train_ID = train['Id']
    test_ID = test['Id']
    
    # Target variable transformation
    y_train = np.log1p(train['SalePrice'])
    train.drop(['SalePrice', 'Id'], axis=1, inplace=True)
    test.drop(['Id'], axis=1, inplace=True)
    
    # --- Feature Engineering ---
    # Combine train and test to ensure identical preprocessing
    ntrain = train.shape[0]
    ntest = test.shape[0]
    all_data = pd.concat((train, test)).reset_index(drop=True)
    
    print("Engineering features...")
    # Add TotalSF and TotalBath features
    all_data['TotalSF'] = all_data['TotalBsmtSF'] + all_data['1stFlrSF'] + all_data['2ndFlrSF']
    all_data['TotalBath'] = all_data['FullBath'] + 0.5 * all_data['HalfBath'] + all_data['BsmtFullBath'] + 0.5 * all_data['BsmtHalfBath']
    
    # --- Handling Missing Values ---
    print("Handling missing values...")
    # Categorical features where NA means "None"
    none_cols = ['PoolQC', 'MiscFeature', 'Alley', 'Fence', 'FireplaceQu', 'GarageType', 
                 'GarageFinish', 'GarageQual', 'GarageCond', 'BsmtQual', 'BsmtCond', 
                 'BsmtExposure', 'BsmtFinType1', 'BsmtFinType2', 'MasVnrType']
    for col in none_cols:
        all_data[col] = all_data[col].fillna('None')
        
    # Numerical features where NA means 0
    zero_cols = ['GarageYrBlt', 'GarageArea', 'GarageCars', 'BsmtFinSF1', 'BsmtFinSF2', 
                 'BsmtUnfSF', 'TotalBsmtSF', 'BsmtFullBath', 'BsmtHalfBath', 'MasVnrArea']
    for col in zero_cols:
        all_data[col] = all_data[col].fillna(0)
        
    # Impute LotFrontage by median of Neighborhood
    all_data["LotFrontage"] = all_data.groupby("Neighborhood")["LotFrontage"].transform(
        lambda x: x.fillna(x.median()))
        
    # Others with mode
    mode_cols = ['MSZoning', 'Electrical', 'KitchenQual', 'Exterior1st', 'Exterior2nd', 'SaleType', 'Functional', 'Utilities']
    for col in mode_cols:
        all_data[col] = all_data[col].fillna(all_data[col].mode()[0])
        
    # --- Feature Transformation ---
    # Some numerical features are actually categorical
    all_data['MSSubClass'] = all_data['MSSubClass'].apply(str)
    all_data['OverallCond'] = all_data['OverallCond'].astype(str)
    all_data['YrSold'] = all_data['YrSold'].astype(str)
    all_data['MoSold'] = all_data['MoSold'].astype(str)
    
    # Skewness transformation - applying log1p to skewed numerical features (> 0.75)
    numeric_feats = all_data.dtypes[all_data.dtypes != "object"].index
    skewed_feats = all_data[numeric_feats].apply(lambda x: x.skew()).sort_values(ascending=False)
    skewness = pd.DataFrame({'Skew' :skewed_feats})
    skewness = skewness[abs(skewness) > 0.75]
    skewed_features = skewness.index
    for feat in skewed_features:
        all_data[feat] = np.log1p(all_data[feat])
        
    # --- Encoding and Scaling ---
    print("Encoding and scaling...")
    # Identify categorical and numerical columns
    categorical_cols = all_data.select_dtypes(include=['object']).columns
    numerical_cols = all_data.select_dtypes(exclude=['object']).columns
    
    # Build Preprocessing Pipeline
    # OneHotEncoding for categories, RobustScaler for numerical
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', RobustScaler(), numerical_cols),
            ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
        ]
    )
    
    # Split back into train and test
    train_clean = all_data[:ntrain]
    test_clean = all_data[ntrain:]
    
    # Fit and transform
    X_train = preprocessor.fit_transform(train_clean)
    X_test = preprocessor.transform(test_clean)
    
    # Save everything
    print(f"Saving preprocessed data to {output_dir}/")
    joblib.dump(X_train, os.path.join(output_dir, 'X_train.pkl'))
    joblib.dump(y_train, os.path.join(output_dir, 'y_train.pkl'))
    joblib.dump(X_test, os.path.join(output_dir, 'X_test.pkl'))
    joblib.dump(preprocessor, os.path.join(output_dir, 'preprocessor.pkl'))
    joblib.dump(test_ID, os.path.join(output_dir, 'test_ID.pkl'))
    
    print(f"Preprocessing complete! Shape of training set: {X_train.shape}")

if __name__ == "__main__":
    preprocess_data(
        'data/train.csv', 
        'data/test.csv'
    )
