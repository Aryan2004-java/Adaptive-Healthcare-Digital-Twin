import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

def preprocess_vital_signs_data(path, target_column="Risk Category"):
    """
    Complete preprocessing pipeline for Human Vital Signs Dataset 2024
    Binary classification: Low Risk (0) vs High Risk (1)
    """
    try:
        print("\n" + "=" * 60)
        print("PREPROCESSING HUMAN VITAL SIGNS DATASET - BINARY")
        print("=" * 60)
        
        # 1. Load Data
        print("\n1. Loading dataset...")
        df = pd.read_csv(path)
        print(f"   ✓ Loaded {len(df)} samples")
        print(f"   ✓ Features: {len(df.columns)}")
        
        # 2. Display initial info
        print("\n2. Dataset Info:")
        print(f"   Shape: {df.shape}")
        
        # 3. Remove non-ML columns and derived features (to prevent data leakage)
        print("\n3. Removing non-ML and derived features...")
        columns_to_drop = ["Patient ID", "Timestamp"]
        # Remove derived features that cause 100% accuracy (data leakage)
        derived_features = ["Derived_BMI", "Derived_MAP", "Derived_Pulse_Pressure", "Derived_HRV"]
        columns_to_drop.extend(derived_features)
        
        existing_drops = [col for col in columns_to_drop if col in df.columns]
        if existing_drops:
            df = df.drop(columns=existing_drops)
            print(f"   ✓ Dropped: {existing_drops}")
            if any(feat in existing_drops for feat in derived_features):
                print(f"   ℹ️  Removed derived features to prevent data leakage")
        
        # 4. Handle missing values
        print("\n4. Handling missing values...")
        missing_before = df.isnull().sum().sum()
        if missing_before > 0:
            print(f"   Found {missing_before} missing values")
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].median())
            print(f"   ✓ Filled missing values with median")
        else:
            print(f"   ✓ No missing values found")
        
        # 5. Encode Gender (categorical)
        print("\n5. Encoding categorical features...")
        if "Gender" in df.columns:
            gender_values = df["Gender"].unique()
            print(f"   Gender values found: {gender_values}")
            
            # Map to numeric (handle variations)
            gender_map = {
                "Male": 1, "male": 1, "M": 1, "m": 1,
                "Female": 0, "female": 0, "F": 0, "f": 0
            }
            df["Gender"] = df["Gender"].map(gender_map)
            
            # Safety check for unmapped gender values
            if df["Gender"].isnull().any():
                unmapped_count = df["Gender"].isnull().sum()
                print(f"   ⚠️  Warning: {unmapped_count} gender values couldn't be mapped")
                df = df.dropna(subset=["Gender"])
                print(f"   Dropped {unmapped_count} rows with invalid gender")
            
            print(f"   ✓ Gender encoded (Male=1, Female=0)")
        
        # 6. Encode Target - BINARY (Low Risk vs High Risk)
        print("\n6. Encoding target variable (BINARY)...")
        if target_column in df.columns:
            risk_values = df[target_column].unique()
            print(f"   Risk categories found: {risk_values}")
            
            # Binary mapping
            risk_map = {
                "Low Risk": 0, "low risk": 0, "Low": 0, "Normal": 0,
                "High Risk": 1, "high risk": 1, "High": 1, "Abnormal": 1
            }
            df[target_column] = df[target_column].map(risk_map)
            
            # Check for unmapped values
            if df[target_column].isnull().any():
                unmapped_count = df[target_column].isnull().sum()
                print(f"   ⚠️  Warning: {unmapped_count} risk categories couldn't be mapped")
                print(f"   Dropping {unmapped_count} rows with unmapped values")
                df = df.dropna(subset=[target_column])
            
            print(f"   ✓ Risk encoded (Low Risk=0, High Risk=1)")
            
            # Show distribution
            risk_dist = df[target_column].value_counts().sort_index()
            print(f"\n   Risk Distribution:")
            for risk_level, count in risk_dist.items():
                risk_name = "Low Risk" if risk_level == 0 else "High Risk"
                percentage = (count / len(df)) * 100
                print(f"   {risk_name:12s}: {count:6d} ({percentage:5.1f}%)")
        
        # 7. Feature Selection
        print("\n7. Preparing features and target...")
        X = df.drop(target_column, axis=1)
        y = df[target_column].astype(int)
        
        feature_list = list(X.columns)
        print(f"   ✓ Features ({X.shape[1]}):")
        for i, feat in enumerate(feature_list, 1):
            print(f"      {i:2d}. {feat}")
        print(f"   ✓ Target classes: {sorted(y.unique())} (0=Low Risk, 1=High Risk)")
        
        # 8. Train-Test Split (stratified for balanced classes)
        print("\n8. Splitting dataset...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, 
            test_size=0.2, 
            random_state=42, 
            stratify=y
        )
        print(f"   ✓ Training samples: {len(X_train):,}")
        print(f"   ✓ Testing samples:  {len(X_test):,}")
        
        # Show split distribution
        train_dist = pd.Series(y_train).value_counts().sort_index()
        test_dist = pd.Series(y_test).value_counts().sort_index()
        print(f"\n   Training distribution:")
        print(f"     Low Risk:  {train_dist[0]:,} ({train_dist[0]/len(y_train)*100:.1f}%)")
        print(f"     High Risk: {train_dist[1]:,} ({train_dist[1]/len(y_train)*100:.1f}%)")
        
        # 9. Feature Scaling
        print("\n9. Scaling features...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        print(f"   ✓ Features scaled using StandardScaler")
        
        # 10. Save artifacts
        print("\n10. Saving preprocessing artifacts...")
        joblib.dump(scaler, 'vital_signs_scaler.pkl')
        print(f"   ✓ Scaler saved: vital_signs_scaler.pkl")
        
        # Save feature names for later use
        feature_info = {
            'feature_names': feature_list,
            'feature_count': len(feature_list),
            'target_mapping': {
                0: 'Low Risk',
                1: 'High Risk'
            },
            'classification_type': 'binary'
        }
        joblib.dump(feature_info, 'feature_info.pkl')
        print(f"   ✓ Feature info saved: feature_info.pkl")
        
        print("\n" + "=" * 60)
        print("PREPROCESSING COMPLETE!")
        print("=" * 60)
        print(f"✓ Ready for binary classification training")
        print(f"✓ Training shape: {X_train_scaled.shape}")
        print(f"✓ Testing shape: {X_test_scaled.shape}")
        print(f"✓ Using {len(feature_list)} core vital signs features (no derived features)")
        
        return X_train_scaled, X_test_scaled, y_train, y_test, scaler, feature_list
        
    except FileNotFoundError:
        print(f"\n❌ Error: File not found at {path}")
        print("   Please check the file path and try again.")
        return None
    except Exception as e:
        print(f"\n❌ Error during preprocessing: {str(e)}")
        import traceback
        traceback.print_exc()
        return None


if __name__ == "__main__":
    # Update this path to your dataset location
    DATA_PATH = "../data/human_vital_signs_dataset_2024.csv"
    
    results = preprocess_vital_signs_data(DATA_PATH)
    
    if results:
        X_train, X_test, y_train, y_test, scaler, feature_names = results
        print(f"\n✅ SUCCESS! Ready for model training")
    else:
        print("\n❌ Preprocessing failed. Please check the errors above.")