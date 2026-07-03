import numpy as np
import pandas as pd

from smartgrid_loader import load_all_data

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler


def preprocess_data():

    print("=" * 60)
    print("SMART GRID PREPROCESSING")
    print("=" * 60)

    # ---------------------------------------------------
    # 1. Load Dataset
    # ---------------------------------------------------

    df = load_all_data(
        "data/smart_grid/binaryAllNaturalPlusNormalVsAttacks"
    )

    print("\nDataset Loaded Successfully")
    print("Shape:", df.shape)

    # ---------------------------------------------------
    # 2. Separate Features and Labels
    # ---------------------------------------------------

    X = df.drop(columns=["marker"])
    y = df["marker"]

    print("Features Shape :", X.shape)
    print("Labels Shape   :", y.shape)

    # ---------------------------------------------------
    # 3. Convert everything to numeric
    # ---------------------------------------------------

    print("\nConverting columns to numeric...")

    X = X.apply(pd.to_numeric, errors="coerce")

    # ---------------------------------------------------
    # 4. Replace Infinity with NaN
    # ---------------------------------------------------

    print("Replacing Infinity values...")

    X.replace([np.inf, -np.inf], np.nan, inplace=True)

    # ---------------------------------------------------
    # 5. Count Missing Values
    # ---------------------------------------------------

    missing = X.isna().sum().sum()

    print("Missing Values Found:", missing)

    # ---------------------------------------------------
    # 6. Fill Missing Values
    # ---------------------------------------------------

    print("Filling Missing Values...")

    X = X.fillna(0)

    # ---------------------------------------------------
    # 7. Encode Labels
    # ---------------------------------------------------

    print("Encoding Labels...")

    encoder = LabelEncoder()

    y = encoder.fit_transform(y)

    print("Classes:", list(encoder.classes_))

    # ---------------------------------------------------
    # 8. Scale Features
    # ---------------------------------------------------

    print("Scaling Features...")

    scaler = StandardScaler()

    X = scaler.fit_transform(X)

    print("Scaling Complete!")

    # ---------------------------------------------------
    # 9. Train Test Split
    # ---------------------------------------------------

    print("Splitting Dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y,
    )

    print("\nPreprocessing Completed Successfully!")

    print("Training Samples :", len(X_train))
    print("Testing Samples  :", len(X_test))

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":

    preprocess_data()