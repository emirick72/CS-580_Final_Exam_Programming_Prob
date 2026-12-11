
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def load_and_split_data(
    csv_path: str,
    val_size: float = 0.15,
    test_size: float = 0.15,
    random_state: int = 42
):
    df = pd.read_csv(csv_path)
    df = df.fillna(0)

    X = df.iloc[:, :-1].to_numpy(dtype=np.float32)
    y = df.iloc[:, -1].to_numpy(dtype=np.float32)

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size = test_size, random_state=random_state, stratify=y
    )

    relative_val_size = val_size / (1.0 - test_size)
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp,
        y_temp,
        test_size = relative_val_size,
        random_state=random_state,
        stratify = y_temp
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    return X_train, y_train, X_val, y_val, X_test, y_test