import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

def load_data(path : str) -> pd.DataFrame:

    file = Path(path).suffix

    if file == '.csv':
        return pd.read_csv(path)
    elif file == '.xlsx':
        return pd.read_excel(path)
    elif file == '.json':
        return pd.read_json(path)
    elif file == '.parquet':
        return pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported File type: {file}")
    
def feature_target_split(df : pd.DataFrame, target : str):

    if target not in df.columns:
        raise ValueError(f"{target} is not present in the DataFrame.")
    
    X = df.drop(columns=[target])
    y = df[target]

    return X, y

def get_num_cat_cols(df : pd.DataFrame):
    
    num = df.select_dtypes(['number']).columns.to_list()
    col = df.select_dtypes(['object','category']).columns.to_list()

    return num, col

def train_test_split_data(X, y, test_size: float = 0.2, random_state: int = 42, shuffle: bool = True):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        shuffle=shuffle
    )

    return X_train, X_test, y_train, y_test
