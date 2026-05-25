import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split

class DataLoader:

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
    
    def save_data(df: pd.DataFrame, path: str) -> None:
        """
        Save DataFrame to file. Supports CSV, Excel, JSON, and Parquet formats.
        
        Parameters
        ----------
        df : pd.DataFrame
            DataFrame to save
        path : str
            Output file path with extension (.csv, .xlsx, .json, .parquet)
        
        Returns
        -------
        None
        """
        file_ext = Path(path).suffix.lower()
        
        try:
            if file_ext == '.csv':
                df.to_csv(path, index=False)
            elif file_ext == '.xlsx':
                df.to_excel(path, index=False)
            elif file_ext == '.json':
                df.to_json(path, orient='records', indent=2)
            elif file_ext == '.parquet':
                df.to_parquet(path, index=False)
            else:
                raise ValueError(f"Unsupported file type: {file_ext}. Use .csv, .xlsx, .json, or .parquet")
            
            print(f"[DataLoader] Saved -> {path} ({df.shape[0]} rows, {df.shape[1]} columns)")
        
        except Exception as e:
            raise IOError(f"Failed to save data to {path}: {str(e)}")
        
    def feature_target_split(df : pd.DataFrame, target : str):

        if target not in df.columns:
            raise ValueError(f"{target} is not present in the DataFrame.")
        
        X = df.drop(columns=[target])
        y = df[target]

        return X, y

    def num_cat_split(df : pd.DataFrame):

        num = df.select_dtypes(['number'])
        cat = df.select_dtypes(['object','category'])

        return num, cat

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
