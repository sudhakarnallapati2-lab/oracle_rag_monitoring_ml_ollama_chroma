import pandas as pd, numpy as np, pickle

def load_data(path):
    return pd.read_excel(path, engine='openpyxl')

def feature_engineer(df):
    df = df.copy()
    df['submit_time'] = pd.to_datetime(df['submit_time'])
    df['run_minutes'] = (df['elapsed_seconds'] / 60.0).fillna(0)
    df['is_long'] = (df['run_minutes'] > 60).astype(int)
    cat = pd.get_dummies(df[['program','user_name']], drop_first=True)
    num = df[['run_minutes','cpu_usage_pct','memory_mb','io_wait_ms']].fillna(0)
    X = pd.concat([num, cat], axis=1)
    y = df['is_long']
    return X, y

def save_model(model, path):
    with open(path, 'wb') as f:
        pickle.dump(model, f)

def load_model(path):
    with open(path, 'rb') as f:
        return pickle.load(f)
