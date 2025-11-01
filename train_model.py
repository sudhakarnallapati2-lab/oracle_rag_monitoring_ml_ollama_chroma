from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score
from utils import load_data, feature_engineer, save_model
import os

DATA_PATH = os.path.join('data','sample_ebs_requests.xlsx')
MODEL_PATH = os.path.join('model','xgb_ebs_longrun.pkl')

def train():
    df = load_data(DATA_PATH)
    X, y = feature_engineer(df)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    model = XGBClassifier(n_estimators=50, max_depth=6, use_label_encoder=False, eval_metric='logloss', random_state=42)
    model.fit(X_train, y_train)
    preds = model.predict_proba(X_test)[:,1]
    auc = roc_auc_score(y_test, preds)
    print('AUC:', auc)
    y_pred = (preds > 0.5).astype(int)
    print(classification_report(y_test, y_pred))
    save_model(model, MODEL_PATH)
    print('Model saved to', MODEL_PATH)

if __name__ == '__main__':
    train()
