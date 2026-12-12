import pandas as pd
from src.pipeline import FEATURES, load_data, run_pipeline
from fastapi.testclient import TestClient
from src.api import app

def test_data_and_leakage():
    df=load_data()
    assert len(df)>100000
    assert 'reservation_status' not in FEATURES
    assert 'reservation_status_date' not in FEATURES

def test_api_health_and_missing_metrics():
    r=TestClient(app).get('/health')
    assert r.status_code==200 and r.json()['group_id']=='165'

def test_end_to_end(tmp_path):
    df=load_data().groupby('is_canceled',group_keys=False).sample(n=150,random_state=165)
    p=tmp_path/'small.csv';df.to_csv(p,index=False)
    result=run_pipeline(p,tmp_path/'out')
    assert 0<=result['roc_auc']<=1
    assert (tmp_path/'out'/'feature_importance.png').exists()
    assert (tmp_path/'out'/'metrics.json').exists()
