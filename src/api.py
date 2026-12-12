"""Local FastAPI with Prefect built-in API proxy for application metadata."""
import json, os
from pathlib import Path
import httpx
from fastapi import FastAPI, HTTPException
from src.pipeline import OUT

app=FastAPI(title='Group 165 Hotel ML API',version='1.0.0')
PREFECT_API='http://127.0.0.1:4200/api'  # Local-only, no credentials

def prefect_post(route,body):
    try:
        with httpx.Client(timeout=15) as client:
            r=client.post(f'{PREFECT_API}/{route}',json=body)
            r.raise_for_status()
            return r.json()
    except httpx.HTTPError as e:
        raise HTTPException(status_code=503,detail=f'Prefect API unavailable: {e}') from e

@app.get('/health')
def health(): return {'status':'ok','group_id':'165'}

@app.get('/model/metrics')
def metrics():
    p=OUT/'metrics.json'
    if not p.exists(): raise HTTPException(status_code=404,detail='Run pipeline first')
    return json.loads(p.read_text())

@app.get('/prefect/flows')
def flows():
    rows=prefect_post('flows/filter',{'limit':10,'offset':0})
    return [{'id':x['id'],'name':x['name'],'created':x.get('created')} for x in rows]

@app.get('/prefect/deployments')
def deployments():
    rows=prefect_post('deployments/filter',{'limit':10,'offset':0})
    return [{'id':x['id'],'name':x['name'],'flow_id':x['flow_id'],'paused':x.get('paused')} for x in rows]

@app.get('/prefect/runs')
def runs():
    rows=prefect_post('flow_runs/filter',{'limit':10,'offset':0,'sort':'START_TIME_DESC'})
    return [{'id':x['id'],'name':x['name'],'state_type':x.get('state_type'),'start_time':x.get('start_time')} for x in rows]

@app.get('/prefect/counts')
def counts():
    return {'flows':len(prefect_post('flows/filter',{'limit':200,'offset':0})),
            'deployments':len(prefect_post('deployments/filter',{'limit':200,'offset':0})),
            'recent_runs':len(prefect_post('flow_runs/filter',{'limit':200,'offset':0}))}
