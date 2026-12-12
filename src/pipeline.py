"""Leakage-aware hotel cancellation analysis; callable without Prefect."""
import json, logging
from datetime import datetime, timezone
from pathlib import Path
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / 'data' / 'hotel_bookings.csv'
OUT = BASE / 'outputs'
LOG = logging.getLogger('group165')
# Only information plausibly available when a booking is made. Exclude status/date and
# assigned room, booking changes, waiting-list and other potentially post-booking fields.
FEATURES = ['hotel','lead_time','arrival_date_month','stays_in_weekend_nights',
            'stays_in_week_nights','adults','children','babies','meal','country',
            'market_segment','distribution_channel','is_repeated_guest',
            'previous_cancellations','previous_bookings_not_canceled',
            'reserved_room_type','deposit_type','customer_type',
            'required_car_parking_spaces','total_of_special_requests']
TARGET='is_canceled'

def load_data(path=DATA):
    df=pd.read_csv(path)
    missing=set(FEATURES+[TARGET])-set(df.columns)
    if missing: raise ValueError(f'Missing required columns: {sorted(missing)}')
    if not set(df[TARGET].dropna().unique()).issubset({0,1}):
        raise ValueError('is_canceled must contain only 0/1')
    LOG.info('Loaded %s rows and %s columns',*df.shape)
    return df

def analyze(df, out=OUT):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    df.describe(include='all').transpose().to_csv(out/'summary_statistics.csv')
    df.dtypes.astype(str).rename('dtype').to_csv(out/'data_types.csv')
    df.isna().sum().rename('missing_count').to_csv(out/'missing_values.csv')
    numeric=df.select_dtypes(include='number')
    corr=numeric.corr(numeric_only=True)
    corr.to_csv(out/'correlations.csv')
    grouped=df.groupby('hotel',dropna=False)[TARGET].agg(['mean','count'])
    grouped.to_csv(out/'cancellation_by_hotel.csv')
    pd.crosstab(df['deposit_type'].fillna('Missing'),df[TARGET],normalize='index').to_csv(out/'categorical_association.csv')
    pd.crosstab(pd.cut(df['lead_time'],bins=[-1,7,30,90,180,float('inf')],labels=['0-7','8-30','31-90','91-180','181+']),df[TARGET],normalize='index').to_csv(out/'lead_time_bins.csv')
    fig,ax=plt.subplots(figsize=(6,4));df[TARGET].value_counts().sort_index().plot.bar(ax=ax,color=['#087e8b','#ef8354']);ax.set(title='Cancellation distribution',xlabel='Cancelled (0=no, 1=yes)',ylabel='Bookings');fig.tight_layout();fig.savefig(out/'univariate_cancellations.png',dpi=130);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4));grouped['mean'].plot.bar(ax=ax,color='#087e8b');ax.set(title='Cancellation rate by hotel',ylabel='Rate',ylim=(0,1));fig.tight_layout();fig.savefig(out/'bivariate_hotel.png',dpi=130);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,5));im=ax.imshow(corr.fillna(0).values,cmap='coolwarm',vmin=-1,vmax=1);ax.set(title='Numeric correlation heatmap',xticks=range(len(corr)),yticks=range(len(corr)),xticklabels=corr.columns,yticklabels=corr.columns);ax.tick_params(axis='x',labelrotation=90,labelsize=6);ax.tick_params(axis='y',labelsize=6);fig.colorbar(im,ax=ax);fig.tight_layout();fig.savefig(out/'correlation_heatmap.png',dpi=130);plt.close(fig)
    LOG.info('Saved EDA statistics, correlations, binning and charts')

def train(df,out=OUT):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    X=df[FEATURES].copy(); y=df[TARGET].astype(int)
    for c in X.select_dtypes(include='object'):
        X[c]=X[c].fillna('Missing').astype(str)
    nums=X.select_dtypes(include='number').columns.tolist()
    cats=[c for c in FEATURES if c not in nums]
    preprocess=ColumnTransformer([
        ('numeric',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),nums),
        ('categorical',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore'))]),cats)
    ])
    model=Pipeline([('preprocess',preprocess),('classifier',RandomForestClassifier(n_estimators=45,max_depth=12,min_samples_leaf=5,n_jobs=-1,random_state=165))])
    X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=.2,random_state=165,stratify=y)
    model.fit(X_train,y_train)
    pred=model.predict(X_test);prob=model.predict_proba(X_test)[:,1]
    metrics={'group_id':'165','rows':len(df),'train_rows':len(X_train),'test_rows':len(X_test),
             'accuracy':round(float(accuracy_score(y_test,pred)),4),'roc_auc':round(float(roc_auc_score(y_test,prob)),4),
             'classification_report':classification_report(y_test,pred,output_dict=True),
             'created_at':datetime.now(timezone.utc).isoformat()}
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    joblib.dump(model,out/'hotel_cancellation_model.joblib')
    # Permutation importance on held-out records, with bounded sample for 2-min schedule.
    sample=X_test.sample(n=min(400,len(X_test)),random_state=165)
    imp=permutation_importance(model,sample,y_test.loc[sample.index],n_repeats=2,random_state=165,n_jobs=1,scoring='roc_auc')
    importance=pd.Series(imp.importances_mean,index=FEATURES).sort_values(ascending=False)
    importance.rename('importance').to_csv(out/'feature_importance.csv')
    fig,ax=plt.subplots(figsize=(8,5));importance.head(12).sort_values().plot.barh(ax=ax,color='#087e8b');ax.set(title='Permutation feature importance (held-out sample)',xlabel='ROC-AUC decrease');fig.tight_layout();fig.savefig(out/'feature_importance.png',dpi=130);plt.close(fig)
    LOG.info('Model trained: accuracy=%.4f AUC=%.4f',metrics['accuracy'],metrics['roc_auc'])
    return metrics

def run_pipeline(path=DATA,out=OUT):
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(levelname)s %(message)s')
    df=load_data(path);analyze(df,out);return train(df,out)

if __name__=='__main__':
    print(json.dumps(run_pipeline(),indent=2))
