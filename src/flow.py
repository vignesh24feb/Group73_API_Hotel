"""Prefect 3 workflow. Run: python -m src.flow (one run) or python -m src.serve (schedule)."""
from prefect import flow, task, get_run_logger
from src.pipeline import load_data, analyze, train

@task(name='ingest-data',retries=2,retry_delay_seconds=5)
def ingest():
    return load_data()

@task(name='preprocess-and-eda')
def preprocess_and_eda(df):
    analyze(df)
    return df

@task(name='train-and-monitor')
def model_and_monitor(df):
    return train(df)

@flow(name='group165-hotel-pipeline',log_prints=True)
def hotel_pipeline():
    logger=get_run_logger()
    df=ingest()
    df=preprocess_and_eda(df)
    metrics=model_and_monitor(df)
    logger.info('Group 165 metrics: accuracy=%s, roc_auc=%s',metrics['accuracy'],metrics['roc_auc'])
    return metrics

if __name__=='__main__':
    hotel_pipeline()
