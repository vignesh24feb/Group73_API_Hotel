"""No work pool or worker needed. Keep this process running for scheduled jobs."""
from src.flow import hotel_pipeline

if __name__=='__main__':
    hotel_pipeline.serve(name='group165-every-two-minutes',interval=120,tags=['group165','hotel'])
