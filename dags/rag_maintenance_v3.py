from airflow import DAG
from airflow.operators.python import PythonOperator
from datetime import datetime, timedelta
import subprocess
import os

# Base path for scripts
BASE_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(BASE_PATH, "scripts", "airflow")

default_args = {
    'owner': 'antigravity',
    'depends_on_past': False,
    'start_date': datetime(2026, 3, 1),
    'email_on_failure': False,
    'email_on_retry': False,
    'retries': 1,
    'retry_delay': timedelta(minutes=5),
}

dag = DAG(
    'rag_pipeline_maintenance_v3',
    default_args=default_args,
    description='Periodic maintenance for RAG pipeline (Cache refresh, BM25 rebuild, Health checks)',
    schedule_interval=timedelta(hours=1),
    catchup=False,
)

def run_script(script_name):
    script_path = os.path.join(SCRIPTS_DIR, script_name)
    # Use the same python interpreter
    result = subprocess.run(['python', script_path], capture_output=True, text=True)
    if result.returncode != 0:
        raise Exception(f"Script {script_name} failed with error: {result.stderr}")
    print(result.stdout)

t1 = PythonOperator(
    task_id='refresh_cag_cache',
    python_callable=run_script,
    op_args=['refresh_cache.py'],
    dag=dag,
)

t2 = PythonOperator(
    task_id='rebuild_bm25_index',
    python_callable=run_script,
    op_args=['rebuild_bm25.py'],
    dag=dag,
)

t3 = PythonOperator(
    task_id='system_health_check',
    python_callable=run_script,
    op_args=['monitor_health.py'],
    dag=dag,
)

# Correct dependency order:
# 1. rebuild_bm25_index  — rebuild the keyword index from latest documents
# 2. refresh_cag_cache   — refresh query context cache with new index in place
# 3. system_health_check — validate the updated system state
t2 >> t1 >> t3
