# my_dag_v1.py
from __future__ import annotations

import json
import logging
from datetime import timedelta

import joblib
import pendulum
import pandas as pd
from google.cloud import bigquery, storage
from google.api_core.exceptions import GoogleAPICallError, DeadlineExceeded
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score

from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.providers.google.cloud.operators.bigquery import BigQueryInsertJobOperator
from airflow.operators.email import EmailOperator 

# CONFIG
PROJECT_ID        = "thedysonprojects-469414"
REGION            = "us-central1"   # Composer region
BIGQUERY_LOCATION = "EU"            # London Bikes is EU
DATASET_ID        = "ml_demo_eu"
FEATURE_TBL       = "bike_training_features"

GCS_BUCKET        = "thedysonprojects-469414-composer-artifacts-d340bd"
GCS_PREFIX        = "ml/london_bikes/{{ ds_nodash }}"  # per-run folder in GCS

EMAIL_TO          = ""

FEATURE_TBL_FQN = f"{PROJECT_ID}.{DATASET_ID}.{FEATURE_TBL}"

# Task 1 SQL: persist compact feature table in EU
SQL_CREATE_FEATURES = f"""
CREATE SCHEMA IF NOT EXISTS `{PROJECT_ID}.{DATASET_ID}` OPTIONS(location="{BIGQUERY_LOCATION}");

CREATE OR REPLACE TABLE `{FEATURE_TBL_FQN}` AS
SELECT
  CAST(duration / 60.0 AS FLOAT64) AS duration_minutes,
  EXTRACT(HOUR FROM start_date) AS start_hour,
  EXTRACT(DAYOFWEEK FROM start_date) AS day_of_week,  -- 1=Sun..7=Sat
  IF(EXTRACT(DAYOFWEEK FROM start_date) IN (1,7), 1, 0) AS is_weekend
FROM `bigquery-public-data.london_bicycles.cycle_hire`
WHERE duration IS NOT NULL
  AND duration BETWEEN 60 AND 7200  -- 1 to 120 minutes
  AND start_date BETWEEN TIMESTAMP('2015-01-01') AND TIMESTAMP('2016-12-31');
"""

# Task 2: Train + persist
def train_model(project_id: str, dataset_id: str, table_id: str, gcs_bucket: str, gcs_prefix: str, **_):
    """
    Load features from BQ (EU), train a simple classifier, save model + metrics to GCS,
    and return a summary for the notification/email.
    """
    bq = bigquery.Client(project=project_id)
    gs = storage.Client(project=project_id)
    table_fqn = f"{project_id}.{dataset_id}.{table_id}"

    # Robust BigQuery loading: preflight count, timeouts, retries
    def load_sample(limit: int) -> pd.DataFrame:
        q = f"""
            SELECT duration_minutes, start_hour, day_of_week, is_weekend
            FROM `{table_fqn}`
            LIMIT {limit}
        """
        logging.info("Submitting BQ query (limit=%d) in %s ...", limit, BIGQUERY_LOCATION)
        job = bq.query(q, location=BIGQUERY_LOCATION)
        logging.info("BigQuery job_id=%s", job.job_id)
        try:
            rows = job.result(timeout=180)  # keep tasks from hanging forever
        except DeadlineExceeded:
            logging.warning("BQ result() timed out for job_id=%s (limit=%d).", job.job_id, limit)
            raise
        except GoogleAPICallError as e:
            logging.error("BQ job failed: %s", e)
            raise
        # Use REST path only (avoid BigQuery Storage API permission needs)
        df_local = rows.to_dataframe(create_bqstorage_client=False)
        logging.info("Loaded %d rows (limit=%d).", len(df_local), limit)
        return df_local

    cnt_job = bq.query(f"SELECT COUNT(*) AS n FROM `{table_fqn}`", location=BIGQUERY_LOCATION)
    n_total = list(cnt_job.result(timeout=60))[0]["n"]
    logging.info("Feature table has %s rows total.", f"{n_total:,}")

    for lim in (50000, 20000, 10000):
        try:
            df = load_sample(lim)
            break
        except Exception as e:
            logging.warning("Retrying load with smaller limit due to: %r", e)
    else:
        raise RuntimeError("Unable to load sample from BigQuery after multiple attempts.")

    # Build label & ensure both classes present
    def build_label(data: pd.DataFrame, threshold: float = 20.0) -> pd.Series:
        return (data["duration_minutes"] > threshold).astype(int)

    y = build_label(df, 20.0)
    pos = int(y.sum())
    neg = int((1 - y).sum())
    logging.info("Class counts (thr=20): pos=%d, neg=%d", pos, neg)

    if y.nunique() < 2:
        logging.warning("Single-class detected; reloading balanced sample (2 x 10k).")
        balanced_q = f"""
        WITH pos AS (
          SELECT duration_minutes, start_hour, day_of_week, is_weekend
          FROM `{table_fqn}` WHERE duration_minutes > 20
          ORDER BY RAND() LIMIT 10000
        ),
        neg AS (
          SELECT duration_minutes, start_hour, day_of_week, is_weekend
          FROM `{table_fqn}` WHERE duration_minutes <= 20
          ORDER BY RAND() LIMIT 10000
        )
        SELECT * FROM pos UNION ALL SELECT * FROM neg
        """
        job = bq.query(balanced_q, location=BIGQUERY_LOCATION)
        logging.info("Balanced job_id=%s", job.job_id)
        df = job.result(timeout=180).to_dataframe(create_bqstorage_client=False)
        y = build_label(df, 20.0)
        if y.nunique() < 2:
            logging.warning("Still single-class; lowering threshold to 10 minutes.")
            y = build_label(df, 10.0)

    # Train/test split & model
    X = df[["start_hour", "day_of_week", "is_weekend"]]
    stratify_arg = y if y.nunique() >= 2 else None
    if stratify_arg is None:
        logging.warning("Proceeding without stratify due to single-class label.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify_arg
    )

    model = LogisticRegression(solver="liblinear", max_iter=1000)
    model.fit(X_train, y_train)

    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = (y_prob >= 0.5).astype(int)

    metrics = {
        "rows_total": int(len(df)),
        "positive_rate": float(y.mean()),
        "f1": float(f1_score(y_test, y_pred)),
        "roc_auc": float(roc_auc_score(y_test, y_prob)),
        "features": list(X.columns),
        "label_definition": "is_long_trip = duration_minutes > 20 (fallback to 10 if needed)",
    }

    # Persist artifacts to GCS
    local_model = "/tmp/model.joblib"
    local_metrics = "/tmp/metrics.json"
    joblib.dump(model, local_model)
    with open(local_metrics, "w") as f:
        json.dump(metrics, f, indent=2)

    bucket = gs.bucket(gcs_bucket)
    bucket.blob(f"{gcs_prefix}/model.joblib").upload_from_filename(local_model)
    bucket.blob(f"{gcs_prefix}/metrics.json").upload_from_filename(local_metrics)

    model_uri = f"gs://{gcs_bucket}/{gcs_prefix}/model.joblib"
    metrics_uri = f"gs://{gcs_bucket}/{gcs_prefix}/metrics.json"
    logging.info("Saved model → %s", model_uri)
    logging.info("Saved metrics → %s", metrics_uri)

    return {
        "project_id": project_id,
        "dataset": f"{project_id}.{dataset_id}",
        "table": table_fqn,
        "artifacts": {"model_uri": model_uri, "metrics_uri": metrics_uri},
        "metrics": metrics,
    }

# Task 3: Log completion
def log_completion(ti, **_):
    """Write a celebratory message + summary to Cloud Logging."""
    summary = ti.xcom_pull(task_ids="train_model")
    logging.info("🎉 Model training complete! Summary:\n%s", json.dumps(summary, indent=2))

# DAG definition
local_tz = pendulum.timezone("America/Toronto")

with DAG(
    dag_id="london_bikes_ml_pipeline",
    description="BigQuery → Train classifier → Save to GCS → Notify",
    start_date=pendulum.datetime(2025, 8, 1, tz=local_tz),
    schedule="0 0 * * 0",  # weekly (Sunday)
    catchup=False,
    default_args={"owner": "airflow", "retries": 0},
    tags=["demo", "ml", "bigquery", "composer"],
) as dag:

    # Task 1: Extract & persist features table in EU (debuggable & scalable)
    data_task = BigQueryInsertJobOperator(
        task_id="extract_features_to_bq",
        configuration={
            "query": {
                "query": SQL_CREATE_FEATURES,
                "useLegacySql": False,
                "priority": "INTERACTIVE",
            }
        },
        location=BIGQUERY_LOCATION,   # IMPORTANT: EU
        project_id=PROJECT_ID,
    )

    # Task 2: Train & persist artifacts to GCS
    training_task = PythonOperator(
        task_id="train_model",
        python_callable=train_model,
        op_kwargs={
            "project_id": PROJECT_ID,
            "dataset_id": DATASET_ID,
            "table_id": FEATURE_TBL,
            "gcs_bucket": GCS_BUCKET,
            "gcs_prefix": GCS_PREFIX,
        },
        execution_timeout=timedelta(minutes=10),  # avoid long hangs
    )

    # Task 3: Log completion to Cloud Logging
    notification_task = PythonOperator(
        task_id="log_completion",
        python_callable=log_completion,
    )

    #  Email metrics via SendGrid
    if EMAIL_TO:
        email_task = EmailOperator(
        task_id="email_metrics",
        to=[EMAIL_TO],
        from_email="thedyson.luzon@gmail.com",  
        subject="London Bikes ML run — {{ ds }}",
        html_content="""
            <h3>🎉 Model training complete ({{ ds }})</h3>
            <p><b>Project:</b> {{ params.project_id }}</p>
            <p><b>Feature table:</b> {{ params.table_fqn }}</p>
            {% set s = ti.xcom_pull(task_ids='train_model') %}
            <p><b>F1:</b> {{ s['metrics']['f1'] }}, <b>ROC AUC:</b> {{ s['metrics']['roc_auc'] }}</p>
            <p><b>Model:</b> <code>{{ s['artifacts']['model_uri'] }}</code><br/>
            <b>Metrics:</b> <code>{{ s['artifacts']['metrics_uri'] }}</code></p>
        """,
        conn_id="sendgrid_default",              
        params={"project_id": PROJECT_ID, "table_fqn": FEATURE_TBL_FQN},
    )
        data_task >> training_task >> email_task >> notification_task
    else:
        data_task >> training_task >> notification_task
