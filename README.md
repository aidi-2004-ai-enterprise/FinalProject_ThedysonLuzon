
## Set vars
```
ENV="airflow-compose"
REGION="us-central1"
DAG_ID="london_bikes_ml_pipeline"
DAG_FILE="my_dag_v1.py"             
EXEC_DATE="2025-08-19T01:03:27.884461+00:00" 
```
## See available runs to copy the right EXEC_DATE
```
gcloud composer environments run "$ENV" --location "$REGION" \
  dags list-runs -- -d "$DAG_ID"
```
## 1) Extract features
```
gcloud composer environments run "$ENV" --location "$REGION" \
  tasks run -- "$DAG_ID" extract_features_to_bq "$EXEC_DATE" \
  --raw --subdir "DAGS_FOLDER/$DAG_FILE"
```
## 2) Train model
```
gcloud composer environments run "$ENV" --location "$REGION" \
  tasks run -- "$DAG_ID" train_model "$EXEC_DATE" \
  --raw --subdir "DAGS_FOLDER/$DAG_FILE"
```
## 3) Log completion
```
gcloud composer environments run "$ENV" --location "$REGION" \
  tasks run -- "$DAG_ID" log_completion "$EXEC_DATE" \
  --raw --subdir "DAGS_FOLDER/$DAG_FILE"
```
## Artifacts
```
gsutil cat gs://thedysonprojects-469414-composer-artifacts-d340bd/ml/london_bikes/20250810/metrics.json | jq .
gsutil ls  gs://thedysonprojects-469414-composer-artifacts-d340bd/ml/london_bikes/20250810/
```
## Email metrics
```
gcloud composer environments run "$ENV" --location "$REGION" \
  tasks run -- "$DAG_ID" email_metrics "$EXEC_DATE" \
  --raw --subdir "DAGS_FOLDER/$DAG_FILE"
```