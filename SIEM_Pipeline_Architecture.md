# SIEM Noise Reduction — End-to-End ML Pipeline

**Target**: MacBook Pro M1 32GB | Open-source only | Local K8s

---

## Architecture Diagram 1 — Training & Model Serving

```mermaid
graph TD
    DS[("cybersecurity_attacks.csv\n40k rows · 25 features")]

    subgraph TRAIN ["Training Pipeline (ZenML)"]
        DS --> PP[Preprocessing\npandas · scikit-learn]
        PP --> FE[Feature Engineering\nencoding · scaling · SMOTE]
        FE --> RM_TRAIN[Reward Model Training\nPyTorch MLP\nfed by Label Studio feedback]
        FE --> OPT[Optuna HPO\nObjective = Reward Model Score\n+ F1/Precision]
        OPT --> CLF[Best Classifier\nXGBoost / LightGBM]
        CLF --> MLF[MLflow Model Registry\nexperiment tracking\nartifact storage]
        RM_TRAIN --> MLF
    end

    subgraph K8S ["Local K8s Cluster (OrbStack + Kind)"]
        MLF --> KS[KServe InferenceService\nClassifier endpoint]
        KS --> APP[Detection App\nFastAPI]
        APP -- noise --> DISC[Discard / Audit Log]
        APP -- real alert --> OLLAMA[Ollama\nLlama-3 / Mistral-7B\nAlert Analysis]
        OLLAMA --> REPORT[Enriched Alert Report]
    end
```

---

## Architecture Diagram 2 — Monitoring, Drift Detection & Retraining

```mermaid
graph TD
    KS[KServe — Live Predictions]
    PROM[Prometheus\nMetrics Store]
    GRAF[Grafana\nDashboards]

    subgraph MONITOR ["Monitoring Layer"]
        KS -- prediction logs --> EV[Evidently AI\nFeature + Prediction Drift]
        KS -- latency · throughput --> PROM
        EV -- drift report --> PROM
        PROM --> GRAF
    end

    subgraph RLHF_LOOP ["RLHF + Retraining Loop"]
        EV -- drift > threshold --> LS[Label Studio\nHuman-in-the-Loop\nAnalyst labels borderline alerts]
        LS -- preference data --> RM_RT[Reward Model Re-train\nPyTorch MLP]
        RM_RT --> ZENML[ZenML Retrain Pipeline\nOptuna HPO re-run]
        ZENML -- challenger model --> GATE{HITL Approval\nLabel Studio / Slack webhook}
        GATE -- approved --> MLF[MLflow Registry\nnew champion version]
        MLF -- rolling deploy --> KS
        GATE -- rejected --> ZENML
    end
```

---

## Tool Stack

| Layer | Tool | Why |
|---|---|---|
| **Infrastructure** | OrbStack (preferred M1) or Kind | Native ARM K8s, low RAM overhead |
| **Pipeline Orchestration** | ZenML | Declarative pipelines, retrain triggers, HITL steps |
| **Preprocessing** | pandas, scikit-learn, imbalanced-learn | SMOTE for class imbalance on alert data |
| **Classifier** | XGBoost + LightGBM (candidates) | Fast on M1, handles tabular well |
| **Reward Model** | PyTorch (small MLP, ≤3 layers) | Scores classifier output vs human preference |
| **HPO** | Optuna | TPE sampler, pruning via MedianPruner |
| **Experiment Tracking** | MLflow | Local server, artifact + metric storage |
| **HITL Annotation** | Label Studio | Web UI for analyst feedback, preference pairs |
| **Model Serving** | KServe | K8s-native, supports sklearn/XGBoost natively |
| **LLM Analysis** | Ollama | Native M1 inference, pull llama3 or mistral:7b |
| **Detection App** | FastAPI | Calls KServe → Ollama chain |
| **Drift Detection** | Evidently AI | PSI / KS test on features + predictions |
| **Metrics Storage** | Prometheus + Grafana | Time-series drift scores, model metrics |

---

## Step-by-Step Implementation

### Phase 0 — Environment Setup

```bash
# 1. Install OrbStack (native M1 K8s)
brew install orbstack

# 2. Install Ollama and pull model
brew install ollama
ollama pull llama3          # ~4GB, fits in 4-5GB RAM

# 3. Python env
python3 -m venv .venv && source .venv/bin/activate
pip install zenml mlflow optuna xgboost lightgbm \
    evidently label-studio fastapi uvicorn \
    imbalanced-learn torch torchvision

# 4. Start MLflow server
mlflow server --host 0.0.0.0 --port 5000 &

# 5. Start Label Studio
label-studio start --port 8080 &

# 6. Deploy KServe on local K8s
kubectl apply -f https://github.com/kserve/kserve/releases/download/v0.11.2/kserve.yaml
```

---

### Phase 1 — Data Preparation

**Target column**: `Attack Type` (multiclass) or derive binary `is_noise` from `Severity Level` + `Action Taken`

```
Steps:
1. Load cybersecurity_attacks.csv
2. Drop PII-like cols (User Information, Proxy Information) or hash them
3. Encode categoricals: Protocol, Traffic Type, Attack Signature, etc.
4. Scale numerics: Packet Length, Anomaly Scores, Source/Dest Port
5. Handle imbalance with SMOTE (noise class likely dominant)
6. Train/val/test split: 70/15/15 — stratified
```

ZenML step: `data_ingestion` → `preprocessing` → `feature_engineering`

---

### Phase 2 — Reward Model (RLHF Foundation)

**Purpose**: Replace raw accuracy as HPO objective with a human-preference-aligned score.

```python
# Reward Model: small MLP
# Input: [alert_features (encoded) + classifier_confidence + prediction_label]
# Output: scalar reward score ∈ [0, 1]

# Training data source: Label Studio preference pairs
# Analyst sees two classifier outputs for same alert → picks better one
# Bradley-Terry model converts pairwise prefs → reward scores
```

Steps:
1. Export 500–1000 labeled samples from Label Studio (initial batch from static dataset)
2. Train reward MLP: `nn.Linear → ReLU → nn.Linear → Sigmoid`
3. Register reward model in MLflow as `reward_model_v1`
4. Use reward model's `score()` as Optuna objective

---

### Phase 3 — Optuna HPO for Classifier

```python
import optuna, mlflow, xgboost as xgb

def objective(trial):
    params = {
        "n_estimators":     trial.suggest_int("n_estimators", 100, 800),
        "max_depth":        trial.suggest_int("max_depth", 3, 10),
        "learning_rate":    trial.suggest_float("learning_rate", 1e-3, 0.3, log=True),
        "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
    }
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)
    preds = model.predict(X_val)
    confs = model.predict_proba(X_val)

    # Reward model scores each prediction
    reward_scores = reward_model.score(X_val, preds, confs)
    return reward_scores.mean()  # Optuna maximizes this

study = optuna.create_study(direction="maximize",
                            pruner=optuna.pruners.MedianPruner())
study.optimize(objective, n_trials=50, n_jobs=4)
```

Best trial params → train final model → log to MLflow → register as `classifier_v1`

---

### Phase 4 — KServe Deployment

```yaml
# classifier-inferenceservice.yaml
apiVersion: serving.kserve.io/v1beta1
kind: InferenceService
metadata:
  name: siem-classifier
spec:
  predictor:
    sklearn:              # or xgboost
      storageUri: "pvc://mlflow-artifacts/classifier_v1"
      resources:
        requests:
          memory: "1Gi"
          cpu: "500m"
        limits:
          memory: "2Gi"
```

```bash
kubectl apply -f classifier-inferenceservice.yaml
kubectl get inferenceservice siem-classifier
```

---

### Phase 5 — Detection App (FastAPI)

```python
# app.py — core flow
@app.post("/analyze")
async def analyze_alert(alert: AlertPayload):
    # 1. Classify
    resp = httpx.post(KSERVE_URL, json=alert.features)
    label, confidence = resp.json()["label"], resp.json()["score"]

    if label == "noise" and confidence > NOISE_THRESHOLD:
        log_to_audit(alert, label, confidence)
        return {"decision": "noise", "action": "discarded"}

    # 2. LLM enrichment for real alerts
    prompt = f"Analyze this security alert: {alert.raw_log}\nClassifier: {label} ({confidence:.2f})"
    llm_resp = ollama.chat(model="llama3", messages=[{"role": "user", "content": prompt}])

    return {
        "decision": label,
        "confidence": confidence,
        "analysis": llm_resp["message"]["content"]
    }
```

---

### Phase 6 — Monitoring & Drift Detection

**Evidently AI** runs on a schedule (e.g., every 6h) comparing reference data vs production predictions:

```python
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, ClassificationPreset

report = Report(metrics=[DataDriftPreset(), ClassificationPreset()])
report.run(reference_data=reference_df, current_data=production_df)
report.save_html("drift_report.html")

drift_score = report.as_dict()["metrics"][0]["result"]["dataset_drift"]
if drift_score > DRIFT_THRESHOLD:      # e.g., 0.15
    trigger_retraining()
```

Drift metrics pushed to **Prometheus** via `prometheus_client`:
- `siem_drift_score` (gauge)
- `siem_classifier_f1` (gauge)
- `siem_noise_reduction_rate` (gauge)

**Grafana** dashboards visualize all three over time.

---

### Phase 7 — Auto-Retrain with HITL

ZenML pipeline with conditional HITL gate:

```python
@pipeline
def retrain_pipeline():
    data        = data_ingestion_step()
    processed   = preprocessing_step(data)
    new_reward  = reward_model_retrain_step(processed)    # uses new Label Studio data
    best_params = optuna_hpo_step(processed, new_reward)
    challenger  = train_classifier_step(processed, best_params)
    approved    = hitl_approval_step(challenger)          # blocks on human approval
    if approved:
        deploy_to_kserve_step(challenger)
```

`hitl_approval_step`:
- Posts challenger metrics to Label Studio task or Slack webhook
- Analyst compares champion vs challenger
- Returns `True/False` to pipeline

---

## Resource Budget (32GB M1)

| Component | RAM |
|---|---|
| OrbStack K8s cluster | 4 GB |
| KServe + Istio | 3 GB |
| Ollama (Llama-3 8B Q4) | 5 GB |
| MLflow server | 1 GB |
| Label Studio | 1 GB |
| Prometheus + Grafana | 1 GB |
| ZenML + Optuna training | 6 GB |
| FastAPI app | 0.5 GB |
| macOS system | 8 GB |
| **Buffer** | **2.5 GB** |
| **Total** | **~32 GB** |

---

## Implementation Order

```
Week 1: Phase 0 + 1  — env setup, data prep, baseline classifier
Week 2: Phase 2 + 3  — reward model, Optuna HPO, MLflow tracking
Week 3: Phase 4 + 5  — KServe deploy, FastAPI app, Ollama integration
Week 4: Phase 6 + 7  — Evidently monitoring, Prometheus/Grafana, ZenML retrain loop
```
