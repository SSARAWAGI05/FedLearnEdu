
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report

from xgboost import XGBClassifier
import matplotlib.pyplot as plt

assessments = pd.read_csv("/Volumes/SARAWAGI/College/MINOR PROJECT/CODE/OULAD Learning Analytics Dataset/assessments.csv")
courses = pd.read_csv("/Volumes/SARAWAGI/College/MINOR PROJECT/CODE/OULAD Learning Analytics Dataset/courses.csv")
studentAssessment = pd.read_csv("/Volumes/SARAWAGI/College/MINOR PROJECT/CODE/OULAD Learning Analytics Dataset/studentAssessment.csv")
studentInfo = pd.read_csv("/Volumes/SARAWAGI/College/MINOR PROJECT/CODE/OULAD Learning Analytics Dataset/studentInfo.csv")
studentVle = pd.read_csv("/Volumes/SARAWAGI/College/MINOR PROJECT/CODE/OULAD Learning Analytics Dataset/studentVle.csv")
vle = pd.read_csv("/Volumes/SARAWAGI/College/MINOR PROJECT/CODE/OULAD Learning Analytics Dataset/vle.csv")

studentInfo["risk_label"] = studentInfo["final_result"].apply(
    lambda x: 1 if x in ["Fail","Withdrawn"] else 0
)

studentAssessment = studentAssessment.merge(
    assessments,
    on="id_assessment",
    how="left"
)

studentAssessment = studentAssessment[studentAssessment["is_banked"] == 0]

assessment_features = studentAssessment.groupby("id_student").agg(
    avg_score=("score","mean"),
    total_assessments=("id_assessment","count")
).reset_index()

studentAssessment["late_submission"] = (
    studentAssessment["date_submitted"] -
    studentAssessment["date"]
)

studentAssessment["late_submission"] = studentAssessment["late_submission"].clip(lower=0)

late_features = studentAssessment.groupby("id_student").agg(
    avg_delay=("late_submission","mean")
).reset_index()

assessment_features = assessment_features.merge(
    late_features,
    on="id_student",
    how="left"
)

studentVle = studentVle.merge(
    vle[["id_site","activity_type"]],
    on="id_site",
    how="left"
)

engagement = studentVle.groupby("id_student").agg(
    total_clicks=("sum_click","sum"),
    active_days=("date","nunique")
).reset_index()

resource_usage = pd.crosstab(
    studentVle["id_student"],
    studentVle["activity_type"]
).reset_index()

engagement = engagement.merge(
    resource_usage,
    on="id_student",
    how="left"
)

studentInfo = studentInfo.merge(
    courses,
    on=["code_module","code_presentation"],
    how="left"
)

dataset = studentInfo.merge(
    assessment_features,
    on="id_student",
    how="left"
)

dataset = dataset.merge(
    engagement,
    on="id_student",
    how="left"
)

dataset.fillna(0, inplace=True)

dataset["engagement_ratio"] = (
    dataset["active_days"] /
    dataset["module_presentation_length"]
)

dataset["engagement_ratio"] = dataset["engagement_ratio"].clip(upper=1)

dataset["age_band"] = dataset["age_band"].map({
    "0-35":0,
    "35-55":1,
    "55<=":2
})

dataset["disability"] = dataset["disability"].map({
    "N":0,
    "Y":1
})

dataset = pd.get_dummies(
    dataset,
    columns=["gender","region","highest_education","imd_band"],
    drop_first=True
)

dataset_for_fl = dataset.copy()

dataset = pd.get_dummies(
    dataset,
    columns=["code_module","code_presentation"],
    drop_first=True
)

dataset.drop(columns=["final_result","id_student"], inplace=True)

bool_cols = dataset.select_dtypes(include=["bool"]).columns
dataset[bool_cols] = dataset[bool_cols].astype(int)

X = dataset.drop(columns=["risk_label"])
y = dataset["risk_label"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

log_model.fit(X_train_scaled, y_train)

y_pred = log_model.predict(X_test_scaled)
y_prob = log_model.predict_proba(X_test_scaled)[:,1]

print("=== Logistic Regression ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall:", recall_score(y_test, y_pred))
print("F1:", f1_score(y_test, y_pred))
print("ROC AUC:", roc_auc_score(y_test, y_prob))

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

tn, fp, fn, tp = cm.ravel()

print(f"True Negatives (TN): {tn}")
print(f"False Positives (FP): {fp}")
print(f"False Negatives (FN): {fn}")
print(f"True Positives (TP): {tp}")

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Class 0", "Class 1"]
)

disp.plot(values_format='d')
plt.title("Logistic Regression Confusion Matrix")
plt.show()

xgb_model = XGBClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    objective='binary:logistic',
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1
)

xgb_model.fit(X_train, y_train)

y_pred = xgb_model.predict(X_test)
y_prob = xgb_model.predict_proba(X_test)[:,1]

print("\n=== XGBoost ===")
print("Accuracy:", accuracy_score(y_test,y_pred))
print("Precision:", precision_score(y_test,y_pred))
print("Recall:", recall_score(y_test,y_pred))
print("F1:", f1_score(y_test,y_pred))
print("ROC AUC:", roc_auc_score(y_test,y_prob))

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot()

plt.title("XGBoost Confusion Matrix")
plt.show()

importance = xgb_model.feature_importances_
feat_imp = pd.Series(importance,index=X_train.columns)

feat_imp.sort_values(ascending=False).head(15).plot(kind='barh')
plt.title("Top Important Features")
plt.show()

#Preparing FL Dataset

fl_dataset = dataset_for_fl.copy()

fl_dataset = fl_dataset.drop(columns=["final_result"])

#Split clients by module

clients = {}

for module in fl_dataset["code_module"].unique():
    client_data = fl_dataset[fl_dataset["code_module"] == module].copy()
    clients[module] = client_data

# Check sizes
for name, data in clients.items():
    print(name, data.shape)

fl_encoded = dataset_for_fl.copy()

fl_encoded = pd.get_dummies(
    fl_encoded,
    columns=["code_presentation"],
    drop_first=True
)

if "final_result" in fl_encoded.columns:
    fl_encoded = fl_encoded.drop(columns=["final_result"])

if "id_student" in fl_encoded.columns:
    fl_encoded = fl_encoded.drop(columns=["id_student"])

if fl_encoded["age_band"].dtype == "object":

    fl_encoded["age_band"] = fl_encoded["age_band"].map({
        "0-35":0,
        "35-55":1,
        "55<=":2
    })

if fl_encoded["disability"].dtype == "object":

    fl_encoded["disability"] = fl_encoded["disability"].map({
        "N":0,
        "Y":1
    })

fl_encoded.fillna(0,inplace=True)

print("FL Dataset Ready:", fl_encoded.shape)

fl_encoded.columns

clients = {}

for module in fl_encoded["code_module"].unique():

    client_data = fl_encoded[
        fl_encoded["code_module"] == module
    ].copy()

    clients[module] = client_data


# Verify
for name, data in clients.items():
    print(name, data.shape)

from sklearn.model_selection import train_test_split


X_fl = fl_encoded.drop(
    columns=["risk_label","code_module"]
)

y_fl = fl_encoded["risk_label"]


X_train_fl, X_test_fl, y_train_fl, y_test_fl = train_test_split(

    X_fl,
    y_fl,

    test_size=0.2,

    stratify=y_fl,

    random_state=42
)

print(X_train_fl.shape)
print(X_test_fl.shape)

from sklearn.utils.class_weight import compute_class_weight

classes = np.array([0,1])

weights = compute_class_weight(

    class_weight="balanced",

    classes=classes,

    y=y_train_fl

)

class_weights = {

    0: weights[0],

    1: weights[1]

}

print(class_weights)

# ==========================
# MULTIPLE RUN SETTINGS
# ==========================

seeds = [1,5,42,99,123]

baseline_results = []
fixed_dp_results = []
adaptive_dp_results = []

# ===============================
# GLOBAL MODEL
# ===============================

from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight


# Scaling
scaler_fl = StandardScaler()

X_train_fl_scaled = scaler_fl.fit_transform(X_train_fl)
X_test_fl_scaled = scaler_fl.transform(X_test_fl)


# Compute class weights
classes = np.array([0,1])

weights = compute_class_weight(

    class_weight="balanced",

    classes=classes,

    y=y_train_fl

)

class_weights = {

    0: weights[0],

    1: weights[1]

}


# Global Model
global_model = SGDClassifier(

    loss="log_loss",

    class_weight=class_weights,

    alpha=0.0005,          # reduced regularization

    learning_rate="constant",

    eta0=0.001,            # slightly larger LR

    max_iter=1,

    random_state=42
)


# Initialize
# Initialize using a dummy row to prevent data leakage from the centralized dataset
dummy_X = np.zeros((1, X_train_fl_scaled.shape[1]))
dummy_y = np.array([0])

global_model.partial_fit(
    dummy_X,
    dummy_y,
    classes=classes
)

# Zero out the weights so the server starts with no prior knowledge
global_model.coef_ = np.zeros((1, X_train_fl_scaled.shape[1]))
global_model.intercept_ = np.zeros(1)

import numpy as np


def get_weights(model):

    return model.coef_.copy(), model.intercept_.copy()



def set_weights(model,coef,intercept):

    model.coef_ = coef

    model.intercept_ = intercept

# ===============================
# FEDAVG TRAINING (FINAL VERSION)
# ===============================

from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.linear_model import SGDClassifier


num_rounds = 20

# --- STABILITY METRIC TRACKERS ---
history_acc = []
history_auc = []
history_weight_norm = []
history_flip_rate = []
history_prob_drift = []

prev_preds = None
prev_probs = None


def run_baseline_fl(seed):

    np.random.seed(seed)

    global_model = SGDClassifier(
        loss="log_loss",
        class_weight=class_weights,
        alpha=0.0005,
        learning_rate="constant",
        eta0=0.001,
        max_iter=1,
        random_state=seed
    )

    dummy_X = np.zeros((1, X_train_fl_scaled.shape[1]))
    dummy_y = np.array([0])

    global_model.partial_fit(dummy_X,dummy_y,classes=classes)

    global_model.coef_ = np.zeros_like(global_model.coef_)
    global_model.intercept_ = np.zeros_like(global_model.intercept_)

    prev_preds=None
    prev_probs=None

    flip_rates=[]
    aucs=[]

    num_rounds=20

    for round_num in range(num_rounds):

        local_coefs=[]
        local_intercepts=[]
        client_sizes=[]

        for _,client_data in clients.items():

            X_client=scaler_fl.transform(
                client_data.drop(columns=["risk_label","code_module"])
            )

            y_client=client_data["risk_label"]

            local_model = SGDClassifier(

                loss="log_loss",
                class_weight=class_weights,
                alpha=0.0005,
                learning_rate="constant",
                eta0=0.001,
                max_iter=1,
                random_state=seed
            )

            local_model.coef_=global_model.coef_.copy()
            local_model.intercept_=global_model.intercept_.copy()

            local_model.partial_fit(X_client,y_client,classes=classes)

            local_coefs.append(local_model.coef_)
            local_intercepts.append(local_model.intercept_)
            client_sizes.append(len(client_data))

        total_samples=sum(client_sizes)

        new_coef=sum(

            coef*(size/total_samples)

            for coef,size in zip(local_coefs,client_sizes)
        )

        new_intercept=sum(

            intercept*(size/total_samples)

            for intercept,size in zip(local_intercepts,client_sizes)
        )

        global_model.coef_=np.clip(new_coef,-10,10)
        global_model.intercept_=new_intercept

        y_pred=global_model.predict(X_test_fl_scaled)
        y_prob=global_model.predict_proba(X_test_fl_scaled)[:,1]

        auc=roc_auc_score(y_test_fl,y_prob)
        aucs.append(auc)

        if prev_preds is not None:

            flip_rate=np.mean(y_pred!=prev_preds)*100
            flip_rates.append(flip_rate)

        prev_preds=y_pred.copy()
        prev_probs=y_prob.copy()

    return np.mean(aucs[-5:]),np.mean(flip_rates)

    print("\nRunning Multiple Baseline FL Experiments")

for seed in seeds:

    print("Seed:",seed)

    auc,flip=run_baseline_fl(seed)

    baseline_results.append([auc,flip])

baseline_results=np.array(baseline_results)

print("\nBaseline FL Results")

print(
"ROC AUC Mean ± Std:",
baseline_results[:,0].mean(),
"+-",
baseline_results[:,0].std()
)

print(
"Flip Rate Mean ± Std:",
baseline_results[:,1].mean(),
"+-",
baseline_results[:,1].std()
)


import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

# ==========================================
#    FEDERATED LEARNING WITH FIXED DP
# ==========================================

def run_fixed_dp(seed):

    np.random.seed(seed)

    global_model_dp = SGDClassifier(
        loss="log_loss",
        class_weight=class_weights,
        alpha=0.0005,
        learning_rate="constant",
        eta0=0.001,
        max_iter=1,
        random_state=seed
    )

    dummy_X = np.zeros((1, X_train_fl_scaled.shape[1]))
    dummy_y = np.array([0])

    global_model_dp.partial_fit(dummy_X, dummy_y, classes=classes)

    global_model_dp.coef_ = np.zeros_like(global_model_dp.coef_)
    global_model_dp.intercept_ = np.zeros_like(global_model_dp.intercept_)

    prev_preds = None
    flip_rates = []
    aucs = []

    num_rounds = 20
    C = 1.0
    noise_multiplier = 1.3  # your chosen fixed noise

    for round_num in range(num_rounds):

        clipped_coef_updates = []
        clipped_intercept_updates = []
        client_sizes = []

        global_coef = global_model_dp.coef_.copy()
        global_intercept = global_model_dp.intercept_.copy()

        for _, client_data in clients.items():

            X_client = scaler_fl.transform(
                client_data.drop(columns=["risk_label","code_module"])
            )

            y_client = client_data["risk_label"]

            local_model = SGDClassifier(
                loss="log_loss",
                class_weight=class_weights,
                alpha=0.0005,
                learning_rate="constant",
                eta0=0.001,
                max_iter=1,
                random_state=seed
            )

            local_model.coef_ = global_coef.copy()
            local_model.intercept_ = global_intercept.copy()

            local_model.partial_fit(X_client, y_client, classes=classes)

            delta_coef = local_model.coef_ - global_coef
            delta_intercept = local_model.intercept_ - global_intercept

            update_norm = np.sqrt(np.sum(delta_coef**2) + np.sum(delta_intercept**2))
            clip_factor = max(1.0, update_norm / C)

            clipped_delta_coef = delta_coef / clip_factor
            clipped_delta_intercept = delta_intercept / clip_factor

            clipped_coef_updates.append(clipped_delta_coef)
            clipped_intercept_updates.append(clipped_delta_intercept)
            client_sizes.append(len(client_data))

        total_samples = sum(client_sizes)
        num_clients = len(clients)

        avg_delta_coef = sum(
            c*(size/total_samples)
            for c,size in zip(clipped_coef_updates,client_sizes)
        )

        avg_delta_intercept = sum(
            i*(size/total_samples)
            for i,size in zip(clipped_intercept_updates,client_sizes)
        )

        sigma = (C * noise_multiplier) / num_clients

        noise_coef = np.random.normal(0, sigma, size=avg_delta_coef.shape)
        noise_intercept = np.random.normal(0, sigma, size=avg_delta_intercept.shape)

        new_coef = global_coef + avg_delta_coef + noise_coef
        new_intercept = global_intercept + avg_delta_intercept + noise_intercept

        global_model_dp.coef_ = new_coef
        global_model_dp.intercept_ = new_intercept

        y_pred = global_model_dp.predict(X_test_fl_scaled)
        y_prob = global_model_dp.predict_proba(X_test_fl_scaled)[:,1]

        auc = roc_auc_score(y_test_fl,y_prob)
        aucs.append(auc)

        if prev_preds is not None:
            flip_rate = np.mean(y_pred != prev_preds)*100
            flip_rates.append(flip_rate)

        prev_preds = y_pred.copy()

    return np.mean(aucs[-5:]), np.mean(flip_rates)

print("\nRunning Multiple Fixed DP Experiments")

fixed_dp_results = []

for seed in seeds:

    print("Seed:",seed)

    auc,flip = run_fixed_dp(seed)

    fixed_dp_results.append([auc,flip])

fixed_dp_results = np.array(fixed_dp_results)

print("\nFixed DP Results")

print(
"ROC AUC Mean ± Std:",
fixed_dp_results[:,0].mean(),
"+-",
fixed_dp_results[:,0].std()
)

print(
"Flip Rate Mean ± Std:",
fixed_dp_results[:,1].mean(),
"+-",
fixed_dp_results[:,1].std()
)

# --- RDP privacy accountant (needed before budget-matching) ---
import numpy as np

def calculate_privacy_budget(noise_multipliers, delta=1e-3, alphas=range(2, 512)):
    """
    Calculates the Privacy Budget (Epsilon) using Rényi DP (Gaussian mechanism).
    `noise_multipliers` should be the per-round noise multipliers (σ values used in your training).
    """
    best_epsilon = float('inf')

    for alpha in alphas:
        # RDP cost for Gaussian Mechanism: alpha / (2 * sigma^2)
        rdp_sum = sum((alpha) / (2.0 * (z ** 2)) for z in noise_multipliers)
        # convert RDP -> (epsilon, delta)
        try:
            epsilon = rdp_sum + np.log(1.0 / delta) / (alpha - 1)
            if epsilon < best_epsilon:
                best_epsilon = epsilon
        except Exception:
            continue

    return best_epsilon

# =====================================
# SIMPLE ADAPTIVE NOISE SCHEDULE
# =====================================

num_rounds = 20

adaptive_noise_schedule = []

for r in range(num_rounds):

    if r < 6:          # Early learning
        sigma = 0.9

    elif r < 15:       # Convergence
        sigma = 1.3

    else:              # Slight privacy increase
        sigma = 1.4

    adaptive_noise_schedule.append(sigma)

print("Adaptive Noise Schedule:", adaptive_noise_schedule)

import numpy as np
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, roc_auc_score

# ==========================================
# FEDERATED LEARNING WITH ADAPTIVE DP
# ==========================================

def run_adaptive_dp(seed):

    np.random.seed(seed)

    global_model_adp = SGDClassifier(
        loss="log_loss",
        class_weight=class_weights,
        alpha=0.0005,
        learning_rate="constant",
        eta0=0.001,
        max_iter=1,
        random_state=seed
    )

    dummy_X = np.zeros((1, X_train_fl_scaled.shape[1]))
    dummy_y = np.array([0])

    global_model_adp.partial_fit(dummy_X, dummy_y, classes=classes)

    global_model_adp.coef_ = np.zeros_like(global_model_adp.coef_)
    global_model_adp.intercept_ = np.zeros_like(global_model_adp.intercept_)

    prev_preds = None
    flip_rates = []
    aucs = []

    num_rounds = 20
    C = 1.0

    # IMPORTANT: reuse your matched adaptive schedule
    noise_schedule = adaptive_noise_schedule

    for round_num in range(num_rounds):

        current_noise_multiplier = noise_schedule[round_num]

        clipped_coef_updates = []
        clipped_intercept_updates = []
        client_sizes = []

        global_coef = global_model_adp.coef_.copy()
        global_intercept = global_model_adp.intercept_.copy()

        for _, client_data in clients.items():

            X_client = scaler_fl.transform(
                client_data.drop(columns=["risk_label","code_module"])
            )

            y_client = client_data["risk_label"]

            local_model = SGDClassifier(
                loss="log_loss",
                class_weight=class_weights,
                alpha=0.0005,
                learning_rate="constant",
                eta0=0.001,
                max_iter=1,
                random_state=seed
            )

            local_model.coef_ = global_coef.copy()
            local_model.intercept_ = global_intercept.copy()

            local_model.partial_fit(X_client, y_client, classes=classes)

            delta_coef = local_model.coef_ - global_coef
            delta_intercept = local_model.intercept_ - global_intercept

            update_norm = np.sqrt(np.sum(delta_coef**2) + np.sum(delta_intercept**2))
            clip_factor = max(1.0, update_norm / C)

            clipped_delta_coef = delta_coef / clip_factor
            clipped_delta_intercept = delta_intercept / clip_factor

            clipped_coef_updates.append(clipped_delta_coef)
            clipped_intercept_updates.append(clipped_delta_intercept)
            client_sizes.append(len(client_data))

        total_samples = sum(client_sizes)
        num_clients = len(clients)

        avg_delta_coef = sum(
            c*(size/total_samples)
            for c,size in zip(clipped_coef_updates,client_sizes)
        )

        avg_delta_intercept = sum(
            i*(size/total_samples)
            for i,size in zip(clipped_intercept_updates,client_sizes)
        )

        sigma = (C * current_noise_multiplier) / num_clients

        noise_coef = np.random.normal(0, sigma, size=avg_delta_coef.shape)
        noise_intercept = np.random.normal(0, sigma, size=avg_delta_intercept.shape)

        new_coef = global_coef + avg_delta_coef + noise_coef
        new_intercept = global_intercept + avg_delta_intercept + noise_intercept

        global_model_adp.coef_ = new_coef
        global_model_adp.intercept_ = new_intercept

        y_pred = global_model_adp.predict(X_test_fl_scaled)
        y_prob = global_model_adp.predict_proba(X_test_fl_scaled)[:,1]

        auc = roc_auc_score(y_test_fl,y_prob)
        aucs.append(auc)

        if prev_preds is not None:
            flip_rate = np.mean(y_pred != prev_preds)*100
            flip_rates.append(flip_rate)

        prev_preds = y_pred.copy()

    return np.mean(aucs[-5:]), np.mean(flip_rates)

print("\nRunning Multiple Adaptive DP Experiments")

adaptive_dp_results = []

for seed in seeds:

    print("Seed:",seed)

    auc,flip = run_adaptive_dp(seed)

    adaptive_dp_results.append([auc,flip])

adaptive_dp_results = np.array(adaptive_dp_results)

print("\nAdaptive DP Results")

print(
"ROC AUC Mean ± Std:",
adaptive_dp_results[:,0].mean(),
"+-",
adaptive_dp_results[:,0].std()
)

print(
"Flip Rate Mean ± Std:",
adaptive_dp_results[:,1].mean(),
"+-",
adaptive_dp_results[:,1].std()
)

import matplotlib.pyplot as plt

# Define the x-axis for rounds
rounds = range(1, num_rounds + 1)
rounds_stability = range(2, num_rounds + 1)

# Create a 2x2 dashboard
fig, axs = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Federated Learning Privacy Mechanisms: Performance vs. Stability", fontsize=18, fontweight='bold')

# --- PLOT 1: ROC AUC ---
axs[0, 0].plot(rounds, history_auc, label='Baseline FL (No DP)', marker='o', color='blue', linewidth=2)
axs[0, 0].set_title("Model Performance (ROC AUC)", fontsize=14)
axs[0, 0].set_xlabel("Communication Round")
axs[0, 0].set_ylabel("ROC AUC Score")
axs[0, 0].set_xticks(range(0, num_rounds + 1, 10))
axs[0, 0].grid(True, linestyle=':', alpha=0.7)
axs[0, 0].legend()

# --- PLOT 2: PREDICTION FLIP RATE ---
axs[0, 1].plot(rounds_stability, history_flip_rate[1:], label='Baseline FL', marker='o', color='blue', linewidth=2)
axs[0, 1].plot(rounds_stability, dp_history_flip_rate[1:], label='Fixed DP', marker='s', color='red', linestyle='--', alpha=0.7)
axs[0, 1].plot(rounds_stability, adp_history_flip_rate[1:], label='Adaptive DP', marker='^', color='green', linewidth=2)
axs[0, 1].set_title("Prediction Instability (Flip Rate)", fontsize=14)
axs[0, 1].set_xlabel("Communication Round")
axs[0, 1].set_ylabel("Percentage of Flipped Predictions (%)")
axs[0, 1].set_xticks(range(0, num_rounds + 1, 10))
axs[0, 1].grid(True, linestyle=':', alpha=0.7)
axs[0, 1].legend()

# --- PLOT 3: PROBABILITY DRIFT ---
axs[1, 0].plot(rounds_stability, history_prob_drift[1:], label='Baseline FL', marker='o', color='blue', linewidth=2)
axs[1, 0].plot(rounds_stability, dp_history_prob_drift[1:], label='Fixed DP', marker='s', color='red', linestyle='--', alpha=0.7)
axs[1, 0].plot(rounds_stability, adp_history_prob_drift[1:], label='Adaptive DP', marker='^', color='green', linewidth=2)
axs[1, 0].set_title("Confidence Thrashing (Probability Drift)", fontsize=14)
axs[1, 0].set_xlabel("Communication Round")
axs[1, 0].set_ylabel("Mean Absolute Drift")
axs[1, 0].set_xticks(range(0, num_rounds + 1, 10))
axs[1, 0].grid(True, linestyle=':', alpha=0.7)
axs[1, 0].legend()

# --- PLOT 4: WEIGHT NORM ---
axs[1, 1].plot(rounds, history_weight_norm, label='Baseline FL', marker='o', color='blue', linewidth=2)
axs[1, 1].plot(rounds, dp_history_weight_norm, label='Fixed DP', marker='s', color='red', linestyle='--', alpha=0.7)
axs[1, 1].plot(rounds, adp_history_weight_norm, label='Adaptive DP', marker='^', color='green', linewidth=2)
axs[1, 1].set_title("Global Model Weight Norm", fontsize=14)
axs[1, 1].set_xlabel("Communication Round")
axs[1, 1].set_ylabel("L2 Norm")
axs[1, 1].set_xticks(range(0, num_rounds + 1, 10))
axs[1, 1].grid(True, linestyle=':', alpha=0.7)
axs[1, 1].legend()

# Create a text box at the very bottom of the dashboard
props = dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8, edgecolor='gray')
fig.text(0.5, 0.02, textstr, fontsize=12, ha='center', va='bottom', bbox=props, fontweight='bold')

# Ensure tight_layout leaves room for the text box at the bottom
plt.tight_layout(rect=[0, 0.08, 1, 0.95])
plt.show()

import matplotlib.pyplot as plt

# Define the x-axis for rounds
rounds = range(1, num_rounds + 1)
rounds_stability = range(2, num_rounds + 1)

# Create a 2x2 dashboard
fig, axs = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle("Federated Learning Privacy Mechanisms: Performance vs. Stability", fontsize=18, fontweight='bold')

# --- PLOT 1: ROC AUC ---
axs[0, 0].plot(rounds, history_auc, label='Baseline FL (No DP)', marker='o', color='blue', linewidth=2)
axs[0, 0].plot(rounds, dp_history_auc, label='Fixed DP (Noise=0.5)', marker='s', color='red', linestyle='--', alpha=0.7)
axs[0, 0].plot(rounds, adp_history_auc, label=f'Adaptive DP (budget-matched)', marker='^', color='green', linewidth=2)
axs[0, 0].set_title("Model Performance (ROC AUC)", fontsize=14)
axs[0, 0].set_xlabel("Communication Round")
axs[0, 0].set_ylabel("ROC AUC Score")
axs[0, 0].set_xticks(rounds)
axs[0, 0].grid(True, linestyle=':', alpha=0.7)
axs[0, 0].legend()

# --- PLOT 2: PREDICTION FLIP RATE ---
axs[0, 1].plot(rounds_stability, history_flip_rate[1:], label='Baseline FL', marker='o', color='blue', linewidth=2)
axs[0, 1].plot(rounds_stability, dp_history_flip_rate[1:], label='Fixed DP', marker='s', color='red', linestyle='--', alpha=0.7)
axs[0, 1].plot(rounds_stability, adp_history_flip_rate[1:], label='Adaptive DP', marker='^', color='green', linewidth=2)
axs[0, 1].set_title("Prediction Instability (Flip Rate)", fontsize=14)
axs[0, 1].set_xlabel("Communication Round")
axs[0, 1].set_ylabel("Percentage of Flipped Predictions (%)")
axs[0, 1].set_xticks(rounds)
axs[0, 1].grid(True, linestyle=':', alpha=0.7)
axs[0, 1].legend()

# --- PLOT 3: PROBABILITY DRIFT ---
axs[1, 0].plot(rounds_stability, history_prob_drift[1:], label='Baseline FL', marker='o', color='blue', linewidth=2)
axs[1, 0].plot(rounds_stability, dp_history_prob_drift[1:], label='Fixed DP', marker='s', color='red', linestyle='--', alpha=0.7)
axs[1, 0].plot(rounds_stability, adp_history_prob_drift[1:], label='Adaptive DP', marker='^', color='green', linewidth=2)
axs[1, 0].set_title("Confidence Thrashing (Probability Drift)", fontsize=14)
axs[1, 0].set_xlabel("Communication Round")
axs[1, 0].set_ylabel("Mean Absolute Drift")
axs[1, 0].set_xticks(rounds)
axs[1, 0].grid(True, linestyle=':', alpha=0.7)
axs[1, 0].legend()

# --- PLOT 4: WEIGHT NORM ---
axs[1, 1].plot(rounds, history_weight_norm, label='Baseline FL', marker='o', color='blue', linewidth=2)
axs[1, 1].plot(rounds, dp_history_weight_norm, label='Fixed DP', marker='s', color='red', linestyle='--', alpha=0.7)
axs[1, 1].plot(rounds, adp_history_weight_norm, label='Adaptive DP', marker='^', color='green', linewidth=2)
axs[1, 1].set_title("Global Model Weight Norm", fontsize=14)
axs[1, 1].set_xlabel("Communication Round")
axs[1, 1].set_ylabel("L2 Norm")
axs[1, 1].set_xticks(rounds)
axs[1, 1].grid(True, linestyle=':', alpha=0.7)
axs[1, 1].legend()
# --- ADDING PRIVACY BUDGET ANNOTATION ---
# --- ADDING PRIVACY BUDGET ANNOTATION ---
textstr = (f"Formal Privacy Accounting ($\\delta=10^{{-3}}$):\n"
           f"Fixed DP $\\epsilon$ = {fixed_epsilon:.4f}\n"
           f"Adaptive DP $\\epsilon$ = {adaptive_epsilon:.4f}")

# Create a text box at the very bottom of the dashboard
props = dict(boxstyle='round', facecolor='#f0f0f0', alpha=0.8, edgecolor='gray')
fig.text(0.5, 0.02, textstr, fontsize=12, ha='center', va='bottom', bbox=props, fontweight='bold')

# Ensure tight_layout leaves room for the text box at the bottom
plt.tight_layout(rect=[0, 0.08, 1, 0.95])
plt.show()

