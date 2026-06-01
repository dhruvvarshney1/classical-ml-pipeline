#!/usr/bin/env python3
"""
Loan Status Classification and Diagnostic Pipeline
Author: Machine Learning Framework
Date: May 2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import statsmodels.formula.api as smf
import warnings as wr

# Suppress convergence and user warnings for clean console outputs
wr.filterwarnings("ignore")

from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    roc_auc_score, 
    confusion_matrix, 
    classification_report,
    precision_recall_curve
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from statsmodels.stats.outliers_influence import variance_inflation_factor
from xgboost import XGBClassifier

# ==========================================
# 1. STANDALONE EVALUATION FUNCTION
# ==========================================
def eval_model(model_name, y_true, y_pred, y_prob=None, average='binary'):
    """
    Standardized metrics utility to format and print model performance logs.
    """
    y_pred_arr = np.asarray(y_pred)
    # Convert probability arrays to binary array representation if necessary
    if y_pred_arr.dtype.kind in 'fc' and not np.array_equal(np.unique(y_pred_arr), np.array([0, 1])):
        y_pred = (y_pred_arr >= 0.5).astype(int)
    
    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Precision": precision_score(y_true, y_pred, average=average, zero_division=0),
        "Recall": recall_score(y_true, y_pred, average=average, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred, average=average, zero_division=0)
    }
    
    if y_prob is not None:
        if len(y_prob.shape) == 2:
            metrics["ROC-AUC"] = roc_auc_score(y_true, y_prob[:, 1] if y_prob.shape[1] == 2 else y_prob, multi_class='ovr')
        else:
            metrics["ROC-AUC"] = roc_auc_score(y_true, y_prob)
            
    print(f"\n========================================")
    print(f" MODEL: {model_name.upper()}")
    print(f"========================================")
    print("---------- PERFORMANCE METRICS ----------")
    for metric_name, val in metrics.items():
        print(f"{metric_name:<12}: {val:.4f}")
        
    print("\n---------- CONFUSION MATRIX ----------")
    print(confusion_matrix(y_true, y_pred))
    
    print("\n---------- CLASSIFICATION REPORT ----------")
    print(classification_report(y_true, y_pred, zero_division=0))


def main():
    # ==========================================
    # 2. DATA PROCESSING AND SPLITTING
    # ==========================================
    print("Loading data from 'data/loan_data.csv'...")
    try:
        init_df = pd.read_csv('data/loan_data.csv')
    except FileNotFoundError:
        print("Error: 'data/loan_data.csv' not found. Please ensure the path is correct.")
        return
        
    df = init_df.copy()
    TARGET = 'loan_status'

    # Map target-aligned categorical entries to explicit binaries
    df['gender'] = df['gender'].map({'male': 0, 'female': 1})
    df['prev_default'] = df['prev_default'].map({'No': 0, 'Yes': 1})

    # One-hot encode multi-class variables smoothly
    df = pd.get_dummies(
        df,
        columns=['edu', 'home_owner', 'loan_purpose'],
        drop_first=True,
        dtype=int
    )

    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    # Uniform structured, stratified split for downstream model consistency
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Scale continuous metrics uniformly
    scale_cols = X_train_raw.select_dtypes(include=np.number).columns.tolist()
    ss = StandardScaler()

    X_train = X_train_raw.copy()
    X_test = X_test_raw.copy()
    X_train[scale_cols] = ss.fit_transform(X_train_raw[scale_cols])
    X_test[scale_cols] = ss.transform(X_test_raw[scale_cols])

    # ==========================================
    # 3. STATSMODELS BASELINE & PRUNING INTERFACE
    # ==========================================
    X_train_sm = X_train.astype(float)
    X_test_sm = X_test.astype(float)

    X_train_sm = sm.add_constant(X_train_sm)
    X_test_sm = sm.add_constant(X_test_sm)

    print("\nFitting Statsmodels Logistic Regression Model...")
    m0 = sm.Logit(y_train, X_train_sm).fit(disp=False)
    print(m0.summary())

    # Optimal alternative classification threshold configuration
    y_prob_sm = m0.predict(X_test_sm)
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob_sm)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    optimal_threshold = thresholds[np.argmax(f1_scores)]

    print(f"\n[Info] Optimal Calculated Risk-Averse Threshold: {optimal_threshold:.4f}")
    y_pred_optimal = (y_prob_sm >= optimal_threshold).astype(int)
    eval_model("Statsmodels Logit (Optimized Threshold)", y_test, y_pred_optimal, y_prob_sm)

    # ==========================================
    # 4. MULTICOLLINEARITY STRUCTURAL ANALYSIS
    # ==========================================
    print("\nCalculating Variance Inflation Factors (VIF)...")
    vif_data = pd.DataFrame()
    vif_data["Feature"] = X_train_sm.columns
    vif_data["VIF"] = [variance_inflation_factor(X_train_sm.values, i) for i in range(len(X_train_sm.columns))]

    vif_data = vif_data[vif_data["Feature"] != "const"]
    vif_data = vif_data.sort_values(by="VIF", ascending=False).reset_index(drop=True)
    print(vif_data)

    # ==========================================
    # 5. ORTHOGONAL PROJECTION PIPELINE (PCA)
    # ==========================================
    print("\nExecuting PCA Pipeline (Retaining 95% Cumulative Variance)...")
    pca_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('pca', PCA(n_components=0.95, random_state=42)),
        ('classifier', LogisticRegression(class_weight='balanced', random_state=42, max_iter=1000))
    ])

    pca_pipeline.fit(X_train_raw, y_train)
    pca_step = pca_pipeline.named_steps['pca']
    print(f"Number of primary components selected: {pca_step.n_components_}")
    print(f"Total components cumulative variance explained: {np.sum(pca_step.explained_variance_ratio_):.4f}")

    eval_model("PCA + Balanced Logistic Regression", y_test, 
               pca_pipeline.predict(X_test_raw), pca_pipeline.predict_proba(X_test_raw))

    # ==========================================
    # 6. CLASSICAL & DISTANCE-BASED MODELS
    # ==========================================
    log_reg = LogisticRegression(max_iter=1000, random_state=42)
    log_reg.fit(X_train, y_train)
    eval_model("Scikit-Learn Vanilla Logistic Regression", y_test, log_reg.predict(X_test), log_reg.predict_proba(X_test))

    nb = GaussianNB()
    nb.fit(X_train, y_train)
    eval_model("Naive Bayes (Gaussian)", y_test, nb.predict(X_test), nb.predict_proba(X_test))

    lda = LinearDiscriminantAnalysis()
    lda.fit(X_train, y_train)
    eval_model("Linear Discriminant Analysis", y_test, lda.predict(X_test), lda.predict_proba(X_test))

    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train, y_train)
    eval_model("k-Nearest Neighbors (k=5)", y_test, knn.predict(X_test), knn.predict_proba(X_test))

    # ==========================================
    # 7. TREE-BASED ENSEMBLES & ADVANCED BOOSTERS
    # ==========================================
    dt_classifier = DecisionTreeClassifier(max_depth=4, random_state=6767)
    dt_classifier.fit(X_train, y_train)
    eval_model("Decision Tree (Max Depth = 4)", y_test, dt_classifier.predict(X_test), dt_classifier.predict_proba(X_test))

    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_classifier.fit(X_train, y_train)
    eval_model("Random Forest Ensemble (n=100)", y_test, rf_classifier.predict(X_test), rf_classifier.predict_proba(X_test))

    print("\nInitializing Native GPU-Accelerated XGBoost Engine...")
    xgb_gpu = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        device='cuda',          # Direct routing optimization for CUDA hardware targets
        random_state=6767,
        eval_metric='logloss'
    )
    xgb_gpu.fit(X_train, y_train)
    eval_model("XGBoost (CUDA Native)", y_test, xgb_gpu.predict(X_test), xgb_gpu.predict_proba(X_test))


if __name__ == "__main__":
    main()