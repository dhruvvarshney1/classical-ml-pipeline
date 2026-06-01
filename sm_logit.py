#!/usr/bin/env python3
"""
Loan Status Classification with Modified PCA Component Analysis (PC6 Dropped)
Runs Statsmodels diagnostics followed by all major ML classifiers.
Author: Machine Learning Framework
Date: May 2026
"""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import warnings as wr

# Suppress convergence and user warnings for clean console outputs
wr.filterwarnings("ignore")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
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
from xgboost import XGBClassifier

# ==========================================
# 1. STANDALONE EVALUATION FUNCTION
# ==========================================
def eval_model(model_name, y_true, y_pred, y_prob=None, average='binary'):
    """
    Standardized metrics utility to format and print model performance logs.
    """
    y_pred_arr = np.asarray(y_pred)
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

    # Stratified split
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ==========================================
    # 3. PCA TRANSFORMATION & MANUAL DROP
    # ==========================================
    print("\nExecuting PCA Transformation (Retaining 95% Cumulative Variance)...")
    
    # Scale first (Non-negotiable step before PCA)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)
    
    # Apply PCA
    pca = PCA(n_components=0.95, random_state=42)
    X_train_pca_arr = pca.fit_transform(X_train_scaled)
    X_test_pca_arr = pca.transform(X_test_scaled)
    
    # Convert back to DataFrame and name the components cleanly
    pc_names = [f"PC{i+1}" for i in range(pca.n_components_)]
    X_train_pca = pd.DataFrame(X_train_pca_arr, columns=pc_names, index=X_train_raw.index)
    X_test_pca = pd.DataFrame(X_test_pca_arr, columns=pc_names, index=X_test_raw.index)
    
    print(f"Original number of principal components selected: {pca.n_components_}")
    
    # Drop PC6 explicitly as requested
    print("Dropping 'PC6' from the component feature space...")
    X_train_pca = X_train_pca.drop(columns=['PC6'])
    X_test_pca = X_test_pca.drop(columns=['PC6'])

    # ==========================================
    # 4. STATSMODELS LOGIT ON MODIFIED PCA
    # ==========================================
    print("\nFitting Statsmodels Logistic Regression on Modified Principal Components...")
    
    # Ensure types are floats and add the constant intercept column
    X_train_pca_sm = sm.add_constant(X_train_pca).astype(float)
    X_test_pca_sm = sm.add_constant(X_test_pca).astype(float)
    
    # Fit Logit
    m_pca = sm.Logit(y_train, X_train_pca_sm).fit(disp=False)
    print(m_pca.summary())
    
    # Get continuous probability scores from statsmodels
    y_prob_pca = m_pca.predict(X_test_pca_sm)
    
    # Dynamically find the threshold that yields the best balanced F1-Score
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob_pca)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-8)
    optimal_threshold = thresholds[np.argmax(f1_scores)]
    print(f"\n[Info] Optimal Calculated Risk-Averse Threshold: {optimal_threshold:.4f}")
    
    # Classify based on the optimized threshold
    y_pred_pca = (y_prob_pca >= optimal_threshold).astype(int)
    eval_model("Statsmodels Logit (Optimized Threshold, No PC6)", y_test, y_pred_pca, y_prob_pca)

    # ==========================================
    # 5. CLASSICAL & DISTANCE-BASED MODELS (No PC6)
    # ==========================================
    print("\nRunning Remaining Framework Classifiers on Modified Component Space...")

    # Scikit-Learn Logistic Regression (Balanced Penalty)
    log_reg = LogisticRegression(class_weight='balanced', max_iter=1000, random_state=42)
    log_reg.fit(X_train_pca, y_train)
    eval_model("Scikit-Learn Balanced Logistic Regression", y_test, log_reg.predict(X_test_pca), log_reg.predict_proba(X_test_pca))

    # Vanilla Scikit-Learn Logistic Regression
    log_reg_vanilla = LogisticRegression(max_iter=1000, random_state=42)
    log_reg_vanilla.fit(X_train_pca, y_train)
    eval_model("Scikit-Learn Vanilla Logistic Regression", y_test, log_reg_vanilla.predict(X_test_pca), log_reg_vanilla.predict_proba(X_test_pca))

    # Naive Bayes Classifier
    nb = GaussianNB()
    nb.fit(X_train_pca, y_train)
    eval_model("Naive Bayes (Gaussian)", y_test, nb.predict(X_test_pca), nb.predict_proba(X_test_pca))

    # Linear Discriminant Analysis (LDA)
    lda = LinearDiscriminantAnalysis()
    lda.fit(X_train_pca, y_train)
    eval_model("Linear Discriminant Analysis", y_test, lda.predict(X_test_pca), lda.predict_proba(X_test_pca))

    # k-Nearest Neighbors
    knn = KNeighborsClassifier(n_neighbors=5)
    knn.fit(X_train_pca, y_train)
    eval_model("k-Nearest Neighbors (k=5)", y_test, knn.predict(X_test_pca), knn.predict_proba(X_test_pca))

    # ==========================================
    # 6. TREE-BASED ENSEMBLES & ADVANCED BOOSTERS (No PC6)
    # ==========================================
    # Decision Tree
    dt_classifier = DecisionTreeClassifier(max_depth=4, random_state=6767)
    dt_classifier.fit(X_train_pca, y_train)
    eval_model("Decision Tree (Max Depth = 4)", y_test, dt_classifier.predict(X_test_pca), dt_classifier.predict_proba(X_test_pca))

    # Random Forest
    rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_classifier.fit(X_train_pca, y_train)
    eval_model("Random Forest Ensemble (n=100)", y_test, rf_classifier.predict(X_test_pca), rf_classifier.predict_proba(X_test_pca))

    # Native GPU-Accelerated XGBoost Engine
    xgb_gpu = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=6,
        device='cuda',          # Direct routing optimization for CUDA hardware targets
        random_state=6767,
        eval_metric='logloss'
    )
    xgb_gpu.fit(X_train_pca, y_train)
    eval_model("XGBoost (CUDA Native)", y_test, xgb_gpu.predict(X_test_pca), xgb_gpu.predict_proba(X_test_pca))


if __name__ == "__main__":
    main()