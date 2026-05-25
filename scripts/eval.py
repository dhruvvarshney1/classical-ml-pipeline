import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
class Evaluator:
    def eval_reg(y_true, y_pred):

        mae = mean_absolute_error(y_true, y_pred)

        mape = mean_absolute_percentage_error(y_true, y_pred)

        mse = mean_squared_error(y_true, y_pred)

        rmse = np.sqrt(mse)

        r2 = r2_score(y_true, y_pred)

        metrics = {
            'MAE': mae,
            'MAPE': mape,
            'MSE': mse,
            'RMSE': rmse,
            'R2 Score': r2
        }

        print("\nRegression Metrics")
        print("-" * 30)

        for key, value in metrics.items():
            print(f"{key:<10}: {value:.4f}")

        return metrics


    def eval_class(y_true, y_pred):

        accuracy = accuracy_score(y_true, y_pred)

        precision = precision_score(
            y_true,
            y_pred,
            average='weighted'
        )

        recall = recall_score(
            y_true,
            y_pred,
            average='weighted'
        )

        f1 = f1_score(
            y_true,
            y_pred,
            average='weighted'
        )

        cm = confusion_matrix(y_true, y_pred)

        report = classification_report(y_true, y_pred)

        metrics = {
            'Accuracy': accuracy,
            'Precision': precision,
            'Recall': recall,
            'F1 Score': f1
        }

        print("\nClassification Metrics")
        print("-" * 30)

        for key, value in metrics.items():
            print(f"{key:<10}: {value:.4f}")

        print("\nConfusion Matrix")
        print("-" * 30)
        print(cm)

        print("\nClassification Report")
        print("-" * 30)
        print(report)

        return {
            **metrics,
            'Confusion Matrix': cm,
            'Classification Report': report
        }