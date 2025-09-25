import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import cohen_kappa_score, mean_squared_error
from scipy.stats import pearsonr

class ModelEvaluator:
    """
    Handles all evaluation tasks: calculating metrics and plotting results.
    """
    def __init__(self, history, actual_scores: np.ndarray, predicted_scores: np.ndarray, val_df: pd.DataFrame = None):
        self.history = history
        self.actual_scores = actual_scores
        self.predicted_scores = predicted_scores
        self.val_df = val_df

    def plot_training_history(self):
        """Plots the training and validation loss and primary metric."""
        if not self.history:
            print("No training history provided.")
            return

        metric_name = list(self.history.history.keys())[1] # e.g., 'mean_absolute_error' or 'accuracy'
        val_metric_name = f"val_{metric_name}"

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 6))

        ax1.plot(self.history.history['loss'], label='Training Loss')
        ax1.plot(self.history.history['val_loss'], label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)

        ax2.plot(self.history.history[metric_name], label=f'Training {metric_name.upper()}')
        ax2.plot(self.history.history[val_metric_name], label=f'Validation {metric_name.upper()}')
        ax2.set_title(f'Training and Validation {metric_name.upper()}')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel(metric_name.upper())
        ax2.legend()
        ax2.grid(True)

        plt.suptitle('Model Learning Curves', fontsize=16)
        plt.show()

    def plot_prediction_quality(self):
        """Creates a scatter plot and a histogram of prediction errors."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))

        ax1.scatter(self.actual_scores, self.predicted_scores, alpha=0.6, edgecolors='k')
        ax1.plot([0, 5], [0, 5], 'r--', lw=2, label='Perfect Prediction')
        ax1.set_title('Actual vs. Predicted Scores')
        ax1.set_xlabel('Actual Teacher Scores')
        ax1.set_ylabel('Model Predicted Scores')
        ax1.grid(True)
        ax1.legend()

        errors = self.predicted_scores - self.actual_scores
        sns.histplot(errors, kde=True, ax=ax2)
        ax2.set_title('Distribution of Prediction Errors (Residuals)')
        ax2.set_xlabel('Error (Predicted - Actual)')
        ax2.grid(True)
        
        plt.show()

    def calculate_and_print_metrics(self):
        """Calculates and prints QWK, RMSE, and Pearson Correlation."""
        actual_rounded = self.actual_scores.round().astype(int)
        predicted_rounded = self.predicted_scores.round().astype(int)

        qwk = cohen_kappa_score(actual_rounded, predicted_rounded, weights='quadratic')
        rmse = np.sqrt(mean_squared_error(self.actual_scores, self.predicted_scores))
        p_corr, _ = pearsonr(self.actual_scores, self.predicted_scores)

        print("\n--- Final Validation Metrics ---")
        print(f"Quadratic Weighted Kappa (QWK): {qwk:.4f}")
        print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
        print(f"Pearson Correlation (r):        {p_corr:.4f}")

    def show_worst_predictions(self, n=5):
        """Displays the top n predictions with the largest errors."""
        if self.val_df is None:
            print("Validation DataFrame not provided for qualitative analysis.")
            return

        results_df = self.val_df.copy()
        results_df['predicted_score'] = self.predicted_scores
        results_df['absolute_error'] = abs(results_df['predicted_score'] - results_df['score'])
        
        print("\n--- Top N Worst Predictions ---")
        print(results_df.sort_values(by='absolute_error', ascending=False).head(n))