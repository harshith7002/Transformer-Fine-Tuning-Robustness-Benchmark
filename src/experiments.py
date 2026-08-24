"""
Main Benchmark Runner module.
Executes baseline evaluation and fine-tuning experiments across 3 hyperparameter configurations.
Saves metrics.csv and all visualization plots in results/.
"""

import os
import sys

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from transformers import AutoModelForSequenceClassification
from src.dataset import prepare_data, set_seed, load_ag_news_data
from src.train import train_model
from src.evaluate import evaluate_model, plot_confusion_matrix, plot_loss_curves

MODEL_NAME = "distilbert-base-uncased"
NUM_LABELS = 4
SEED = 42

EXPERIMENT_CONFIGS = {
    "Baseline (Untrained Head)": {
        "lr": None,
        "batch_size": 16,
        "epochs": 0,
        "weight_decay": 0.0
    },
    "Config 1 (Standard Fine-Tune)": {
        "lr": 2e-5,
        "batch_size": 16,
        "epochs": 2,
        "weight_decay": 0.0
    },
    "Config 2 (High Learning Rate)": {
        "lr": 1e-4,
        "batch_size": 16,
        "epochs": 2,
        "weight_decay": 0.0
    },
    "Config 3 (Large Batch & Regularized)": {
        "lr": 2e-5,
        "batch_size": 32,
        "epochs": 2,
        "weight_decay": 0.01
    }
}

def plot_comparative_summary(df_results, save_path="results/plots/configuration_comparison.png"):
    """Generates comparative bar chart across configurations for Accuracy and F1-Score."""
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    plt.figure(figsize=(9, 5))
    metrics_to_plot = df_results.set_index("Configuration")[["Accuracy", "F1_Score_Weighted", "F1_Score_Macro"]]
    
    ax = metrics_to_plot.plot(kind="bar", figsize=(10, 6), width=0.7, colormap="viridis")
    plt.title("Transformer Performance Comparison Across Configurations", fontsize=14, fontweight='bold', pad=15)
    plt.ylabel("Score", fontsize=12, fontweight='bold')
    plt.xlabel("Experimental Configuration", fontsize=12, fontweight='bold')
    plt.ylim(0, 1.05)
    plt.xticks(rotation=15, ha='right')
    plt.grid(axis="y", linestyle="--", alpha=0.6)
    
    for p in ax.patches:
        height = p.get_height()
        if height > 0:
            ax.annotate(f"{height:.3f}", (p.get_x() + p.get_width() / 2., height),
                        ha='center', va='bottom', fontsize=8, xytext=(0, 3),
                        textcoords='offset points')
            
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

def run_benchmark(train_samples=1000, test_samples=500):
    """Executes the full suite of benchmark experiments."""
    set_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[+] Execution Device: {device.upper()}")
    
    results = []
    
    os.makedirs("results/plots", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    for config_name, params in EXPERIMENT_CONFIGS.items():
        print(f"\n==========================================")
        print(f"Running Experiment: {config_name}")
        print(f"==========================================")
        
        batch_size = params["batch_size"]
        lr = params["lr"]
        epochs = params["epochs"]
        weight_decay = params["weight_decay"]
        
        # Prepare dataloaders
        train_loader, test_loader, tokenizer = prepare_data(
            tokenizer_name=MODEL_NAME,
            max_length=64,
            train_samples=train_samples,
            test_samples=test_samples,
            batch_size=batch_size,
            seed=SEED
        )
        
        # Instantiate fresh model
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)
        
        if epochs > 0:
            model, history = train_model(
                model=model,
                train_loader=train_loader,
                val_loader=test_loader,
                learning_rate=lr,
                weight_decay=weight_decay,
                epochs=epochs,
                device=device,
                seed=SEED
            )
            # Plot loss curves
            safe_name = config_name.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_").lower()
            plot_loss_curves(history, save_path=f"results/plots/loss_curves_{safe_name}.png", title=f"Loss Curves: {config_name}")
            total_time = history["total_time_seconds"]
        else:
            total_time = 0.0
            history = {"train_loss": [None], "val_loss": [None]}
            
        # Evaluate model
        metrics, y_true, y_pred = evaluate_model(model, test_loader, device=device)
        
        safe_name = config_name.replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_").lower()
        plot_confusion_matrix(y_true, y_pred, save_path=f"results/plots/confusion_matrix_{safe_name}.png", title=f"Confusion Matrix: {config_name}")
        
        res_row = {
            "Configuration": config_name,
            "Learning_Rate": lr if lr else "N/A",
            "Batch_Size": batch_size,
            "Epochs": epochs,
            "Weight_Decay": weight_decay,
            "Accuracy": round(metrics["accuracy"], 4),
            "Precision_Weighted": round(metrics["precision_weighted"], 4),
            "Recall_Weighted": round(metrics["recall_weighted"], 4),
            "F1_Score_Weighted": round(metrics["f1_weighted"], 4),
            "Precision_Macro": round(metrics["precision_macro"], 4),
            "Recall_Macro": round(metrics["recall_macro"], 4),
            "F1_Score_Macro": round(metrics["f1_macro"], 4),
            "Final_Train_Loss": round(history["train_loss"][-1], 4) if history["train_loss"][-1] is not None else "N/A",
            "Final_Val_Loss": round(history["val_loss"][-1], 4) if history["val_loss"][-1] is not None else "N/A",
            "Training_Time_Sec": round(total_time, 2)
        }
        results.append(res_row)
        
        print(f"-> Accuracy: {metrics['accuracy']:.4f} | Weighted F1: {metrics['f1_weighted']:.4f} | Macro F1: {metrics['f1_macro']:.4f}")
        
        # Save best model checkpoint
        if config_name == "Config 1 (Standard Fine-Tune)":
            model.save_pretrained("models/best_distilbert_agnews")
            tokenizer.save_pretrained("models/best_distilbert_agnews")

    df_results = pd.DataFrame(results)
    metrics_csv_path = "results/metrics.csv"
    df_results.to_csv(metrics_csv_path, index=False)
    print(f"\n[+] Experimental results saved to {metrics_csv_path}")
    
    # Plot comparative chart
    plot_comparative_summary(df_results)
    
    print("\n================ FINAL BENCHMARK SUMMARY ================")
    print(df_results[["Configuration", "Accuracy", "Precision_Weighted", "Recall_Weighted", "F1_Score_Weighted", "Training_Time_Sec"]].to_string(index=False))
    
    best_config = df_results.sort_values(by="F1_Score_Weighted", ascending=False).iloc[0]
    print(f"\n[*] Best Configuration: {best_config['Configuration']} with F1-Score (Weighted): {best_config['F1_Score_Weighted']:.4f}")

if __name__ == "__main__":
    run_benchmark()
