"""
Evaluation module for text classification models.
Calculates Accuracy, Precision, Recall, and F1-score, and renders confusion matrices and loss curves.
"""

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

AG_NEWS_CLASS_NAMES = ["World", "Sports", "Business", "Sci/Tech"]

def evaluate_model(model, dataloader, device="cpu"):
    """
    Evaluates a classification model over a dataset loader.
    Returns dictionary of metrics, ground truth labels, and predictions.
    """
    model.eval()
    model.to(device)
    
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            preds = torch.argmax(logits, dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    
    accuracy = float(accuracy_score(all_labels, all_preds))
    prec_weighted, rec_weighted, f1_weighted, _ = precision_recall_fscore_support(all_labels, all_preds, average='weighted')
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(all_labels, all_preds, average='macro')
    
    metrics = {
        "accuracy": accuracy,
        "precision_weighted": float(prec_weighted),
        "recall_weighted": float(rec_weighted),
        "f1_weighted": float(f1_weighted),
        "precision_macro": float(prec_macro),
        "recall_macro": float(rec_macro),
        "f1_macro": float(f1_macro),
    }
    
    return metrics, all_labels, all_preds

def plot_confusion_matrix(y_true, y_pred, class_names=AG_NEWS_CLASS_NAMES, save_path=None, title="Confusion Matrix"):
    """Generates and saves a publication-quality confusion matrix heatmap."""
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title, fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Predicted Label", fontsize=11, fontweight='bold')
    plt.ylabel("True Label", fontsize=11, fontweight='bold')
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()

def plot_loss_curves(history, save_path=None, title="Training and Validation Loss"):
    """Plots and saves per-epoch training vs validation loss curves."""
    epochs = range(1, len(history["train_loss"]) + 1)
    
    plt.figure(figsize=(7, 5))
    plt.plot(epochs, history["train_loss"], 'b-o', label="Training Loss", linewidth=2)
    plt.plot(epochs, history["val_loss"], 'r-s', label="Validation Loss", linewidth=2)
    plt.title(title, fontsize=13, fontweight='bold', pad=12)
    plt.xlabel("Epoch", fontsize=11, fontweight='bold')
    plt.ylabel("Cross-Entropy Loss", fontsize=11, fontweight='bold')
    plt.xticks(epochs)
    plt.legend(fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300)
    plt.close()
