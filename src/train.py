"""
Training module for DistilBERT fine-tuning.
Implements reproducible training loops, loss tracking per epoch, and optimizer configuration.
"""

import os
import sys
import time

# Ensure repository root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from src.dataset import set_seed

def train_epoch(model, dataloader, optimizer, scheduler, device):
    """Executes one training epoch and returns average training loss."""
    model.train()
    total_loss = 0.0
    for batch in dataloader:
        optimizer.zero_grad()
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        loss = outputs.loss
        loss.backward()
        
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
            
        total_loss += loss.item()
        
    return total_loss / len(dataloader)

def compute_val_loss(model, dataloader, device):
    """Computes average evaluation loss over a dataset split."""
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)
            
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            total_loss += outputs.loss.item()
            
    return total_loss / len(dataloader)

def train_model(model, train_loader, val_loader, learning_rate=2e-5, weight_decay=0.0, epochs=3, device="cpu", seed=42):
    """
    Main training execution function.
    Trains the sequence classification model and returns metrics history and total training duration.
    """
    set_seed(seed)
    model.to(device)
    
    optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    total_steps = len(train_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(0.1 * total_steps),
        num_training_steps=total_steps
    )
    
    history = {
        "train_loss": [],
        "val_loss": [],
        "epoch_times": []
    }
    
    start_time = time.time()
    
    for epoch in range(epochs):
        ep_start = time.time()
        train_loss = train_epoch(model, train_loader, optimizer, scheduler, device)
        val_loss = compute_val_loss(model, val_loader, device)
        ep_duration = time.time() - ep_start
        
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["epoch_times"].append(ep_duration)
        
        print(f"Epoch {epoch+1}/{epochs} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Time: {ep_duration:.2f}s")
        
    total_duration = time.time() - start_time
    history["total_time_seconds"] = total_duration
    
    return model, history
