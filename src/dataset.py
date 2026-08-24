"""
Dataset module for AG News text classification benchmark.
Handles dataset loading, stratified subset creation, tokenization, and DataLoader construction.
"""

import random
import torch
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer
from torch.utils.data import DataLoader, Dataset

AG_NEWS_LABELS = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech"
}

def set_seed(seed=42):
    """Set random seeds for reproducibility across random, numpy, and torch."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def load_ag_news_data(train_samples=2000, test_samples=1000, seed=42):
    """
    Loads AG News dataset and extracts stratified train and test samples.
    """
    set_seed(seed)
    raw_dataset = load_dataset("ag_news")

    # Stratified sub-sampling to ensure balanced class distribution across the 4 categories
    def get_stratified_subset(split_data, num_samples):
        labels = np.array(split_data["label"])
        num_classes = len(AG_NEWS_LABELS)
        samples_per_class = num_samples // num_classes
        
        indices = []
        for c in range(num_classes):
            c_indices = np.where(labels == c)[0]
            np.random.seed(seed)
            selected = np.random.choice(c_indices, size=min(samples_per_class, len(c_indices)), replace=False)
            indices.extend(selected)
            
        np.random.seed(seed)
        np.random.shuffle(indices)
        return split_data.select(indices)

    train_subset = get_stratified_subset(raw_dataset["train"], train_samples)
    test_subset = get_stratified_subset(raw_dataset["test"], test_samples)

    return train_subset, test_subset

class TextClassificationDataset(Dataset):
    """PyTorch Dataset wrapper for tokenized text and labels."""
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item

    def __len__(self):
        return len(self.labels)

def prepare_data(tokenizer_name="distilbert-base-uncased", max_length=128, train_samples=2000, test_samples=1000, batch_size=16, seed=42):
    """
    Full pipeline to load data, tokenize, and create PyTorch DataLoaders.
    """
    set_seed(seed)
    train_raw, test_raw = load_ag_news_data(train_samples=train_samples, test_samples=test_samples, seed=seed)
    
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    
    train_texts = [str(t) for t in train_raw["text"]]
    test_texts = [str(t) for t in test_raw["text"]]
    
    train_encodings = tokenizer(
        train_texts,
        truncation=True,
        padding="max_length",
        max_length=max_length
    )
    test_encodings = tokenizer(
        test_texts,
        truncation=True,
        padding="max_length",
        max_length=max_length
    )
    
    train_dataset = TextClassificationDataset(train_encodings, train_raw["label"])
    test_dataset = TextClassificationDataset(test_encodings, test_raw["label"])
    
    g = torch.Generator()
    g.manual_seed(seed)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=g)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, test_loader, tokenizer
