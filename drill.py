"""
Module 7 Week A — Drill: Fine-Tuning Prep.

Implement the four TODO functions. The drill does not run training — that is
tomorrow's lab. The drill exercises the mechanical preparation steps.
"""

import numpy as np
import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, TrainingArguments


def make_dataset(csv_path: str, test_size: float, seed: int) -> DatasetDict:
    """
    Load a CSV with `text` and `label` columns; split into train/test.

    Returns a DatasetDict with keys "train" and "test".
    """
    # TODO: read csv_path with pandas
    # TODO: convert to a Hugging Face Dataset (preserve_index=False)
    # TODO: split with the passed test_size and seed
    # TODO: return the resulting DatasetDict
    df = pd.read_csv(csv_path)
    dataset = Dataset.from_pandas(df, preserve_index=False)
    ds_dict = dataset.train_test_split(test_size=test_size, seed=seed)
    return ds_dict


def tokenize_dataset(ds_dict: DatasetDict, tokenizer_name: str, max_length: int) -> DatasetDict:
    """
    Tokenize all splits using the named tokenizer.

    Use truncation=True with the passed max_length. Do not pad here.
    """
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    def tokenize_function(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length
        )

    tokenized_ds = ds_dict.map(
        tokenize_function,
        batched=True
    )

    return tokenized_ds

def make_training_args(output_dir: str, lr: float, epochs: int, batch_size: int, seed: int) -> TrainingArguments:
    """Build a TrainingArguments with the standard fine-tuning configuration."""
    # TODO: return a TrainingArguments configured with the passed arguments.
    # In addition to wiring the kwargs through, set:
    #   - eval_strategy="epoch"           (renamed from evaluation_strategy in transformers 4.41+)
    #   - save_strategy="epoch"
    #   - logging_steps=50
    # The course pins transformers>=4.41,<5.0 — use the new argument names.
    
    return TrainingArguments(
        output_dir=output_dir,
        learning_rate=lr,
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        seed=seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50
    )



def compute_metrics(eval_pred):
    """
    Convert (logits, labels) into {"accuracy": ..., "macro_f1": ...}.

    Use sklearn's accuracy_score and f1_score with average="macro".
    """
    # TODO: unpack eval_pred to logits, labels
    # TODO: argmax logits over axis 1
    # TODO: compute accuracy and macro-F1
    # TODO: return as a dict
 # Unpack predictions

    logits, labels = eval_pred
   # Convert logits to class predictions
    preds = np.argmax(logits, axis=1)

    # Compute accuracy and macro-F1
    accuracy = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro")

    return {"accuracy": accuracy, "macro_f1": macro_f1}

if __name__ == "__main__":
    print("Drill 7A: import this module from tests/test_drill_7a.py to verify your implementations.")
