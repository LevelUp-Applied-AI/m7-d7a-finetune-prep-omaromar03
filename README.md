# Module 7 Week A — Drill: Fine-Tuning Prep

This repository contains my solution for **Module 7 Week A — Core Skills Drill: Fine-Tuning Prep**.

The purpose of this drill is to practice the preparation steps needed before fine-tuning a transformer model. This drill does **not** run actual training. Instead, it focuses on preparing the dataset, tokenizing text, configuring training arguments, and defining evaluation metrics.

## Implemented Functions

I implemented four functions in `drill.py`:

### 1. `make_dataset`

This function loads a CSV file with `text` and `label` columns, converts it into a Hugging Face `Dataset`, and splits it into train and test sets.

### 2. `tokenize_dataset`

This function loads a tokenizer using `AutoTokenizer.from_pretrained()` and tokenizes all dataset splits using truncation and the provided maximum sequence length.

### 3. `make_training_args`

This function creates a `TrainingArguments` object with the required fine-tuning settings, including learning rate, epochs, batch size, seed, evaluation strategy, save strategy, and logging steps.

### 4. `compute_metrics`

This function converts model logits into class predictions and calculates accuracy and macro-F1 score.

## Quick Start

Install the required dependencies:

```bash
pip install -r requirements.txt