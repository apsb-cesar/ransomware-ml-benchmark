# MLRan Ransomware Detection Experiment

Cross-platform machine learning evaluation framework for ransomware detection using the MLRan dataset.

## Overview

This experiment evaluates eight machine learning algorithms across three classification scenarios:
- **Binary Classification**: Malware vs Benign
- **Family Classification**: 65 ransomware families
- **Type Classification**: 5 ransomware types

## System Requirements

### Tested Platforms
- macOS Sequoia 15.6.1 (Darwin ARM64) with Apple M2 chip
- Ubuntu Linux (x86_64)
- Windows 11 (AMD64)

### Dependencies
- Python 3.9.6+
- pandas 2.0+
- numpy 1.24+
- scikit-learn 1.3.2+
- xgboost 1.7.6+
- matplotlib 3.5+
- seaborn 0.12+

## Installation

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## Dataset Setup

Place the following files in the `data/` directory:
- `MLRan_X_train_RFE.csv` (3,905 training samples, 486 features)
- `MLRan_X_test_RFE.csv` (975 test samples, 486 features)
- `MLRan_labels.csv` (labels for all samples)

## Quick Start

### Run All Experiments at Once

```bash
# Execute all three classification types automatically
./run_all_experiments.sh
```

### Run Individual Experiments

```bash
# Binary Classification
python scripts/run_experiment.py --problem_type 1 --dataset_type full

# Family Classification
python scripts/run_experiment.py --problem_type 2 --dataset_type full

# Type Classification
python scripts/run_experiment.py --problem_type 3 --dataset_type full
```

## Running Experiments

### Basic Usage

```bash
python scripts/run_experiment.py [OPTIONS]
```

### Command Line Options

- `--train_size`: Percentage of data for training (default: 80)
- `--test_size`: Percentage of data for testing (default: 20)
- `--problem_type`: Classification type (1=Binary, 2=Family, 3=Type, default: 1)
- `--dataset_type`: Dataset configuration (full or reduced, default: full)

### Examples

**Binary Classification with 80/20 split (Full Dataset):**
```bash
python scripts/run_experiment.py --train_size 80 --test_size 20 --problem_type 1 --dataset_type full
```

**Family Classification with 80/20 split:**
```bash
python scripts/run_experiment.py --train_size 80 --test_size 20 --problem_type 2 --dataset_type full
```

**Type Classification with 80/20 split:**
```bash
python scripts/run_experiment.py --train_size 80 --test_size 20 --problem_type 3 --dataset_type full
```

**Reduced Dataset (for testing):**
```bash
python scripts/run_experiment.py --train_size 80 --test_size 20 --problem_type 1 --dataset_type reduced
```

**Custom Train/Test Split (70/30):**
```bash
python scripts/run_experiment.py --train_size 70 --test_size 30 --problem_type 1 --dataset_type full
```

## Results

Results are automatically saved based on the `--dataset_type` parameter:
- `results/full_dataset/` - Full dataset results
- `results/reduced_dataset/` - Reduced dataset results

Each directory contains:
- `model_comparison_binary.csv` - Binary classification metrics
- `model_comparison_family.csv` - Family classification metrics
- `model_comparison_type.csv` - Type classification metrics
- `confusion_matrices_binary/` - Binary classification confusion matrices (PNG)
- `confusion_matrices_family/` - Family classification confusion matrices (PNG)
- `confusion_matrices_type/` - Type classification confusion matrices (PNG)

### Output Metrics

Each CSV file includes:
- Model name
- Accuracy, Precision, Recall, F1 Score
- Training time and testing time
- Ranked by accuracy (best to worst)

## Reproducibility

All experiments use `random_state=42` for reproducibility. Controlled noise injection (3.0% Gaussian noise + 0.7% label flipping) is applied to prevent overfitting.

## Citation

If you use this framework, please cite:
```
[add here the paper]
```
