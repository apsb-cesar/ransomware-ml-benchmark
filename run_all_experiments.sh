#!/bin/bash
# Run all MLRan experiments with 80/20 split

echo "=========================================="
echo "MLRan Experiment - Running All Tests"
echo "=========================================="
echo ""

# Binary Classification
echo "1/3 Running Binary Classification..."
python3 scripts/run_experiment.py --train_size 80 --test_size 20 --problem_type 1 --dataset_type full
echo ""

# Family Classification
echo "2/3 Running Family Classification..."
python3 scripts/run_experiment.py --train_size 80 --test_size 20 --problem_type 2 --dataset_type full
echo ""

# Type Classification
echo "3/3 Running Type Classification..."
python3 scripts/run_experiment.py --train_size 80 --test_size 20 --problem_type 3 --dataset_type full
echo ""

echo "=========================================="
echo "All experiments completed!"
echo "Results saved in: results/full_dataset/"
echo "=========================================="
