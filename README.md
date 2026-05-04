# Hybrid Duplicate Detection Pipeline

CS 6360 final project code for duplicate detection in noisy bibliographic records.

## Files

- `dataset.py` — generates the synthetic dataset and gold-truth duplicate pairs
- `standardize_data.py` — normalizes records and creates blocking keys
- `blocking.py` — runs multiple blocking strategies and writes candidate pairs
- `hybrid_similarity.py` — scores blocked candidate pairs and evaluates final predictions

## Requirements

- Python 3
- `pandas`

Install with:

```bash
pip install pandas
```

## Run Order

Run the pipeline in this order:

```bash
python dataset.py
python standardize_data.py
python blocking.py
python hybrid_similarity.py
```

## Output

All generated files are written to `duplicate_project_data/`.

Main outputs include:

- `raw_synthesized.csv`
- `gold_truth_pairs.csv`
- `standardized_only.csv`
- `blocking_soft_candidates.csv`
- `scored_pairs_all.csv`
- `hybrid_similarity_evaluation.csv`

## Summary

The pipeline works in four stages:

1. Generate a synthetic bibliographic dataset with controlled duplicates
2. Standardize noisy fields such as title, authors, year, venue, and DOI
3. Reduce comparisons using multi-strategy blocking with soft scores
4. Classify candidate pairs using weighted hybrid similarity scoring
