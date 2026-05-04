from pathlib import Path
from typing import Dict, List, Tuple
from dataclasses import dataclass
from difflib import SequenceMatcher

import pandas as pd

DATA_DIR = Path("duplicate_project_data")
STANDARDIZED_FILE = DATA_DIR / "standardized_only.csv"
GOLD_FILE = DATA_DIR / "gold_truth_pairs.csv"
BLOCKING_SOFT_FILE = DATA_DIR / "blocking_soft_candidates.csv"

OUTPUT_SCORED_ALL = DATA_DIR / "scored_pairs_all.csv"
OUTPUT_SCORED_GOLD = DATA_DIR / "scored_gold_pairs.csv"
OUTPUT_EVAL = DATA_DIR / "hybrid_similarity_evaluation.csv"

@dataclass
class Weights:
    title: float = 0.40
    authors: float = 0.25
    year: float = 0.10
    venue: float = 0.10
    doi: float = 0.15
DEFAULT_THRESHOLD = 0.55

def safe_str(s) -> str:
    if pd.isna(s):
        return ""
    return str(s).strip()

def tokenize(s: str) -> List[str]:
    s = safe_str(s)
    if not s:
        return []
    return s.split()

def jaccard_similarity(a: str, b: str) -> float:
    set_a = set(tokenize(a))
    set_b = set(tokenize(b))

    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0
    return len(set_a & set_b) / len(set_a | set_b)

def sequence_similarity(a: str, b: str) -> float:
    a = safe_str(a)
    b = safe_str(b)

    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()

# Similarity score between two years
# Returns 1 if same year or both empty, 0.5 if one-year difference, 0 otherwise
def year_similarity(a: str, b: str) -> float:
    a = safe_str(a)
    b = safe_str(b)

    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    try:
        int_a, int_b = int(a), int(b)
    except ValueError:
        return 0.0
    if abs(int_a - int_b) == 1:
        return 0.5
    return 0.0

# Similarity score between two DOIs
# Returns 1 if same DOIs, 0 otherwise
def doi_similarity(a: str, b: str) -> float:
    a = safe_str(a)
    b = safe_str(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return 0.0

# Similarity score between two authors set
# Combine token overlap score and string similarity score (to be tuned, more emphasis on overlap score currently)
def authors_similarity(a: str, b: str) -> float:
    jac = jaccard_similarity(a, b)
    seq = sequence_similarity(a, b)
    return 0.6 * jac + 0.4 * seq

def title_similarity(a: str, b: str) -> float:
    jac = jaccard_similarity(a, b)
    seq = sequence_similarity(a, b)
    return 0.5 * jac + 0.5 * seq

def venue_similarity(a: str, b: str) -> float:
    jac = jaccard_similarity(a, b)
    seq = sequence_similarity(a, b)
    return 0.7 * jac + 0.3 * seq

def compute_hybrid_scores(record_a: pd.Series, record_b: pd.Series, weights: Weights) -> Dict[str, float]:
    title_sim = title_similarity(record_a["std_title"], record_b["std_title"])
    authors_sim = authors_similarity(record_a["std_authors"], record_b["std_authors"])
    year_sim = year_similarity(record_a["std_year"], record_b["std_year"])
    venue_sim = venue_similarity(record_a["std_venue"], record_b["std_venue"])
    doi_sim = doi_similarity(record_a["std_doi"], record_b["std_doi"])

    total_weight = weights.title + weights.authors + weights.year + weights.venue + weights.doi
    score = (weights.title * title_sim + weights.authors * authors_sim + weights.year * year_sim + weights.venue * venue_sim + weights.doi * doi_sim) / total_weight

    return {
        "title_sim": title_sim,
        "authors_sim": authors_sim,
        "year_sim": year_sim,
        "venue_sim": venue_sim,
        "doi_sim": doi_sim,
        "hybrid_score": score
    }

# To be replaced with Danish's blocking implementations
"""
def generate_candidate_pairs(df: pd.DataFrame) -> List[Tuple[str, str]]:
    pairs = set()
    
    for key_col in ["block_key_doi", "block_key_author_year", "block_key_title"]:
        grouped = df.groupby(key_col)
        for key, group in grouped:
            key = safe_str(key)
            if not key:
                continue

            ids = sorted(group["record_id"].tolist())
            for i in range(len(ids)):
                for j in range(i + 1, len(ids)):
                    pairs.add((ids[i], ids[j]))

    return sorted(pairs)
"""
def load_blocking_candidates(min_soft_score: int = 2) -> List[Tuple[str, str]]:
    candidate_df = pd.read_csv(BLOCKING_SOFT_FILE)

    # Keep only candidates whose blocking soft score is high enough
    candidate_df = candidate_df[candidate_df["soft_score"] >= min_soft_score]

    return list(zip(candidate_df["record_id_1"], candidate_df["record_id_2"]))

def score_pairs(pairs: List[Tuple[str, str]],
                record_lookup: Dict[str, pd.Series],
                weights: Weights,
                threshold: float) -> pd.DataFrame:
    rows = []
    
    for record1, record2 in pairs:
        a = record_lookup[record1]
        b = record_lookup[record2]

        similarity_scores = compute_hybrid_scores(a, b, weights)
        if similarity_scores["hybrid_score"] >= threshold:
            predicted_duplicate = 1
        else:
            predicted_duplicate = 0

        rows.append({"record_id_1": record1,
                     "record_id_2": record2,
                     "hybrid_score": similarity_scores["hybrid_score"],
                     "predicted_duplicate": predicted_duplicate,
                     **similarity_scores})

    return pd.DataFrame(rows)

def score_gold_pairs_only(record_lookup: Dict[str, pd.Series],
                          weights: Weights,
                          threshold: float) -> pd.DataFrame:
    gold_df = pd.read_csv(GOLD_FILE, dtype={"record_id_1": str, "record_id_2": str, "is_duplicate": int})

    rows = []
    for _, row in gold_df.iterrows():
        record1 = row["record_id_1"]
        record2 = row["record_id_2"]

        a = record_lookup[record1]
        b = record_lookup[record2]

        similarity_scores = compute_hybrid_scores(a, b, weights)
        if similarity_scores["hybrid_score"] >= threshold:
            predicted_duplicate = 1
        else:
            predicted_duplicate = 0

        rows.append({"record_id_1": record1,
                     "record_id_2": record2,
                     "is_duplicate": int(row["is_duplicate"]),
                     "predicted_duplicate": predicted_duplicate,
                     **similarity_scores})

    return pd.DataFrame(rows)

def evaluate_predictions(scored_df: pd.DataFrame, gold_df: pd.DataFrame) -> pd.DataFrame:
    merged = gold_df.merge(scored_df, on=["record_id_1", "record_id_2"], how="left")

    merged["hybrid_score"] = merged["hybrid_score"].fillna(0.0)
    merged["predicted_duplicate"] = merged["predicted_duplicate"].fillna(0).astype(int)

    y_true = merged["is_duplicate"].astype(int)
    y_pred = merged["predicted_duplicate"].astype(int)

    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (tp + tn) / len(merged) if len(merged) else 0.0

    return pd.DataFrame([
        {"metric": "total_gold_pairs", "value": len(merged)},
        {"metric": "true_positives", "value": tp},
        {"metric": "false_positives", "value": fp},
        {"metric": "false_negatives", "value": fn},
        {"metric": "true_negatives", "value": tn},
        {"metric": "precision", "value": precision},
        {"metric": "recall", "value": recall},
        {"metric": "f1", "value": f1},
        {"metric": "accuracy", "value": accuracy},
    ])

def main() -> None:
    weights = Weights()
    threshold = DEFAULT_THRESHOLD

    # Load the standardized data file and turn it into a dictionary based on record_id
    df = pd.read_csv(STANDARDIZED_FILE, dtype=str).fillna("")
    record_lookup = {row["record_id"]: row for _, row in df.iterrows()}

    candidate_pairs = load_blocking_candidates(min_soft_score=1)
    scored_all_df = score_pairs(candidate_pairs, record_lookup, weights, threshold)
    scored_all_df.to_csv(OUTPUT_SCORED_ALL, index=False)

    # Optional two commands to save gold-pair scoring for analysis only
    scored_gold_df = score_gold_pairs_only(record_lookup, weights, threshold)
    scored_gold_df.to_csv(OUTPUT_SCORED_GOLD, index=False)

    gold_df = pd.read_csv(GOLD_FILE, dtype={"record_id_1": str, "record_id_2": str, "is_duplicate": int})

    eval_df = evaluate_predictions(
        scored_all_df[["record_id_1", "record_id_2", "hybrid_score", "predicted_duplicate"]],
        gold_df[["record_id_1", "record_id_2", "is_duplicate"]],
    )
    eval_df.to_csv(OUTPUT_EVAL, index=False)

    print("Created:")
    print(OUTPUT_SCORED_ALL)
    print(OUTPUT_SCORED_GOLD)
    print(OUTPUT_EVAL)

    print("\nEvaluation summary:")
    print(eval_df.to_string(index=False))

    print("\nTop scored candidate pairs:")
    if not scored_all_df.empty:
        preview = scored_all_df.sort_values("hybrid_score", ascending=False).head(15)
        print(preview.to_string(index=False))
    else:
        print("No candidate pairs were generated.")

if __name__ == "__main__":
    main()
