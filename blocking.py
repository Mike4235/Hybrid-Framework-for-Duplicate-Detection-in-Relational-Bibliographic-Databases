import re
import itertools
from pathlib import Path

import pandas as pd


DATA_DIR = Path("duplicate_project_data")
DATA_DIR.mkdir(exist_ok=True)

print("Loading data...")
df = pd.read_csv(DATA_DIR / "standardized_only.csv")
gold = pd.read_csv(DATA_DIR / "gold_truth_pairs.csv")

N = len(df)
ALL_PAIRS_COUNT = N * (N - 1) // 2   # total possible pairs (n choose 2)

# Ground-truth positive pairs as a set of sorted tuples
true_dup_pairs = set(
    tuple(sorted([r["record_id_1"], r["record_id_2"]]))
    for _, r in gold[gold["is_duplicate"] == 1].iterrows()
)
print(f"  Records: {N}")
print(f"  All possible pairs: {ALL_PAIRS_COUNT:,}")
print(f"  True duplicate pairs: {len(true_dup_pairs)}")
print()

def pairs_from_key(df: pd.DataFrame, key_col: str) -> set:
    """
    Group records by key_col. For every group with 2+ records, emit all
    pairwise combinations as sorted (id_a, id_b) tuples.
    Empty-string keys are skipped (e.g. missing DOI).
    """
    candidates = set()
    for key, group in df.groupby(key_col):
        if str(key).strip() == "":
            continue
        ids = list(group["record_id"])
        for a, b in itertools.combinations(ids, 2):
            candidates.add(tuple(sorted([a, b])))
    return candidates

def evaluate(candidates: set, true_pairs: set, total_pairs: int) -> dict:
    """
    Pair Completeness (PC)  = recall of true pairs captured by blocking
    Reduction Ratio  (RR)   = fraction of all pairs eliminated (not candidates)
    Candidate count
    True positives captured
    False negatives (missed true pairs)
    """
    tp = len(candidates & true_pairs)
    fn = len(true_pairs) - tp
    pc = tp / len(true_pairs) if true_pairs else 0.0
    rr = 1.0 - (len(candidates) / total_pairs) if total_pairs > 0 else 0.0
    precision = tp / len(candidates) if candidates else 0.0
    # F-measure on candidate set quality (harmonic mean of PC and precision)
    f1 = (2 * pc * precision / (pc + precision)) if (pc + precision) > 0 else 0.0
    efficiency = len(candidates) / tp if tp > 0 else float("inf")   # candidates per true positive

    return {
        "candidate_pairs":        len(candidates),
        "true_positives_found":   tp,
        "false_negatives_missed": fn,
        "pair_completeness_PC":   round(pc, 4),
        "reduction_ratio_RR":     round(rr, 4),
        "candidate_precision":    round(precision, 4),
        "f1_candidate_quality":   round(f1, 4),
        "candidates_per_tp":      round(efficiency, 2),
    }

print("Strategy 1: Title prefix blocking (first 3 tokens)...")
s1_candidates = pairs_from_key(df, "block_key_title")
s1_metrics = evaluate(s1_candidates, true_dup_pairs, ALL_PAIRS_COUNT)
print(f"  Candidates: {s1_metrics['candidate_pairs']:,}   PC={s1_metrics['pair_completeness_PC']:.2%}   RR={s1_metrics['reduction_ratio_RR']:.2%}")

print("Strategy 2: Author-year blocking...")
s2_candidates = pairs_from_key(df, "block_key_author_year")
s2_metrics = evaluate(s2_candidates, true_dup_pairs, ALL_PAIRS_COUNT)
print(f"  Candidates: {s2_metrics['candidate_pairs']:,}   PC={s2_metrics['pair_completeness_PC']:.2%}   RR={s2_metrics['reduction_ratio_RR']:.2%}")

print("Strategy 3: DOI blocking...")
s3_candidates = pairs_from_key(df, "block_key_doi")
s3_metrics = evaluate(s3_candidates, true_dup_pairs, ALL_PAIRS_COUNT)
print(f"  Candidates: {s3_metrics['candidate_pairs']:,}   PC={s3_metrics['pair_completeness_PC']:.2%}   RR={s3_metrics['reduction_ratio_RR']:.2%}")

def soundex(name: str) -> str:
    name = re.sub(r"[^a-z]", "", name.lower())
    if not name:
        return ""

    # Soundex digit map
    table = str.maketrans("bfpvcgjkqsxzdtlmnr", "111122222222334556")
    first_letter = name[0].upper()

    # Encode, drop the first letter's digit, remove consecutive duplicates, remove zeros
    coded = name.translate(table)
    deduped = coded[0]
    for ch in coded[1:]:
        if ch != deduped[-1]:
            deduped += ch
    digits = re.sub(r"0", "", deduped[1:])   # remove zeros, skip first char
    code = (first_letter + digits + "000")[:4]
    return code


def first_author_last_name(std_authors: str) -> str:
    if not std_authors or str(std_authors).strip() == "":
        return ""
    first = str(std_authors).split(";")[0].strip()
    tokens = first.split()
    return tokens[-1] if tokens else ""

print("Strategy 4: Phonetic author-year blocking (Soundex)...")
df["block_key_phonetic_author_year"] = df.apply(
    lambda row: soundex(first_author_last_name(row["std_authors"])) + "_" + str(row["std_year"]),
    axis=1
)
s4_candidates = pairs_from_key(df, "block_key_phonetic_author_year")
s4_metrics = evaluate(s4_candidates, true_dup_pairs, ALL_PAIRS_COUNT)
print(f"  Candidates: {s4_metrics['candidate_pairs']:,}   PC={s4_metrics['pair_completeness_PC']:.2%}   RR={s4_metrics['reduction_ratio_RR']:.2%}")

def token_sort_prefix(title: str, n: int = 3) -> str:
    tokens = sorted(title.split())
    return " ".join(tokens[:n])


print("Strategy 5: Token-sort title prefix blocking...")
df["block_key_token_sort_title"] = df["std_title"].apply(token_sort_prefix)
s5_candidates = pairs_from_key(df, "block_key_token_sort_title")
s5_metrics = evaluate(s5_candidates, true_dup_pairs, ALL_PAIRS_COUNT)
print(f"  Candidates: {s5_metrics['candidate_pairs']:,}   PC={s5_metrics['pair_completeness_PC']:.2%}   RR={s5_metrics['reduction_ratio_RR']:.2%}")

print("Strategy 6: Hard union (any strategy matches)...")
s6_candidates = s1_candidates | s2_candidates | s3_candidates | s4_candidates | s5_candidates
s6_metrics = evaluate(s6_candidates, true_dup_pairs, ALL_PAIRS_COUNT)
print(f"  Candidates: {s6_metrics['candidate_pairs']:,}   PC={s6_metrics['pair_completeness_PC']:.2%}   RR={s6_metrics['reduction_ratio_RR']:.2%}")

print("Strategy 7: Soft multi-key scoring...")

strategy_sets = [s1_candidates, s2_candidates, s3_candidates, s4_candidates, s5_candidates]
strategy_names = ["title_prefix", "author_year", "doi", "phonetic_ay", "token_sort_title"]

from collections import defaultdict
pair_scores: dict = defaultdict(int)
pair_strategy_flags: dict = defaultdict(lambda: [0] * len(strategy_sets))

for i, s_set in enumerate(strategy_sets):
    for pair in s_set:
        pair_scores[pair] += 1
        pair_strategy_flags[pair][i] = 1

soft_rows = []
for pair, score in pair_scores.items():
    flags = pair_strategy_flags[pair]
    soft_rows.append({
        "record_id_1":         pair[0],
        "record_id_2":         pair[1],
        "soft_score":          score,
        "in_title_prefix":     flags[0],
        "in_author_year":      flags[1],
        "in_doi":              flags[2],
        "in_phonetic_ay":      flags[3],
        "in_token_sort_title": flags[4],
        "is_true_duplicate":   int(pair in true_dup_pairs),
    })
soft_df = pd.DataFrame(soft_rows).sort_values("soft_score", ascending=False).reset_index(drop=True)

threshold_rows = []
for thresh in [1, 2, 3, 4, 5]:
    thresh_candidates = set(
        (r["record_id_1"], r["record_id_2"])
        for _, r in soft_df[soft_df["soft_score"] >= thresh].iterrows()
    )
    m = evaluate(thresh_candidates, true_dup_pairs, ALL_PAIRS_COUNT)
    threshold_rows.append({
        "min_score_threshold": thresh,
        **m
    })
    print(f"  Score ≥ {thresh}: Candidates={m['candidate_pairs']:,}   PC={m['pair_completeness_PC']:.2%}   RR={m['reduction_ratio_RR']:.2%}")

soft_threshold_df = pd.DataFrame(threshold_rows)

print("\nBuilding overlap analysis...")

overlap_rows = []
for pair in sorted(true_dup_pairs):
    flags = pair_strategy_flags.get(pair, [0] * 5)
    overlap_rows.append({
        "record_id_1":             pair[0],
        "record_id_2":             pair[1],
        "found_by_n_strategies":   sum(flags),
        "in_title_prefix":         flags[0],
        "in_author_year":          flags[1],
        "in_doi":                  flags[2],
        "in_phonetic_ay":          flags[3],
        "in_token_sort_title":     flags[4],
        "missed_by_all":           int(sum(flags) == 0),
    })

overlap_df = pd.DataFrame(overlap_rows)

missed_count = overlap_df["missed_by_all"].sum()
print(f"  True pairs found by 0 strategies: {missed_count}  (hard floor – can never be retrieved)")
print(f"  True pairs found by 1 strategy:   {(overlap_df['found_by_n_strategies'] == 1).sum()}")
print(f"  True pairs found by 2 strategies: {(overlap_df['found_by_n_strategies'] == 2).sum()}")
print(f"  True pairs found by 3+ strategies:{(overlap_df['found_by_n_strategies'] >= 3).sum()}")

for i, name in enumerate(strategy_names):
    exclusive = sum(
        1 for row in overlap_rows
        if row[f"in_{name}"] == 1 and row["found_by_n_strategies"] == 1
    )
    print(f"  Pairs exclusively found only by [{name}]: {exclusive}")

report_rows = [
    {"strategy": "1_title_prefix",          **s1_metrics},
    {"strategy": "2_author_year",           **s2_metrics},
    {"strategy": "3_doi",                   **s3_metrics},
    {"strategy": "4_phonetic_author_year",  **s4_metrics},
    {"strategy": "5_token_sort_title",      **s5_metrics},
    {"strategy": "6_hard_union",            **s6_metrics},
]
report_df = pd.DataFrame(report_rows)

print("\nSaving output files...")

def save_candidates(candidates: set, true_pairs: set, filename: str):
    rows = [
        {
            "record_id_1":       pair[0],
            "record_id_2":       pair[1],
            "is_true_duplicate": int(pair in true_pairs),
        }
        for pair in sorted(candidates)
    ]
    pd.DataFrame(rows).to_csv(DATA_DIR / filename, index=False)

save_candidates(s1_candidates, true_dup_pairs, "blocking_candidates_title_prefix.csv")
save_candidates(s2_candidates, true_dup_pairs, "blocking_candidates_author_year.csv")
save_candidates(s3_candidates, true_dup_pairs, "blocking_candidates_doi.csv")
save_candidates(s4_candidates, true_dup_pairs, "blocking_candidates_phonetic_ay.csv")
save_candidates(s5_candidates, true_dup_pairs, "blocking_candidates_token_sort_title.csv")
save_candidates(s6_candidates, true_dup_pairs, "blocking_candidates_hard_union.csv")

report_df.to_csv(DATA_DIR / "blocking_report.csv", index=False)
soft_df.to_csv(DATA_DIR / "blocking_soft_candidates.csv", index=False)
soft_threshold_df.to_csv(DATA_DIR / "blocking_soft_thresholds.csv", index=False)
overlap_df.to_csv(DATA_DIR / "blocking_overlap_analysis.csv", index=False)

print("\n" + "=" * 90)
print("BLOCKING STRATEGY COMPARISON")
print("=" * 90)
print(f"{'Strategy':<28} {'Candidates':>12} {'PC (Recall)':>12} {'RR':>8} {'Precision':>10} {'F1':>8} {'Cands/TP':>10}")
print("-" * 90)

strategy_labels = [
    ("1  Title Prefix",         s1_metrics),
    ("2  Author-Year",          s2_metrics),
    ("3  DOI",                  s3_metrics),
    ("4  Phonetic Author-Year", s4_metrics),
    ("5  Token-Sort Title",     s5_metrics),
    ("6  Hard Union",           s6_metrics),
]

for label, m in strategy_labels:
    print(
        f"{label:<28} "
        f"{m['candidate_pairs']:>12,} "
        f"{m['pair_completeness_PC']:>11.2%} "
        f"{m['reduction_ratio_RR']:>8.2%} "
        f"{m['candidate_precision']:>10.2%} "
        f"{m['f1_candidate_quality']:>8.4f} "
        f"{m['candidates_per_tp']:>10.1f}"
    )

print("-" * 90)
print("\nSOFT SCORING THRESHOLD TRADE-OFF (Strategy 7)")
print(f"{'Min Score':>10} {'Candidates':>12} {'PC (Recall)':>12} {'RR':>8} {'Precision':>10} {'F1':>8}")
print("-" * 56)
for row in threshold_rows:
    print(
        f"{row['min_score_threshold']:>10} "
        f"{row['candidate_pairs']:>12,} "
        f"{row['pair_completeness_PC']:>11.2%} "
        f"{row['reduction_ratio_RR']:>8.2%} "
        f"{row['candidate_precision']:>10.2%} "
        f"{row['f1_candidate_quality']:>8.4f}"
    )

print("\n" + "=" * 90)
print("Output files written to:", DATA_DIR)
for f in sorted(DATA_DIR.glob("blocking_*.csv")):
    print(f"  {f.name}")