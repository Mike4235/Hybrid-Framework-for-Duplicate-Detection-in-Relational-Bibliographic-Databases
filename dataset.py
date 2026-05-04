import random
import itertools
from pathlib import Path

import pandas as pd


# -------------------------------------------------
# Configuration
# -------------------------------------------------
RANDOM_SEED = 42
N_ENTITIES = 110

# Distribution of duplicate variants:
# 25 entities -> no duplicate
# 40 entities -> one extra duplicate
# 45 entities -> two extra duplicates
#
# Total raw records = 25*1 + 40*2 + 45*3 = 240
NO_DUP_COUNT = 25
ONE_DUP_COUNT = 40
TWO_DUP_COUNT = 45

OUTPUT_DIR = Path("duplicate_project_data")
OUTPUT_DIR.mkdir(exist_ok=True)

random.seed(RANDOM_SEED)


# -------------------------------------------------
# Synthetic vocabulary
# -------------------------------------------------
TITLE_WORDS_1 = [
    "Adaptive", "Hybrid", "Efficient", "Robust", "Scalable", "Practical",
    "Context-Aware", "Automatic", "Reliable", "Modern", "Intelligent", "Fast"
]

TITLE_WORDS_2 = [
    "Duplicate Detection", "Record Linkage", "Entity Resolution",
    "Data Cleaning", "Bibliographic Matching", "Data Integration",
    "Metadata Harmonization", "Similarity Scoring", "Blocking Strategy",
    "Deduplication Framework", "Canonical Record Generation"
]

TITLE_WORDS_3 = [
    "for Digital Libraries", "in Relational Databases", "for Literature Search",
    "in Research Repositories", "for Reference Management", "Across Data Sources",
    "with Hybrid Similarity", "Using Normalized Fields", "for Scholarly Metadata",
    "with Blocking and Scoring"
]

VENUES = [
    "Journal of Data Systems",
    "International Conference on Database Systems",
    "Information Quality Review",
    "Transactions on Data Engineering",
    "Systems and Methods Journal",
    "Journal of Information Retrieval",
    "Conference on Data Quality and Integration",
]

SOURCE_SYSTEMS = ["Scopus", "Web of Science", "PubMed", "Crossref", "Dimensions"]

FIRST_NAMES = [
    "Connor", "Hannah", "Justin", "Qingyu", "David", "Ting", "Matt", "Karin",
    "Sarah", "Ava", "Noah", "Emma", "Liam", "Mia", "Olivia", "Sophia",
    "James", "Lucas", "Daniel", "Amelia", "Grace", "Ethan", "Aria", "Henry"
]

LAST_NAMES = [
    "Forbes", "Greenwood", "Clark", "Chen", "Zobel", "Verspoor", "Zhang",
    "Han", "Carter", "Lo", "Jiang", "Smith", "Williams", "Brown", "Taylor",
    "Anderson", "Lee", "Walker", "Hall", "Young", "King", "Scott", "Allen"
]

ABSTRACT_SNIPPETS = [
    "This study evaluates duplicate detection under noisy metadata conditions.",
    "We propose a workflow for standardization, blocking, and similarity scoring.",
    "Results show preprocessing improves downstream duplicate detection quality.",
    "The method compares exact identifiers and fuzzy textual similarity.",
    "Experiments demonstrate the impact of threshold selection on precision and recall.",
    "The analysis highlights the importance of context in duplicate definition.",
    "The framework supports synthetic benchmarking of duplicate-record scenarios.",
    "The study examines duplicate handling in bibliographic repositories.",
]

VENUE_REPLACEMENTS = {
    "Journal": "J.",
    "International Conference": "Int. Conf.",
    "Transactions": "Trans.",
    "and": "&"
}


# -------------------------------------------------
# Base generation functions
# -------------------------------------------------
def make_author_list() -> str:
    n = random.choice([2, 3, 4])
    authors = []
    used = set()

    while len(authors) < n:
        fn = random.choice(FIRST_NAMES)
        ln = random.choice(LAST_NAMES)
        name = (fn, ln)
        if name not in used:
            used.add(name)
            authors.append(f"{fn} {ln}")

    return "; ".join(authors)


def make_title() -> str:
    return f"{random.choice(TITLE_WORDS_1)} {random.choice(TITLE_WORDS_2)} {random.choice(TITLE_WORDS_3)}"


def make_abstract(title: str) -> str:
    return f"{title}. {random.choice(ABSTRACT_SNIPPETS)} {random.choice(ABSTRACT_SNIPPETS)}"


def make_doi(i: int) -> str:
    year_part = 2020 + (i % 6)
    return f"10.1000/dbd.{year_part}.{1000 + i}"


def create_master_clean(n_entities: int) -> pd.DataFrame:
    rows = []

    for i in range(1, n_entities + 1):
        title = make_title()
        authors = make_author_list()
        year = random.randint(2019, 2025)
        venue = random.choice(VENUES)
        doi = make_doi(i)
        source_system = random.choice(SOURCE_SYSTEMS)
        abstract = make_abstract(title)

        rows.append({
            "record_id": f"M{i:03d}",
            "entity_id": f"E{i:03d}",
            "title": title,
            "authors": authors,
            "year": str(year),
            "venue": venue,
            "doi": doi,
            "source_system": source_system,
            "abstract": abstract
        })

    return pd.DataFrame(rows)


# -------------------------------------------------
# Noise injection functions
# -------------------------------------------------
def author_format_variant(authors: str) -> str:
    parts = [a.strip() for a in authors.split(";")]
    out = []

    for name in parts:
        tokens = name.split()
        if len(tokens) >= 2:
            first, last = tokens[0], tokens[-1]
            style = random.choice([
                "last_first_initial",
                "upper",
                "first_last_initial",
                "normal"
            ])

            if style == "last_first_initial":
                out.append(f"{last}, {first[0]}.")
            elif style == "upper":
                out.append(f"{first.upper()} {last.upper()}")
            elif style == "first_last_initial":
                out.append(f"{first} {last[0]}.")
            else:
                out.append(name)
        else:
            out.append(name)

    return "; ".join(out)


def title_variant(title: str) -> str:
    v = title

    ops = random.sample(
        ["lower", "extra_spaces", "punctuation", "swap_words", "typo", "ampersand"],
        k=random.choice([1, 2, 3])
    )

    if "lower" in ops:
        v = v.lower()

    if "extra_spaces" in ops:
        v = "  ".join(v.split())

    if "punctuation" in ops:
        v = v.replace(":", "").replace(",", "").replace("-", " ")

    if "ampersand" in ops:
        v = v.replace(" and ", " & ")

    if "swap_words" in ops:
        words = v.split()
        if len(words) >= 4:
            words[0], words[1] = words[1], words[0]
            v = " ".join(words)

    if "typo" in ops:
        words = v.split()
        idx = random.randrange(len(words))
        if len(words[idx]) > 4:
            words[idx] = words[idx][:-1]
            v = " ".join(words)

    return v


def year_variant(year: str) -> str:
    y = int(year)
    style = random.choice(["same", "same", "two_digit"])
    if style == "two_digit":
        return str(y)[-2:]
    return str(y)


def doi_variant(doi: str) -> str:
    style = random.choice(["same", "same", "upper", "missing"])
    if style == "upper":
        return doi.upper()
    if style == "missing":
        return ""
    return doi


def venue_variant(venue: str) -> str:
    v = venue
    for old, new in VENUE_REPLACEMENTS.items():
        if random.random() < 0.5:
            v = v.replace(old, new)
    return v


def abstract_variant(abstract: str) -> str:
    style = random.choice(["same", "trimmed", "lower"])
    if style == "trimmed":
        return abstract[:max(70, len(abstract) // 2)]
    if style == "lower":
        return abstract.lower()
    return abstract


def create_noisy_duplicate(row: dict, dup_num: int) -> dict:
    return {
        "record_id": f"R{row['entity_id'][1:]}D{dup_num}",
        "entity_id": row["entity_id"],
        "title": title_variant(row["title"]),
        "authors": author_format_variant(row["authors"]),
        "year": year_variant(row["year"]),
        "venue": venue_variant(row["venue"]),
        "doi": doi_variant(row["doi"]),
        "source_system": random.choice(SOURCE_SYSTEMS),
        "abstract": abstract_variant(row["abstract"]),
    }


# -------------------------------------------------
# Raw synthesized dataset
# -------------------------------------------------
def create_raw_synthesized(master_df: pd.DataFrame) -> pd.DataFrame:
    raw_rows = []

    # Add one base/raw version of every clean entity
    for _, row in master_df.iterrows():
        base = row.to_dict()
        base["record_id"] = f"R{row['entity_id'][1:]}A"
        raw_rows.append(base)

    entity_ids = list(master_df["entity_id"])
    random.shuffle(entity_ids)

    no_dup_entities = entity_ids[:NO_DUP_COUNT]
    one_dup_entities = entity_ids[NO_DUP_COUNT:NO_DUP_COUNT + ONE_DUP_COUNT]
    two_dup_entities = entity_ids[NO_DUP_COUNT + ONE_DUP_COUNT:NO_DUP_COUNT + ONE_DUP_COUNT + TWO_DUP_COUNT]

    # Entities with one extra duplicate
    for entity_id in one_dup_entities:
        row = master_df.loc[master_df["entity_id"] == entity_id].iloc[0].to_dict()
        raw_rows.append(create_noisy_duplicate(row, 1))

    # Entities with two extra duplicates
    for entity_id in two_dup_entities:
        row = master_df.loc[master_df["entity_id"] == entity_id].iloc[0].to_dict()
        raw_rows.append(create_noisy_duplicate(row, 1))
        raw_rows.append(create_noisy_duplicate(row, 2))

    raw_df = pd.DataFrame(raw_rows)
    raw_df = raw_df.sample(frac=1, random_state=RANDOM_SEED).reset_index(drop=True)

    return raw_df


# -------------------------------------------------
# Gold truth pair generation
# -------------------------------------------------
def create_gold_truth_pairs(raw_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = raw_df.groupby("entity_id")

    all_ids = list(raw_df["record_id"])
    used_pairs = set()

    # Positive duplicate pairs
    for _, group in grouped:
        ids = sorted(group["record_id"].tolist())
        for a, b in itertools.combinations(ids, 2):
            rows.append({
                "record_id_1": a,
                "record_id_2": b,
                "is_duplicate": 1
            })
            used_pairs.add((a, b))

    positive_count = len(rows)

    # Negative pairs
    negative_target = max(positive_count, 250)
    attempts = 0

    while len(rows) < positive_count + negative_target and attempts < 25000:
        a, b = sorted(random.sample(all_ids, 2))
        ent_a = raw_df.loc[raw_df["record_id"] == a, "entity_id"].iloc[0]
        ent_b = raw_df.loc[raw_df["record_id"] == b, "entity_id"].iloc[0]

        if ent_a != ent_b and (a, b) not in used_pairs:
            rows.append({
                "record_id_1": a,
                "record_id_2": b,
                "is_duplicate": 0
            })
            used_pairs.add((a, b))

        attempts += 1

    return pd.DataFrame(rows)


# -------------------------------------------------
# Run everything
# -------------------------------------------------
if NO_DUP_COUNT + ONE_DUP_COUNT + TWO_DUP_COUNT != N_ENTITIES:
    raise ValueError("Duplicate-count distribution must sum to N_ENTITIES.")

master_clean = create_master_clean(N_ENTITIES)
raw_synthesized = create_raw_synthesized(master_clean)
gold_truth_pairs = create_gold_truth_pairs(raw_synthesized)

master_clean.to_csv(OUTPUT_DIR / "master_clean.csv", index=False)
raw_synthesized.to_csv(OUTPUT_DIR / "raw_synthesized.csv", index=False)
gold_truth_pairs.to_csv(OUTPUT_DIR / "gold_truth_pairs.csv", index=False)

summary = pd.DataFrame({
    "metric": [
        "master_clean_records",
        "raw_synthesized_records",
        "gold_truth_pairs_total",
        "gold_truth_positive_pairs",
        "gold_truth_negative_pairs",
        "entities_with_no_duplicate",
        "entities_with_one_duplicate",
        "entities_with_two_duplicates"
    ],
    "value": [
        len(master_clean),
        len(raw_synthesized),
        len(gold_truth_pairs),
        int((gold_truth_pairs["is_duplicate"] == 1).sum()),
        int((gold_truth_pairs["is_duplicate"] == 0).sum()),
        NO_DUP_COUNT,
        ONE_DUP_COUNT,
        TWO_DUP_COUNT
    ]
})

summary.to_csv(OUTPUT_DIR / "dataset_generation_summary.csv", index=False)

print("Created:")
print(OUTPUT_DIR / "master_clean.csv")
print(OUTPUT_DIR / "raw_synthesized.csv")
print(OUTPUT_DIR / "gold_truth_pairs.csv")
print(OUTPUT_DIR / "dataset_generation_summary.csv")

print("\nDataset generation summary:")
print(summary.to_string(index=False))

print("\nSample raw synthesized records:")
print(raw_synthesized.head(10).to_string(index=False))
