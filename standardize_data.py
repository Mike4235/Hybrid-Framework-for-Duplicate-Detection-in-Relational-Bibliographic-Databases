import re
import unicodedata
from pathlib import Path

import pandas as pd


DATA_DIR = Path("duplicate_project_data")
raw_df = pd.read_csv(DATA_DIR / "raw_synthesized.csv")


def strip_accents(text: str) -> str:
    if pd.isna(text):
        return ""
    text = str(text)
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text)
        if not unicodedata.combining(ch)
    )


def normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def normalize_text_basic(text: str) -> str:
    if pd.isna(text):
        return ""
    text = strip_accents(str(text)).lower()
    text = normalize_whitespace(text)
    return text


def normalize_title(title: str) -> str:
    title = normalize_text_basic(title)
    title = title.replace("&", "and")
    title = re.sub(r"[^a-z0-9\s]", " ", title)
    title = normalize_whitespace(title)
    return title


def normalize_author_name(name: str) -> str:
    name = normalize_text_basic(name)
    name = re.sub(r"[.]", "", name)

    if "," in name:
        parts = [p.strip() for p in name.split(",")]
        if len(parts) >= 2:
            last = parts[0]
            first = parts[1]
            name = f"{first} {last}"

    name = re.sub(r"[^a-z0-9\s]", " ", name)
    name = normalize_whitespace(name)
    return name


def normalize_authors(authors: str) -> str:
    if pd.isna(authors) or str(authors).strip() == "":
        return ""

    parts = re.split(r";| and ", str(authors))
    cleaned = []

    for part in parts:
        part = normalize_author_name(part)
        if part:
            cleaned.append(part)

    seen = set()
    final = []
    for a in cleaned:
        if a not in seen:
            seen.add(a)
            final.append(a)

    return "; ".join(final)


def normalize_year(year: str) -> str:
    if pd.isna(year):
        return ""

    year_str = re.sub(r"[^0-9]", "", str(year))

    if year_str == "":
        return ""

    if len(year_str) == 2:
        return f"20{year_str}"

    if len(year_str) >= 4:
        return year_str[:4]

    return year_str


def year_warning(year: str) -> str:
    y = normalize_year(year)
    if y == "":
        return "missing_year"
    if len(re.sub(r"[^0-9]", "", str(year))) == 2:
        return "two_digit_year_normalized"
    return ""


def normalize_doi(doi: str) -> str:
    if pd.isna(doi):
        return ""

    doi = normalize_text_basic(doi)
    doi = doi.replace("https://doi.org/", "")
    doi = doi.replace("http://doi.org/", "")
    doi = doi.replace("doi:", "")
    doi = doi.strip()
    return doi


def doi_warning(doi: str) -> str:
    d = normalize_doi(doi)
    if d == "":
        return "missing_doi"
    return ""


def normalize_venue(venue: str) -> str:
    venue = normalize_text_basic(venue)

    replacements = {
        "j.": "journal",
        "int. conf.": "international conference",
        "trans.": "transactions",
        "&": "and"
    }

    for old, new in replacements.items():
        venue = venue.replace(old, new)

    venue = re.sub(r"[^a-z0-9\s]", " ", venue)
    venue = normalize_whitespace(venue)
    return venue


def normalize_abstract(text: str) -> str:
    text = normalize_text_basic(text)
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    text = normalize_whitespace(text)
    return text


def normalize_source_system(src: str) -> str:
    src = normalize_text_basic(src)
    mapping = {
        "wos": "web of science",
        "webofscience": "web of science",
        "pub med": "pubmed"
    }
    return mapping.get(src, src)


def first_n_tokens(text: str, n: int = 3) -> str:
    tokens = text.split()
    return " ".join(tokens[:n]) if tokens else ""


def first_author(authors: str) -> str:
    if not authors:
        return ""
    return authors.split(";")[0].strip()


# Step 2: Data standardization
std_df = raw_df.copy()

std_df["std_title"] = std_df["title"].apply(normalize_title)
std_df["std_authors"] = std_df["authors"].apply(normalize_authors)
std_df["std_year"] = std_df["year"].apply(normalize_year)
std_df["std_doi"] = std_df["doi"].apply(normalize_doi)
std_df["std_venue"] = std_df["venue"].apply(normalize_venue)
std_df["std_abstract"] = std_df["abstract"].apply(normalize_abstract)
std_df["std_source_system"] = std_df["source_system"].apply(normalize_source_system)

std_df["year_warning"] = std_df["year"].apply(year_warning)
std_df["doi_warning"] = std_df["doi"].apply(doi_warning)

std_df["block_key_title"] = std_df["std_title"].apply(lambda x: first_n_tokens(x, 3))
std_df["block_key_author_year"] = std_df.apply(
    lambda row: f"{first_author(row['std_authors'])}_{row['std_year']}",
    axis=1
)
std_df["block_key_doi"] = std_df["std_doi"]

std_df.to_csv(DATA_DIR / "standardized_data.csv", index=False)

standardized_only = std_df[
    [
        "record_id",
        "entity_id",
        "std_title",
        "std_authors",
        "std_year",
        "std_venue",
        "std_doi",
        "std_source_system",
        "std_abstract",
        "year_warning",
        "doi_warning",
        "block_key_title",
        "block_key_author_year",
        "block_key_doi",
    ]
].copy()

standardized_only.to_csv(DATA_DIR / "standardized_only.csv", index=False)

report = pd.DataFrame({
    "metric": [
        "total_records",
        "missing_doi_count",
        "two_digit_year_normalized_count",
        "empty_title_after_cleaning",
        "empty_authors_after_cleaning",
        "unique_title_blocks",
        "unique_author_year_blocks",
        "unique_doi_blocks_nonempty"
    ],
    "value": [
        len(std_df),
        int((std_df["doi_warning"] == "missing_doi").sum()),
        int((std_df["year_warning"] == "two_digit_year_normalized").sum()),
        int((std_df["std_title"] == "").sum()),
        int((std_df["std_authors"] == "").sum()),
        int(std_df["block_key_title"].nunique()),
        int(std_df["block_key_author_year"].nunique()),
        int(std_df.loc[std_df["block_key_doi"].fillna("") != "", "block_key_doi"].nunique())
    ]
})

report.to_csv(DATA_DIR / "standardization_report.csv", index=False)

print("Created:")
print(DATA_DIR / "standardized_data.csv")
print(DATA_DIR / "standardized_only.csv")
print(DATA_DIR / "standardization_report.csv")

print("\nStandardization report:")
print(report.to_string(index=False))
