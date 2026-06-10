import pandas as pd
import os
from config import LOOKUP_DIR, CSV_PATH, MAX_RECORDS

_country_df = pd.read_csv(os.path.join(LOOKUP_DIR, "country_clean.csv"))
_univ_df = pd.read_csv(os.path.join(LOOKUP_DIR, "university_clean.csv"))

COUNTRIES = _country_df.set_index("ID_Country").to_dict("index")
UNIVERSITIES = _univ_df.set_index("ID_University")["UniversityName"].to_dict()

print("Loading junction tables...")
RA_DF = pd.read_csv(os.path.join(LOOKUP_DIR, "positions_researchareas.csv"))
PT_DF = pd.read_csv(os.path.join(LOOKUP_DIR, "job_positiontype.csv"))

PRIORITY_IDS = set(RA_DF["ID"].unique())
RA_MAP = RA_DF.groupby("ID")["ID_ResearchArea"].apply(list).to_dict()
PT_MAP = PT_DF.groupby("ID")["ID_PositionType"].apply(list).to_dict()

print(f"Priority IDs (with research area): {len(PRIORITY_IDS):,}")


def build_payload(row: pd.Series) -> dict:
    job_id = str(row.get("ID", ""))
    country_code = str(row.get("ID_Country", ""))
    country_info = COUNTRIES.get(country_code, {})
    abstract = str(row.get("Abstract", ""))[:500]

    return {
        "id": job_id,
        "job_title": str(row.get("JobTitle", ""))[:300],
        "country_code": country_code,
        "country_name": country_info.get("CountryName", country_code),
        "continent_code": country_info.get("continent_code", ""),
        "university_name": UNIVERSITIES.get(str(row.get("ID_University", "")), ""),
        "position_types": PT_MAP.get(job_id, [str(row.get("ID_Position", ""))]),
        "research_areas": RA_MAP.get(job_id, []),
        "year": int(row["Year"]) if pd.notna(row.get("Year")) else 0,
        "month": int(row["Month"]) if pd.notna(row.get("Month")) else 0,
        "contract_type": str(row.get("ContractType", "")),
        "working_time": str(row.get("WorkingTime", "")),
        "salary": str(row.get("Salary", ""))[:150],
        "deadline": str(row.get("Deadline", "")),
        "original_link": str(row.get("OriginalLink", "")),
        "abstract": abstract,
    }


def iter_records_prioritized(csv_path: str, chunk_size: int = 500):
    indexed_ids = set()
    total = 0

    print("Pass 1: Indexing jobs with research areas...")
    for chunk in pd.read_csv(csv_path, chunksize=chunk_size, low_memory=False):
        for _, row in chunk.iterrows():
            if total >= MAX_RECORDS:
                return
            job_id = str(row.get("ID", ""))
            if job_id not in PRIORITY_IDS or job_id in indexed_ids:
                continue
            text_for_rag = str(row.get("text_for_rag", "")).strip()
            if not text_for_rag or len(text_for_rag) < 50:
                continue
            indexed_ids.add(job_id)
            total += 1
            yield (text_for_rag, build_payload(row))

    print(f"Pass 1 done: {total:,} records")
    remaining = MAX_RECORDS - total

    if remaining > 0:
        print(f"Pass 2: Adding {remaining:,} more recent records...")
        for chunk in pd.read_csv(csv_path, chunksize=chunk_size, low_memory=False):
            year_col = chunk.get("Year", pd.Series([0] * len(chunk)))
            chunk = chunk[year_col.fillna(0).astype(int) >= 2023]
            for _, row in chunk.iterrows():
                if total >= MAX_RECORDS:
                    return
                job_id = str(row.get("ID", ""))
                if job_id in indexed_ids:
                    continue
                text_for_rag = str(row.get("text_for_rag", "")).strip()
                if not text_for_rag or len(text_for_rag) < 50:
                    continue
                indexed_ids.add(job_id)
                total += 1
                yield (text_for_rag, build_payload(row))

    print(f"Pass 2 done. Total: {total:,} records")
