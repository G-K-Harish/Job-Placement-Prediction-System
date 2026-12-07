import getpass
from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.dialects.mysql import DOUBLE, INTEGER, VARCHAR
from sqlalchemy.types import Float

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
CSV_PATH = BASE_DIR / "data" / "processed" / "HR_Job_Placement_Cleaned.csv"

DATABASE = "job_placement_db"
TABLE = "candidates"

# Read dataset
df = pd.read_csv(CSV_PATH)

print(f"Dataset shape: {df.shape}")

if df.shape != (50000, 26):
    raise ValueError(
        f"Unexpected dataset shape: {df.shape}. "
        "Expected (50000, 26)."
    )

# Ask for MySQL credentials without displaying the password
username = input("MySQL username [root]: ").strip() or "root"
password = getpass.getpass("MySQL password: ")

# Connect to the existing database
engine = create_engine(
    f"mysql+mysqlconnector://{username}:{password}"
    f"@localhost:3306/{DATABASE}",
    pool_pre_ping=True
)

# Explicit MySQL column types
column_types = {
    "age_years": INTEGER(),
    "gender": VARCHAR(20),
    "ssc_percentage": DOUBLE(),
    "hsc_percentage": DOUBLE(),
    "degree_percentage": DOUBLE(),
    "degree_specialization": VARCHAR(100),
    "technical_score": DOUBLE(),
    "aptitude_score": DOUBLE(),
    "communication_score": DOUBLE(),
    "skills_match_percentage": DOUBLE(),
    "certifications_count": INTEGER(),
    "internship_experience": VARCHAR(10),
    "years_of_experience": INTEGER(),
    "career_switch_willingness": VARCHAR(30),
    "relevant_experience": VARCHAR(30),
    "previous_ctc_lpa": DOUBLE(),
    "expected_ctc_lpa": DOUBLE(),
    "company_tier": VARCHAR(20),
    "job_role_match": VARCHAR(30),
    "competition_level": VARCHAR(20),
    "bond_requirement": VARCHAR(30),
    "notice_period_days": DOUBLE(),
    "layoff_history": VARCHAR(20),
    "employment_gap_months": DOUBLE(),
    "relocation_willingness": VARCHAR(30),
    "status": VARCHAR(30),
}

# Load the data in batches
print("\nLoading records into MySQL...")

df.to_sql(
    name=TABLE,
    con=engine,
    if_exists="replace",
    index=False,
    dtype=column_types,
    chunksize=1000,
    method="multi"
)

# Verify database records
with engine.connect() as connection:
    row_count = connection.execute(
        text(f"SELECT COUNT(*) FROM `{TABLE}`")
    ).scalar_one()

    print("\nDatabase verification")
    print("---------------------")
    print(f"CSV records:      {len(df)}")
    print(f"MySQL records:    {row_count}")

    print("\nSample database records:")
    result = connection.execute(
        text(
            f"SELECT age_years, gender, "
            f"technical_score, status "
            f"FROM `{TABLE}` LIMIT 5"
        )
    )

    for row in result:
        print(row)

if row_count != len(df):
    raise RuntimeError(
        "Record count mismatch. Check the MySQL table."
    )

print("\nSUCCESS: All records loaded and verified.")

engine.dispose()
