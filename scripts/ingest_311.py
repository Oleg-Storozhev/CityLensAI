import time
from pathlib import Path

import psycopg

from citylens.core.config import get_settings

CSV_PATH = Path(__file__).resolve().parents[1] / "data" / "nyc_311_january_2025.csv"

CHUNK_SIZE = 1024 * 1024  # 1 MB

COPY_QUERY = """
COPY staging_requests (
    unique_key,
    created_date,
    closed_date,
    complaint_type,
    descriptor,
    borough,
    agency,
    status,
    incident_zip,
    latitude,
    longitude
)
FROM STDIN
WITH (FORMAT CSV, HEADER TRUE);
"""

INSERT_QUERY = """
INSERT INTO service_requests
SELECT * FROM staging_requests
ON CONFLICT (unique_key) DO NOTHING;
"""


def ingest() -> None:
    settings = get_settings()

    if settings.postgres_password is None:
        raise ValueError("POSTGRES_PASSWORD is required")

    if not CSV_PATH.is_file():
        raise FileNotFoundError(CSV_PATH)

    file_size = CSV_PATH.stat().st_size
    processed_bytes = 0
    start_time = time.monotonic()

    print(f"File: {CSV_PATH.name}", flush=True)
    print(f"Size: {file_size / 1024**2:.2f} MB", flush=True)

    with psycopg.connect(
        host=settings.postgres_host,
        port=settings.postgres_port,
        dbname=settings.postgres_db,
        user=settings.postgres_user,
        password=settings.postgres_password.get_secret_value(),
    ) as conn:
        with conn.cursor() as cursor:
            cursor.execute("""
                CREATE TEMP TABLE staging_requests
                (LIKE service_requests);
            """)

            print("Loading CSV into PostgreSQL...", flush=True)

            with (
                CSV_PATH.open("rb") as file,
                cursor.copy(COPY_QUERY) as copy,
            ):
                while chunk := file.read(CHUNK_SIZE):
                    copy.write(chunk)

                    processed_bytes += len(chunk)
                    percentage = processed_bytes / file_size * 100

                    print(
                        f"\rTransferred: "
                        f"{processed_bytes / 1024**2:.2f} / "
                        f"{file_size / 1024**2:.2f} MB "
                        f"({percentage:.2f}%)",
                        end="",
                        flush=True,
                    )

            print("\nImporting records...", flush=True)

            cursor.execute(INSERT_QUERY)

            inserted = cursor.rowcount

        conn.commit()

    elapsed = time.monotonic() - start_time

    print("\nIngestion completed.")
    print(f"Inserted records: {inserted:,}")
    print(f"Elapsed time: {elapsed:.2f} seconds")


if __name__ == "__main__":
    ingest()
