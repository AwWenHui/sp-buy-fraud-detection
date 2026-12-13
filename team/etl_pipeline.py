# clean csv data and load it into mysql
import argparse
import os
import ssl
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
from config import get_rds_config, get_etl_config

# columns for each mysql table
FIELDS = {
    "customers": [
        "country_code",
        "customer_id",
        "mobile_verified",
        "num_orders_last_50days",
        "num_cancelled_orders_last_50days",
        "num_refund_orders_last_50days",
        "total_payment_last_50days",
        "num_associated_customers",
        "first_order_datetime",
    ],
    "orders": [
        "country_code",
        "order_id",
        "collect_type",
        "payment_method",
        "order_value",
        "num_items_ordered",
        "refund_value",
        "order_date",
    ],
    "labels": [
        "country_code",
        "order_id",
        "customer_id",
        "is_fraud",
    ],
}

# combine country code with this id to identify each row
KEY = {
    "customers": "customer_id",
    "orders": "order_id",
    "labels": "order_id",
}


def number(series, integer=False):
    # convert invalid numbers to missing values
    values = pd.to_numeric(series, errors="coerce")
    values = values.where(np.isfinite(values))

    if integer:
        # keep whole numbers within the mysql integer range
        fits_mysql_int = values.between(-2147483648, 2147483647)
        is_whole_number = values % 1 == 0
        values = values.where(fits_mysql_int & is_whole_number)
        return values.astype("Int64")

    return values


def clean_customers(frame):
    # convert verification values to 1 or 0
    verification_values = {
        "true": 1,
        "yes": 1,
        "1": 1,
        "false": 0,
        "no": 0,
        "0": 0,
    }

    frame["mobile_verified"] = (
        frame["mobile_verified"]
        .str.lower()
        .map(verification_values)
        .astype("Int64")
    )

    # convert customer counts to whole numbers
    for col in frame:
        if col.startswith("num_"):
            frame[col] = number(frame[col], integer=True)

    frame["total_payment_last_50days"] = number(
        frame["total_payment_last_50days"]
    )

    # standardise the first order date and time
    dates = pd.to_datetime(
        frame["first_order_datetime"], format="mixed", errors="coerce"
    )
    frame["first_order_datetime"] = dates.dt.strftime("%Y-%m-%d %H:%M:%S")


def clean_orders(frame):
    # standardise payment and collection types
    frame["payment_method"] = frame["payment_method"].str.lower().fillna("unknown")
    frame["collect_type"] = frame["collect_type"].str.lower()

    for col in ("order_value", "refund_value"):
        frame[col] = number(frame[col])

    # use the historical median of 2 for every batch.
    item_median = get_etl_config()["item_count_median"]
    if not 1 <= item_median <= 2147483647:
        raise ValueError("ITEM_COUNT_MEDIAN must be a positive MySQL integer.")

    items = number(frame["num_items_ordered"], integer=True)
    missing_items = int(items.isna().sum())
    frame["num_items_ordered"] = items.fillna(item_median)

    if missing_items:
        print(f"orders: filled {missing_items:,} item counts with {item_median}")

    # standardise the order date
    dates = pd.to_datetime(frame["order_date"], format="mixed", errors="coerce")
    frame["order_date"] = dates.dt.strftime("%Y-%m-%d")


def extract_and_clean(table, source):
    # read as text to keep leading zeros in ids
    frame = pd.read_csv(source, dtype="string", keep_default_na=False)
    frame.columns = frame.columns.str.strip()

    # check for missing columns
    for column in FIELDS[table]:
        if column not in frame.columns:
            raise ValueError(f"{table}: missing column {column}")

    frame = frame[FIELDS[table]].copy()
    original_count = len(frame)

    # trim spaces and mark empty values as missing
    for col in frame:
        frame[col] = frame[col].str.strip().replace("", pd.NA)

    frame["country_code"] = frame["country_code"].str.upper()

    # check country codes and ids
    valid = frame["country_code"].str.fullmatch("[A-Z]{2}", na=False)
    for col in ("customer_id", "order_id"):
        if col in frame:
            valid_id = frame[col].str.len().between(1, 64).fillna(False)
            valid = valid & valid_id

    # accept only fraud labels of 0 or 1
    if table == "labels":
        frame["is_fraud"] = number(frame["is_fraud"], integer=True)
        valid = valid & frame["is_fraud"].isin([0, 1])

    rejected = int((~valid).sum())
    frame = frame.loc[valid].copy()

    if table == "customers":
        clean_customers(frame)
    elif table == "orders":
        clean_orders(frame)

    # remove exact duplicates
    before = len(frame)
    frame = frame.drop_duplicates()
    duplicate_count = before - len(frame)

    # exact duplicates were already removed.
    # repeated keys now mean that two rows in the same CSV disagree on at least one value.
    keys = ["country_code", KEY[table]]
    conflicts = frame.duplicated(keys, keep=False)

    if conflicts.any():
        affected = frame.loc[conflicts, keys].drop_duplicates()
        examples = affected.head(3).to_dict("records")
        raise ValueError(
            f"{table}: {len(affected):,} keys have conflicting rows "
            f"in this CSV. Example keys: {examples}"
        )

    # show the cleaning results
    print(
        f"{table}: read={original_count:,}, rejected={rejected:,}, "
        f"exact duplicates={duplicate_count:,}, ready={len(frame):,}"
    )

    missing_counts = frame.isna().sum()
    print("  Missing after cleaning:", missing_counts[missing_counts > 0].to_dict())

    return frame

def separate_unmatched_labels(cursor):
    # Check against existing RDS records and records loaded in this batch.
    parent_check = """
        FROM stage_labels AS src
        LEFT JOIN orders AS o
          ON o.country_code = src.country_code
         AND o.order_id = src.order_id
        LEFT JOIN customers AS c
          ON c.country_code = src.country_code
         AND c.customer_id = src.customer_id
        WHERE o.order_id IS NULL OR c.customer_id IS NULL
    """

    cursor.execute(
        """
        SELECT src.country_code, src.order_id, src.customer_id, src.is_fraud,
               o.order_id IS NULL AS missing_order,
               c.customer_id IS NULL AS missing_customer
        """ + parent_check
    )
    unmatched = cursor.fetchall()

    if not unmatched:
        return 0

    report = pd.DataFrame(
        list(unmatched),
        columns=FIELDS["labels"] + ["missing_order", "missing_customer"],
    )

    report_dir = Path(get_etl_config()["report_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)

    # Save the affected rows for retry before removing them from staging.
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="",
        prefix="unmatched_labels_",
        suffix=".csv",
        dir=report_dir,
        delete=False,
    ) as output:
        report.to_csv(output, index=False)
        report_path = output.name

    # delete unmatched labels using their primary keys
    keys = [(row[0], row[1]) for row in unmatched]

    placeholders = ", ".join(["(%s, %s)"] * len(keys))
    params = [value for key in keys for value in key]

    cursor.execute(
        f"DELETE FROM stage_labels "
        f"WHERE (country_code, order_id) IN ({placeholders})",
        params
    )

    if cursor.rowcount != len(report):
        raise ValueError("labels: unmatched row count changed during loading.")

    print(f"labels: saved {len(report):,} unmatched rows to {report_path}")
    return len(report)

def bulk_load(cursor, stage, frame, names):
    # format values for MySQL bulk loading
    def format_value(value):
        if pd.isna(value):
            return r"\N"

        return (
            str(value)
            .replace("\\", "\\\\")
            .replace("\t", "\\t")
            .replace("\n", "\\n")
            .replace("\r", "\\r")
            .replace("\x00", "\\0")
        )

    temp_path = None
    file_start = perf_counter()

    try:
        # create temporary cleaned data file
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            suffix=".tsv",
            delete=False
        ) as temp:
            temp_path = temp.name

            for row in frame.itertuples(index=False, name=None):
                temp.write(
                    "\t".join(format_value(value) for value in row)
                    + "\n"
                )

        # bulk load into staging table
        print(f"{stage}: TSV generation took {perf_counter() - file_start:.2f}s")
        upload_start = perf_counter()

        cursor.execute(
            f"""
            LOAD DATA LOCAL INFILE %s
            INTO TABLE {stage}
            CHARACTER SET utf8mb4
            FIELDS TERMINATED BY '\\t'
            ESCAPED BY '\\\\'
            LINES TERMINATED BY '\\n'
            ({names})
            """,
            (temp_path,)
        )

        loaded = cursor.rowcount
        print(f"{stage}: MySQL bulk upload took {perf_counter() - upload_start:.2f}s")

        # check for MySQL warnings
        cursor.execute("SHOW COUNT(*) WARNINGS")
        warning_count = cursor.fetchone()[0]

        if warning_count:
            raise ValueError(
                f"{stage}: bulk loading produced {warning_count} warnings."
            )

        if loaded != len(frame):
            raise ValueError(
                f"{stage}: expected {len(frame)} rows, loaded {loaded}."
            )

    finally:
        # remove temporary file
        if temp_path:
            Path(temp_path).unlink(missing_ok=True)


def load_and_verify(cursor, table, frame):
    keys = ["country_code", KEY[table]]
    columns = FIELDS[table]
    names = ", ".join(columns)
    stage = "stage_" + table

    # check the primary key before loading
    cursor.execute(f"SHOW INDEX FROM {table} WHERE Key_name = 'PRIMARY'")
    index_rows = sorted(cursor.fetchall(), key=lambda row: row[3])
    actual_key = [row[4] for row in index_rows]

    if actual_key != keys:
        raise ValueError(f"{table}: expected primary key {keys}, found {actual_key}.")

    # load incoming rows into a temporary table
    cursor.execute(f"CREATE TEMPORARY TABLE {stage} LIKE {table}")

    # bulk load cleaned records into staging table
    stage_start = perf_counter()

    bulk_load(cursor, stage, frame, names)

    print(f"{table}: staging insertion took {perf_counter() - stage_start:.2f}s")

    expected = len(frame)
    if table == "labels":
        unmatched_start = perf_counter()
        expected -= separate_unmatched_labels(cursor)
        print(f"Labels unmatched checking took {perf_counter() - unmatched_start:.2f}s")

    # compare records using primary keys
    same_key = " AND ".join(
        f"dst.{key}=src.{key}" for key in keys
    )

    # compare stored values, treating two nulls as equal
    same_values = " AND ".join(
        f"dst.{col} <=> src.{col}" for col in columns
    )

    # prepare update statements
    updates = []

    for column in columns:
        if column not in keys:
            updates.append(f"{column}=src.{column}")

    changes = ", ".join(updates)

    # only insert new records or update changed records
    upsert_start = perf_counter()

    source_names = ", ".join(
        f"src.{column}" for column in columns
    )

    cursor.execute(
        f"INSERT INTO {table} ({names}) "
        f"SELECT {source_names} FROM {stage} AS src "
        f"LEFT JOIN {table} AS dst ON {same_key} "
        f"WHERE dst.{keys[-1]} IS NULL "
        f"OR NOT ({same_values}) "
        f"ON DUPLICATE KEY UPDATE {changes}"
    )

    print(f"{table}: upsert took {perf_counter() - upsert_start:.2f}s")

    # verify all valid incoming records
    verify_start = perf_counter()

    cursor.execute(
        f"SELECT COUNT(*) FROM {stage} src "
        f"JOIN {table} dst ON {same_key} "
        f"WHERE {same_values}"
    )

    matched = cursor.fetchone()[0]

    print(f"{table}: verification took {perf_counter() - verify_start:.2f}s")

    if matched != expected:
        raise ValueError(
            f"{table}: verified {matched:,} of {expected:,} rows."
        )

    print(f"{table}: verified {matched:,} stored rows")


def main():
    # use the base files unless new paths or urls are given
    parser = argparse.ArgumentParser(
        description="Clean customer, order and label CSVs and load them into AWS RDS MySQL."
    )

    parser.add_argument("--customers", default="data/customers_base.csv")
    parser.add_argument("--orders", default="data/orders_base.csv")
    parser.add_argument("--labels", default="data/labels_base.csv")
    parser.add_argument("--dry-run", action="store_true", help="Clean locally and skip RDS")
    parser.add_argument("--skip-retraining", action="store_true",
                        help="Benchmark ETL only without starting model retraining")
    parser.add_argument("--extract-workers", type=int, choices=[1, 2, 3], default=1,
                        help="Number of concurrent CSV extraction and cleaning workers")

    args = parser.parse_args()
    started = perf_counter()

    # extract and clean the incoming files
    extract_start = perf_counter()

    sources = [
        ("customers", args.customers),
        ("orders", args.orders),
        ("labels", args.labels)
    ]

    # extract and clean datasets concurrently
    if args.extract_workers > 1:

        with ThreadPoolExecutor(max_workers=args.extract_workers) as executor:

            futures = [
                executor.submit(extract_and_clean, table, source)
                for table, source in sources
            ]

            customers, orders, labels = [
                future.result() for future in futures
            ]

    else:

        # extract datasets sequentially for runtime comparison
        customers, orders, labels = [
            extract_and_clean(table, source)
            for table, source in sources
        ]

    print(f"CSV extraction and cleaning took {perf_counter() - extract_start:.2f}s")

    # stop after cleaning for a dry run
    if args.dry_run:
        print(f"Dry run passed in {perf_counter() - started:.2f}s.")
        return

    # connect to rds using centralised configuration
    import pymysql

    rds_config = get_rds_config()

    # establish a secure connection using the RDS certificate
    tls = ssl.create_default_context(cafile=rds_config["ca"])

    connection = pymysql.connect(
        host=rds_config["host"],
        port=rds_config["port"],
        user=rds_config["user"],
        database=rds_config["database"],
        password=rds_config["password"],
        ssl=tls,
        local_infile=True,
        autocommit=False,
        charset="utf8mb4",
    )

    try:
        with connection.cursor() as cursor:

            # verify secure database connection
            cursor.execute("SHOW SESSION STATUS LIKE 'Ssl_cipher'")
            cipher = cursor.fetchone()[1]

            cursor.execute("SHOW SESSION STATUS LIKE 'Ssl_version'")
            tls_version = cursor.fetchone()[1]

            if not cipher:
                raise RuntimeError("RDS connection is not encrypted.")

            print(f"Secure RDS connection: {tls_version}, {cipher}")

            start = perf_counter()
            load_and_verify(cursor, "customers", customers)
            print(f"Customers loading time: {perf_counter() - start:.2f}s")

            start = perf_counter()
            load_and_verify(cursor, "orders", orders)
            print(f"Orders loading time: {perf_counter() - start:.2f}s")

            start = perf_counter()
            load_and_verify(cursor, "labels", labels)
            print(f"Labels loading time: {perf_counter() - start:.2f}s")

        # save changes after all three tables pass
        connection.commit()

        print(
            f"All three tables verified and committed in "
            f"{perf_counter() - started:.1f} seconds."
        )

    except Exception:

        # undo the batch if any table fails
        connection.rollback()
        raise

    finally:
        connection.close()

    # trigger retraining only after successful ETL
    print(f"\nETL completed successfully in {perf_counter() - started:.2f}s!")

    # skip retraining when benchmarking ETL separately
    if args.skip_retraining:
        print("Model retraining skipped for ETL benchmarking.")
        return

    # release cleaned datasets before retrieving training data
    del customers, orders, labels

    print("Starting model retraining...")
    retraining_start = perf_counter()

    try:
        from coding.model_retraining import retraining_pipeline

        retraining_pipeline()

    finally:

        # measure retraining and total pipeline execution time
        print(f"Retraining elapsed: {perf_counter() - retraining_start:.2f}s")
        print(f"Total pipeline elapsed: {perf_counter() - started:.2f}s")

    print("\nModel retraining completed!")


if __name__ == "__main__":
    main()