import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
import duckdb
ROOT = Path(__file__).resolve().parent
PERIODIC_FILE = ROOT / "intermediate/vitals/vital_periodic.parquet"
NURSE_FILE = ROOT / "intermediate/nurse_measurements/temperature_raw.parquet"
COHORT_FILE = ROOT / "results/cohort_labels_eligibility.parquet"
OUTPUT_DIR = ROOT / "intermediate/temperature"
OUTPUT_FILE = OUTPUT_DIR / "temperature_harmonized.parquet"
REPORT_FILE = ROOT / "results/temperature_harmonization.json"
SUCCESS_FILE = ROOT / "results/temperature_harmonization_success.txt"
EXPECTED_STAYS = 197811
PAIR_TOLERANCE = 0.2
EXPECTED_HASHES = {
    PERIODIC_FILE: "8560998bbe2d7d6d11f76b31e38838873185698de126293544bd1ac54aea77a7",
    NURSE_FILE: "6f2365d631bdb62420fe1fa331f0307565d935a85193debdf99b1815b99ddacd",
    COHORT_FILE: "ebbee8e7369aa6b75af0a23ceba2045b7c834353bd6366c4bccb90c1337171e1"
}
def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()
def verify_inputs():
    for path, expected in EXPECTED_HASHES.items():
        if sha256_file(path) != expected:
            raise RuntimeError(f"Input checksum mismatch: {path}")
    print("Input integrity: PASS")
def query_records(connection, sql):
    result = connection.execute(sql)
    columns = [column[0] for column in result.description]
    return [dict(zip(columns, row)) for row in result.fetchall()]
def create_cohort(connection):
    connection.read_parquet(str(COHORT_FILE)).create_view("cohort_raw")
    connection.execute("""
        CREATE TEMP TABLE eligible_cohort AS
        SELECT patientunitstayid AS stay_id,
               unitdischargeoffset AS discharge_offset
        FROM cohort_raw
        WHERE age_missing_flag = 0
          AND age_invalid_flag = 0
          AND unit_los_invalid_flag = 0
          AND unitdischargeoffset > 0
    """)
    rows, unique_stays = connection.execute("SELECT COUNT(*), COUNT(DISTINCT stay_id) FROM eligible_cohort").fetchall()[0]
    if rows != EXPECTED_STAYS or unique_stays != EXPECTED_STAYS:
        raise RuntimeError("Eligible cohort mismatch")
    print(f"Eligible ICU stays: {rows:,}")
def create_periodic_temperature(connection):
    connection.read_parquet(str(PERIODIC_FILE)).create_view("periodic_raw")
    connection.execute("""
        CREATE TEMP TABLE periodic_classified AS
        SELECT p.patientunitstayid AS stay_id,
               p.observationoffset AS measurement_offset,
               p.observationoffset AS availability_offset,
               p.Temperature AS raw_value,
               CASE
                   WHEN NOT isfinite(p.Temperature) THEN 'invalid'
                   WHEN p.Temperature BETWEEN 25 AND 45 THEN 'retained_celsius'
                   WHEN p.Temperature BETWEEN 77 AND 113 THEN 'converted_fahrenheit'
                   ELSE 'outside_ranges'
               END AS treatment
        FROM periodic_raw p
        INNER JOIN eligible_cohort c
            ON p.patientunitstayid = c.stay_id
        WHERE p.Temperature IS NOT NULL
          AND p.observationoffset >= 0
          AND p.observationoffset < c.discharge_offset
    """)
    connection.execute("""
        CREATE TEMP TABLE periodic_valid AS
        SELECT stay_id, measurement_offset, availability_offset,
               CASE
                   WHEN treatment = 'retained_celsius' THEN raw_value
                   WHEN treatment = 'converted_fahrenheit' THEN (raw_value - 32) / 1.8
               END AS temperature_c,
               'periodic' AS source,
               treatment
        FROM periodic_classified
        WHERE treatment IN ('retained_celsius', 'converted_fahrenheit')
    """)
    print("Periodic temperature classification: COMPLETE")
def create_nurse_temperature(connection):
    connection.read_parquet(str(NURSE_FILE)).create_view("nurse_raw")
    connection.execute("""
        CREATE TEMP TABLE nurse_measurements AS
        SELECT CAST(n.patientunitstayid AS BIGINT) AS stay_id,
               CAST(n.nursingchartoffset AS BIGINT) AS measurement_offset,
               CAST(n.nursingchartentryoffset AS BIGINT) AS entry_offset,
               GREATEST(CAST(n.nursingchartoffset AS BIGINT), CAST(n.nursingchartentryoffset AS BIGINT)) AS availability_offset,
               CASE
                   WHEN n.nursingchartcelltypevalname = 'Temperature (C)' THEN 'C'
                   ELSE 'F'
               END AS unit,
               TRY_CAST(n.nursingchartvalue AS DOUBLE) AS value
        FROM nurse_raw n
        INNER JOIN eligible_cohort c
            ON CAST(n.patientunitstayid AS BIGINT) = c.stay_id
        WHERE n.nursingchartcelltypevalname IN ('Temperature (C)', 'Temperature (F)')
          AND CAST(n.nursingchartoffset AS BIGINT) >= 0
          AND CAST(n.nursingchartoffset AS BIGINT) < c.discharge_offset
          AND GREATEST(CAST(n.nursingchartoffset AS BIGINT), CAST(n.nursingchartentryoffset AS BIGINT)) < c.discharge_offset
    """)
    invalid = connection.execute("SELECT COUNT(*) FROM nurse_measurements WHERE value IS NULL OR NOT isfinite(value)").fetchall()[0][0]
    if invalid:
        raise RuntimeError(f"Invalid nursing temperature values: {invalid}")
    connection.execute("""
        CREATE TEMP TABLE nurse_groups AS
        SELECT stay_id, measurement_offset, entry_offset,
               availability_offset,
               COUNT(*) FILTER (WHERE unit = 'C') AS c_count,
               COUNT(*) FILTER (WHERE unit = 'F') AS f_count,
               COUNT(DISTINCT value) FILTER (WHERE unit = 'C') AS c_distinct,
               COUNT(DISTINCT value) FILTER (WHERE unit = 'F') AS f_distinct,
               MIN(value) FILTER (WHERE unit = 'C') AS c_value,
               MIN(value) FILTER (WHERE unit = 'F') AS f_value
        FROM nurse_measurements
        GROUP BY stay_id, measurement_offset, entry_offset, availability_offset
    """)
    connection.execute("""
        CREATE TEMP TABLE nurse_classified AS
        SELECT *,
               ROUND(ABS(f_value - (1.8 * c_value + 32)), 9) AS residual,
               CASE
                   WHEN c_distinct > 1 OR f_distinct > 1 THEN 'ambiguous_group'
                   WHEN c_distinct = 1 AND f_distinct = 1 THEN
                       CASE
                           WHEN ROUND(ABS(f_value - (1.8 * c_value + 32)), 9) > ? THEN 'conflicting_pair'
                           WHEN c_value BETWEEN 25 AND 45 AND f_value BETWEEN 77 AND 113 THEN 'paired_celsius'
                           WHEN c_value BETWEEN 77 AND 113 AND f_value BETWEEN 170.6 AND 235.4 THEN 'paired_repeated_conversion'
                           ELSE 'outside_ranges'
                       END
                   WHEN c_distinct = 1 AND f_distinct = 0 AND c_value BETWEEN 25 AND 45 THEN 'unmatched_celsius'
                   WHEN c_distinct = 0 AND f_distinct = 1 AND f_value BETWEEN 77 AND 113 THEN 'unmatched_fahrenheit'
                   ELSE 'outside_ranges'
               END AS treatment
        FROM nurse_groups
    """, [PAIR_TOLERANCE])
    connection.execute("""
        CREATE TEMP TABLE nurse_valid AS
        SELECT stay_id, measurement_offset, availability_offset,
               CASE
                   WHEN treatment IN ('paired_celsius', 'unmatched_celsius') THEN c_value
                   WHEN treatment = 'paired_repeated_conversion' THEN (c_value - 32) / 1.8
                   WHEN treatment = 'unmatched_fahrenheit' THEN (f_value - 32) / 1.8
               END AS temperature_c,
               'nurse' AS source,
               treatment
        FROM nurse_classified
        WHERE treatment IN ('paired_celsius', 'paired_repeated_conversion', 'unmatched_celsius', 'unmatched_fahrenheit')
    """)
    print("Nursing temperature classification: COMPLETE")
def combine_sources(connection):
    connection.execute("""
        CREATE TEMP TABLE periodic_groups AS
        SELECT stay_id, measurement_offset, availability_offset,
               MIN(temperature_c) AS temperature_c,
               COUNT(DISTINCT ROUND(temperature_c, 4)) AS distinct_values,
               MIN(treatment) AS treatment
        FROM periodic_valid
        GROUP BY stay_id, measurement_offset, availability_offset
    """)
    connection.execute("""
        CREATE TEMP TABLE periodic_selected AS
        SELECT stay_id, measurement_offset, availability_offset,
               temperature_c, 'periodic' AS source, treatment
        FROM periodic_groups
        WHERE distinct_values = 1
    """)
    connection.execute("""
        CREATE TEMP TABLE nurse_availability_groups AS
        SELECT stay_id, measurement_offset, availability_offset,
               MIN(temperature_c) AS temperature_c,
               COUNT(DISTINCT ROUND(temperature_c, 4)) AS distinct_values,
               MIN(treatment) AS treatment
        FROM nurse_valid
        GROUP BY stay_id, measurement_offset, availability_offset
    """)
    connection.execute("""
        CREATE TEMP TABLE nurse_selected AS
        SELECT stay_id, measurement_offset, availability_offset,
               temperature_c, 'nurse' AS source, treatment
        FROM nurse_availability_groups
        WHERE distinct_values = 1
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY stay_id, measurement_offset
            ORDER BY availability_offset
        ) = 1
    """)
    connection.execute("""
        CREATE TEMP TABLE harmonized_temperature AS
        SELECT * FROM periodic_selected
        UNION ALL
        SELECT n.*
        FROM nurse_selected n
        WHERE NOT EXISTS (
            SELECT 1
            FROM periodic_selected p
            WHERE p.stay_id = n.stay_id
              AND p.measurement_offset = n.measurement_offset
        )
    """)
    print("Cross-source harmonization: COMPLETE")
def validate_output(connection):
    result = query_records(connection, """
        SELECT COUNT(*) AS total_rows,
               COUNT(DISTINCT t.stay_id) AS stays,
               COUNT(DISTINCT (t.stay_id, t.measurement_offset)) AS unique_measurements,
               COUNT(*) FILTER (
                   WHERE t.temperature_c IS NULL
                      OR NOT isfinite(t.temperature_c)
                      OR t.temperature_c NOT BETWEEN 25 AND 45
               ) AS invalid_temperatures,
               COUNT(*) FILTER (
                   WHERE c.stay_id IS NULL
                      OR t.measurement_offset < 0
                      OR t.availability_offset < t.measurement_offset
                      OR t.availability_offset >= c.discharge_offset
               ) AS invalid_timestamps,
               MIN(t.temperature_c) AS minimum_temperature,
               MAX(t.temperature_c) AS maximum_temperature,
               AVG(t.temperature_c) AS mean_temperature
        FROM harmonized_temperature t
        LEFT JOIN eligible_cohort c USING (stay_id)
    """)[0]
    if result["total_rows"] == 0:
        raise RuntimeError("Empty harmonized temperature output")
    if result["total_rows"] != result["unique_measurements"]:
        raise RuntimeError("Duplicate harmonized measurements")
    if result["invalid_temperatures"] or result["invalid_timestamps"]:
        raise RuntimeError("Invalid harmonized temperature output")
    print("Output consistency: PASS")
    return result
def build_report(connection, summary):
    return {
        "report_version": 1,
        "input_checksums": {str(path.relative_to(ROOT)): digest for path, digest in EXPECTED_HASHES.items()},
        "eligible_stays": EXPECTED_STAYS,
        "pair_tolerance_f": PAIR_TOLERANCE,
        "periodic_classification": query_records(connection, """
            SELECT treatment, COUNT(*) AS rows
            FROM periodic_classified
            GROUP BY treatment ORDER BY treatment
        """),
        "nurse_classification": query_records(connection, """
            SELECT treatment, COUNT(*) AS groups,
                   SUM(c_count + f_count) AS input_rows
            FROM nurse_classified
            GROUP BY treatment ORDER BY treatment
        """),
        "source_accounting": query_records(connection, """
            SELECT
                (SELECT COUNT(*) FROM periodic_valid) AS periodic_valid_rows,
                (SELECT COUNT(*) FROM periodic_selected) AS periodic_selected_rows,
                (SELECT COUNT(*) FROM nurse_valid) AS nurse_valid_rows,
                (SELECT COUNT(*) FROM nurse_selected) AS nurse_selected_rows,
                (SELECT COUNT(*) FROM harmonized_temperature WHERE source = 'nurse') AS nurse_retained_rows
        """)[0],
        "final_source_counts": query_records(connection, """
            SELECT source, treatment, COUNT(*) AS rows,
                   COUNT(DISTINCT stay_id) AS stays
            FROM harmonized_temperature
            GROUP BY source, treatment
            ORDER BY source, treatment
        """),
        "output_summary": summary,
        "nurse_availability_rule": "maximum of measurement and entry offsets",
        "cross_source_priority": "valid periodic measurement",
        "outcomes_accessed": False,
        "model_retraining_performed": False
    }
def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
def publish_outputs(temporary_output, temporary_report):
    temporary_success = temporary_report.parent / SUCCESS_FILE.name
    artifacts = [(temporary_output, OUTPUT_FILE), (temporary_report, REPORT_FILE)]
    with temporary_success.open("w", encoding="utf-8") as file:
        for source, destination in artifacts:
            file.write(f"{sha256_file(source)}  {destination.relative_to(ROOT)}\n")
        file.flush()
        os.fsync(file.fileno())
    artifacts.append((temporary_success, SUCCESS_FILE))
    for source, destination in artifacts:
        if destination.exists() or destination.is_symlink():
            raise RuntimeError(f"Output already exists: {destination}")
        with source.open("rb") as file:
            os.fsync(file.fileno())
    published = []
    try:
        for source, destination in artifacts:
            os.link(source, destination)
            published.append(destination)
            fsync_directory(destination.parent)
    except BaseException:
        for destination in reversed(published):
            destination.unlink()
            fsync_directory(destination.parent)
        raise
def main():
    started = time.monotonic()
    if any(path.exists() or path.is_symlink() for path in (OUTPUT_FILE, REPORT_FILE, SUCCESS_FILE)):
        raise RuntimeError("Temperature harmonization output already exists")
    if shutil.disk_usage(ROOT).free < 12 * 1024**3:
        raise RuntimeError("Insufficient free disk space")
    verify_inputs()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".temperature_harmonization_", dir=ROOT) as directory:
        with duckdb.connect(":memory:") as connection:
            connection.execute("SET memory_limit = '4GiB'")
            connection.execute("SET threads = 4")
            connection.execute("SET preserve_insertion_order = false")
            connection.execute("SET max_temp_directory_size = '6GiB'")
            connection.execute("SET temp_directory = ?", [directory])
            create_cohort(connection)
            create_periodic_temperature(connection)
            create_nurse_temperature(connection)
            combine_sources(connection)
            summary = validate_output(connection)
            report = build_report(connection, summary)
            temporary_output = Path(directory) / "temperature_harmonized.parquet"
            connection.execute("COPY harmonized_temperature TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(temporary_output)])
            exported_rows = connection.execute("SELECT COUNT(*) FROM read_parquet(?)", [str(temporary_output)]).fetchall()[0][0]
            if exported_rows != summary["total_rows"]:
                raise RuntimeError("Exported row count mismatch")
            report["output_sha256"] = sha256_file(temporary_output)
            report["elapsed_seconds"] = time.monotonic() - started
            verify_inputs()
            temporary_report = Path(directory) / "temperature_harmonization.json"
            temporary_report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            publish_outputs(temporary_output, temporary_report)
    print(f"Harmonized temperature measurements: {summary['total_rows']:,}")
    print(f"Temperature coverage: {summary['stays']:,} ICU stays")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Report: {REPORT_FILE}")
    print(f"Success manifest: {SUCCESS_FILE}")
    print(f"Total elapsed minutes: {(time.monotonic() - started) / 60:.2f}")
if __name__ == "__main__":
    main()