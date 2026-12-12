import hashlib
import json
import os
import shutil
import tempfile
import time
from pathlib import Path
import duckdb
ROOT = Path(__file__).resolve().parent
GCS_FILE = ROOT / "intermediate/nurse_measurements/gcs_raw.parquet"
COHORT_FILE = ROOT / "results/cohort_labels_eligibility.parquet"
OUTPUT_DIR = ROOT / "intermediate/gcs"
OUTPUT_FILE = OUTPUT_DIR / "gcs_harmonized.parquet"
REPORT_FILE = ROOT / "results/gcs_harmonization.json"
SUCCESS_FILE = ROOT / "results/gcs_harmonization_success.txt"
EXPECTED_STAYS = 197811
EXPECTED_RAW_ROWS = 13631496
EXPECTED_ELIGIBLE_ROWS = 11196112
EXPECTED_MAPPED_COMPONENTS = 8112579
EXPECTED_HASHES = {
    GCS_FILE: "6412441e8ca51f4224b9a3d4f9f4536e3a2eb89f372cdfafcce0906147609427",
    COHORT_FILE: "ebbee8e7369aa6b75af0a23ceba2045b7c834353bd6366c4bccb90c1337171e1"
}
SOURCE_MAPPINGS = [
    ("Scores", "Glasgow coma score", "Eyes", "scores", "eye"),
    ("Scores", "Glasgow coma score", "Motor", "scores", "motor"),
    ("Scores", "Glasgow coma score", "Verbal", "scores", "verbal"),
    ("Scores", "Glasgow coma score", "GCS Total", "scores", "total"),
    ("Other Vital Signs and Infusions", "Best Eye Response", "Value", "best_response", "eye"),
    ("Other Vital Signs and Infusions", "Best Motor Response", "Value", "best_response", "motor"),
    ("Other Vital Signs and Infusions", "Best Verbal Response", "Value", "best_response", "verbal"),
    ("Other Vital Signs and Infusions", "Eye Opening", "Value", "alternate_response", "eye"),
    ("Other Vital Signs and Infusions", "Motor Response", "Value", "alternate_response", "motor"),
    ("Other Vital Signs and Infusions", "Verbal Response", "Value", "alternate_response", "verbal"),
    ("Other Vital Signs and Infusions", "Score (Glasgow Coma Scale)", "Value", "alternate_response", "total")
]
SCORE_MAPPINGS = {
    "eye": {
        4: ("4", "4-->(E4) spontaneous"),
        3: ("3", "3-->(E3) to speech"),
        2: ("2", "2-->(E2) to pain"),
        1: ("1", "1-->(E1) none")
    },
    "motor": {
        6: ("6", "6-->(M6) obeys commands", "Obeys simple commands"),
        5: ("5", "5-->(M5) localizes pain", "Localizes to noxious stimuli"),
        4: ("4", "4-->(M4) withdraws from pain", "Withdraws"),
        3: ("3", "3-->(M3) flexion to pain", "Abnormal flexion"),
        2: ("2", "2-->(M2) extension to pain", "Abnormal extension"),
        1: ("1", "1-->(M1) none", "Flaccid")
    },
    "verbal": {
        5: ("5", "5-->(V5) oriented", "Oriented"),
        4: ("4", "4-->(V4) confused", "Confused"),
        3: ("3", "3-->(V3) inappropriate words", "Inappropriate words"),
        2: ("2", "2-->(V2) incomprehensible speech", "Incomprehensible sounds"),
        1: ("1", "1-->(V1) none", "None")
    },
    "total": {score: (str(score),) for score in range(3, 16)}
}
EXCLUSION_MAPPINGS = [
    ("eye", "", "missing"),
    ("motor", "", "missing"),
    ("verbal", "", "missing"),
    ("total", "", "missing"),
    ("verbal", "Trached or intubated", "unassessable"),
    ("verbal", "Orientation/ability to communicate questionable", "ambiguous"),
    ("verbal", "Clearly oriented/can indicate needs", "ambiguous"),
    ("verbal", "Clearly unresponsive", "ambiguous"),
    ("total", "Unable to score due to medication", "unassessable")
]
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
    """).fetchall()
    rows, unique_stays = connection.execute("SELECT COUNT(*), COUNT(DISTINCT stay_id) FROM eligible_cohort").fetchall()[0]
    if rows != EXPECTED_STAYS or unique_stays != EXPECTED_STAYS:
        raise RuntimeError("Eligible cohort mismatch")
    print(f"Eligible ICU stays: {rows:,}")
def create_mappings(connection):
    connection.execute("""
        CREATE TEMP TABLE source_mapping (
            category VARCHAR,
            label VARCHAR,
            name VARCHAR,
            source VARCHAR,
            component VARCHAR,
            PRIMARY KEY (category, label, name)
        )
    """).fetchall()
    connection.executemany("INSERT INTO source_mapping VALUES (?, ?, ?, ?, ?)", SOURCE_MAPPINGS).fetchall()
    connection.execute("""
        CREATE TEMP TABLE value_mapping (
            component VARCHAR,
            raw_value VARCHAR,
            score INTEGER,
            treatment VARCHAR,
            PRIMARY KEY (component, raw_value)
        )
    """).fetchall()
    values = [(component, raw_value, score, "mapped") for component, scores in SCORE_MAPPINGS.items() for score, representations in scores.items() for raw_value in representations]
    values.extend((component, raw_value, None, treatment) for component, raw_value, treatment in EXCLUSION_MAPPINGS)
    connection.executemany("INSERT INTO value_mapping VALUES (?, ?, ?, ?)", values).fetchall()
    connection.execute("SELECT COUNT(*) FROM value_mapping").fetchall()
def create_inventory(connection):
    connection.read_parquet(str(GCS_FILE)).create_view("gcs_raw")
    raw_rows = connection.execute("SELECT COUNT(*) FROM gcs_raw").fetchall()[0][0]
    if raw_rows != EXPECTED_RAW_ROWS:
        raise RuntimeError(f"Unexpected raw GCS row count: {raw_rows}")
    unknown_sources = connection.execute("""
        SELECT COUNT(*)
        FROM gcs_raw n
        LEFT JOIN source_mapping m
          ON n.nursingchartcelltypecat = m.category
         AND n.nursingchartcelltypevallabel = m.label
         AND n.nursingchartcelltypevalname = m.name
        WHERE m.source IS NULL
    """).fetchall()[0][0]
    if unknown_sources:
        raise RuntimeError(f"Unknown GCS source rows: {unknown_sources}")
    invalid_identifiers = connection.execute("""
        SELECT COUNT(*)
        FROM gcs_raw
        WHERE patientunitstayid IS NULL
           OR NOT regexp_full_match(patientunitstayid, '[0-9]+')
           OR TRY_CAST(patientunitstayid AS BIGINT) IS NULL
           OR TRY_CAST(patientunitstayid AS BIGINT) <= 0
           OR nursingchartoffset IS NULL
           OR NOT regexp_full_match(nursingchartoffset, '-?[0-9]+')
           OR TRY_CAST(nursingchartoffset AS BIGINT) IS NULL
           OR nursingchartentryoffset IS NULL
           OR NOT regexp_full_match(nursingchartentryoffset, '-?[0-9]+')
           OR TRY_CAST(nursingchartentryoffset AS BIGINT) IS NULL
    """).fetchall()[0][0]
    if invalid_identifiers:
        raise RuntimeError(f"Invalid GCS identifiers or offsets: {invalid_identifiers}")
    connection.execute("""
        CREATE TEMP TABLE gcs_inventory AS
        SELECT CAST(n.patientunitstayid AS BIGINT) AS stay_id,
               CAST(n.nursingchartoffset AS BIGINT) AS measurement_offset,
               CAST(n.nursingchartentryoffset AS BIGINT) AS entry_offset,
               GREATEST(CAST(n.nursingchartoffset AS BIGINT), CAST(n.nursingchartentryoffset AS BIGINT)) AS availability_offset,
               m.source,
               m.component,
               n.nursingchartvalue AS raw_value
        FROM gcs_raw n
        INNER JOIN source_mapping m
          ON n.nursingchartcelltypecat = m.category
         AND n.nursingchartcelltypevallabel = m.label
         AND n.nursingchartcelltypevalname = m.name
        INNER JOIN eligible_cohort c
          ON CAST(n.patientunitstayid AS BIGINT) = c.stay_id
        WHERE CAST(n.nursingchartoffset AS BIGINT) >= 0
          AND GREATEST(CAST(n.nursingchartoffset AS BIGINT), CAST(n.nursingchartentryoffset AS BIGINT)) < c.discharge_offset
    """).fetchall()
    eligible_rows = connection.execute("SELECT COUNT(*) FROM gcs_inventory").fetchall()[0][0]
    if eligible_rows != EXPECTED_ELIGIBLE_ROWS:
        raise RuntimeError(f"Unexpected eligible GCS row count: {eligible_rows}")
    print(f"Eligible GCS records: {eligible_rows:,}")
def map_scores(connection):
    connection.execute("""
        CREATE TEMP TABLE gcs_mapped AS
        SELECT g.*,
               m.score,
               m.treatment
        FROM gcs_inventory g
        LEFT JOIN value_mapping m
          ON g.component = m.component
         AND g.raw_value = m.raw_value
    """).fetchall()
    unknown = query_records(connection, """
        SELECT source, component, raw_value, COUNT(*) AS records
        FROM gcs_mapped
        WHERE treatment IS NULL
        GROUP BY source, component, raw_value
        ORDER BY source, component, raw_value
    """)
    if unknown:
        raise RuntimeError(f"Unexpected GCS representations: {unknown}")
    connection.execute("""
        CREATE TEMP TABLE gcs_valid AS
        SELECT stay_id, measurement_offset, availability_offset,
               component, score, source
        FROM gcs_mapped
        WHERE treatment = 'mapped'
          AND component IN ('eye', 'motor', 'verbal')
    """).fetchall()
    mapped_rows = connection.execute("SELECT COUNT(*) FROM gcs_valid").fetchall()[0][0]
    if mapped_rows != EXPECTED_MAPPED_COMPONENTS:
        raise RuntimeError(f"Unexpected mapped component count: {mapped_rows}")
    print(f"Mapped GCS component records: {mapped_rows:,}")
def resolve_duplicates(connection):
    connection.execute("""
        CREATE TEMP TABLE gcs_availability_groups AS
        SELECT stay_id, measurement_offset, availability_offset,
               component,
               COUNT(*) AS records,
               COUNT(DISTINCT score) AS distinct_scores,
               MIN(score) AS score,
               STRING_AGG(DISTINCT source, '+' ORDER BY source) AS source
        FROM gcs_valid
        GROUP BY stay_id, measurement_offset, availability_offset, component
    """).fetchall()
    connection.execute("""
        CREATE TEMP TABLE gcs_unambiguous AS
        SELECT stay_id, measurement_offset, availability_offset,
               component, score, source
        FROM gcs_availability_groups
        WHERE distinct_scores = 1
    """).fetchall()
    connection.execute("""
        CREATE TEMP TABLE gcs_harmonized AS
        SELECT stay_id, measurement_offset, availability_offset,
               component, score, source
        FROM gcs_unambiguous
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY stay_id, measurement_offset, component
            ORDER BY availability_offset
        ) = 1
    """).fetchall()
    print("GCS duplicate resolution: COMPLETE")
def validate_output(connection):
    summary = query_records(connection, """
        SELECT COUNT(*) AS total_rows,
               COUNT(DISTINCT g.stay_id) AS stays,
               COUNT(DISTINCT (g.stay_id, g.measurement_offset, g.component)) AS unique_measurements,
               COUNT(*) FILTER (
                   WHERE g.stay_id IS NULL
                      OR g.measurement_offset IS NULL
                      OR g.availability_offset IS NULL
                      OR g.component IS NULL
                      OR g.score IS NULL
                      OR g.source IS NULL
               ) AS null_rows,
               COUNT(*) FILTER (
                   WHERE NOT (
                       (g.component = 'eye' AND g.score BETWEEN 1 AND 4)
                       OR (g.component = 'motor' AND g.score BETWEEN 1 AND 6)
                       OR (g.component = 'verbal' AND g.score BETWEEN 1 AND 5)
                   )
               ) AS invalid_scores,
               COUNT(*) FILTER (
                   WHERE c.stay_id IS NULL
                      OR g.measurement_offset < 0
                      OR g.availability_offset < g.measurement_offset
                      OR g.availability_offset >= c.discharge_offset
               ) AS invalid_timestamps,
               COUNT(*) FILTER (
                   WHERE g.source NOT IN (
                       'scores',
                       'best_response',
                       'alternate_response',
                       'best_response+scores',
                       'alternate_response+scores',
                       'alternate_response+best_response',
                       'alternate_response+best_response+scores'
                   )
               ) AS invalid_sources
        FROM gcs_harmonized g
        LEFT JOIN eligible_cohort c USING (stay_id)
    """)[0]
    if summary["total_rows"] == 0:
        raise RuntimeError("Empty GCS output")
    if summary["total_rows"] != summary["unique_measurements"]:
        raise RuntimeError("Duplicate GCS output measurements")
    if any(summary[key] for key in ("null_rows", "invalid_scores", "invalid_timestamps", "invalid_sources")):
        raise RuntimeError(f"Invalid GCS output: {summary}")
    print("Output consistency: PASS")
    return summary
def build_report(connection, summary):
    accounting = query_records(connection, """
        SELECT
            (SELECT COUNT(*) FROM gcs_inventory) AS eligible_rows,
            (SELECT COUNT(*) FROM gcs_mapped WHERE component = 'total') AS recorded_total_rows,
            (SELECT COUNT(*) FROM gcs_mapped WHERE component <> 'total' AND treatment <> 'mapped') AS excluded_component_rows,
            (SELECT COUNT(*) FROM gcs_valid) AS mapped_component_rows,
            (SELECT COUNT(*) FROM gcs_availability_groups) AS availability_groups,
            (SELECT COALESCE(SUM(records - 1), 0) FROM gcs_availability_groups) AS duplicate_excess_rows,
            (SELECT COUNT(*) FROM gcs_availability_groups WHERE distinct_scores > 1) AS conflicting_groups,
            (SELECT COALESCE(SUM(records), 0) FROM gcs_availability_groups WHERE distinct_scores > 1) AS conflicting_input_rows,
            (SELECT COUNT(*) FROM gcs_unambiguous) AS unambiguous_groups,
            (SELECT COUNT(*) FROM gcs_harmonized) AS final_rows
    """)[0]
    accounting["later_availability_groups_removed"] = accounting["unambiguous_groups"] - accounting["final_rows"]
    if accounting["eligible_rows"] != accounting["recorded_total_rows"] + accounting["excluded_component_rows"] + accounting["mapped_component_rows"]:
        raise RuntimeError("GCS mapping accounting mismatch")
    if accounting["mapped_component_rows"] != accounting["availability_groups"] + accounting["duplicate_excess_rows"]:
        raise RuntimeError("GCS duplicate accounting mismatch")
    if accounting["availability_groups"] != accounting["conflicting_groups"] + accounting["unambiguous_groups"]:
        raise RuntimeError("GCS conflict accounting mismatch")
    if accounting["final_rows"] != summary["total_rows"] or accounting["later_availability_groups_removed"] < 0:
        raise RuntimeError("GCS final accounting mismatch")
    return {
        "report_version": 1,
        "input_checksums": {str(path.relative_to(ROOT)): digest for path, digest in EXPECTED_HASHES.items()},
        "raw_rows": EXPECTED_RAW_ROWS,
        "eligible_stays": EXPECTED_STAYS,
        "mapping_coverage": query_records(connection, """
            SELECT source, component, treatment,
                   COUNT(*) AS records,
                   COUNT(DISTINCT stay_id) AS stays
            FROM gcs_mapped
            GROUP BY source, component, treatment
            ORDER BY source, component, treatment
        """),
        "excluded_representations": query_records(connection, """
            SELECT source, component, raw_value, treatment,
                   COUNT(*) AS records
            FROM gcs_mapped
            WHERE treatment <> 'mapped'
            GROUP BY source, component, raw_value, treatment
            ORDER BY source, component, raw_value
        """),
        "duplicate_summary": query_records(connection, """
            SELECT component,
                   COUNT(*) AS availability_groups,
                   COUNT(*) FILTER (WHERE records > 1) AS duplicate_groups,
                   COUNT(*) FILTER (WHERE records > 1 AND distinct_scores = 1) AS agreeing_duplicate_groups,
                   COUNT(*) FILTER (WHERE distinct_scores > 1) AS conflicting_groups
            FROM gcs_availability_groups
            GROUP BY component
            ORDER BY component
        """),
        "accounting": accounting,
        "component_summary": query_records(connection, """
            SELECT component,
                   COUNT(*) AS rows,
                   COUNT(DISTINCT stay_id) AS stays,
                   MIN(score) AS minimum,
                   MAX(score) AS maximum,
                   AVG(score) AS mean,
                   COUNT(*) FILTER (WHERE availability_offset > measurement_offset) AS delayed_rows,
                   MEDIAN(availability_offset - measurement_offset) AS median_delay,
                   quantile_cont(availability_offset - measurement_offset, 0.95) AS p95_delay,
                   MAX(availability_offset - measurement_offset) AS maximum_delay
            FROM gcs_harmonized
            GROUP BY component
            ORDER BY component
        """),
        "final_source_counts": query_records(connection, """
            SELECT source, component,
                   COUNT(*) AS rows,
                   COUNT(DISTINCT stay_id) AS stays
            FROM gcs_harmonized
            GROUP BY source, component
            ORDER BY source, component
        """),
        "output_summary": summary,
        "availability_rule": "maximum of measurement and entry offsets",
        "duplicate_rule": "collapse identical scores and reject conflicting availability groups",
        "selection_rule": "earliest unambiguous availability per stay, measurement and component",
        "source_priority": None,
        "source_provenance": "sorted contributing source families joined by plus sign",
        "recorded_total_used_as_feature": False,
        "imputation_performed": False,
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
        raise RuntimeError("GCS harmonization output already exists")
    if shutil.disk_usage(ROOT).free < 8 * 1024**3:
        raise RuntimeError("Insufficient free disk space")
    verify_inputs()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".gcs_harmonization_", dir=ROOT) as directory:
        with duckdb.connect(":memory:") as connection:
            connection.execute("SET memory_limit = '4GiB'").fetchall()
            connection.execute("SET threads = 4").fetchall()
            connection.execute("SET preserve_insertion_order = false").fetchall()
            connection.execute("SET max_temp_directory_size = '4GiB'").fetchall()
            connection.execute("SET temp_directory = ?", [directory]).fetchall()
            create_cohort(connection)
            create_mappings(connection)
            create_inventory(connection)
            map_scores(connection)
            resolve_duplicates(connection)
            summary = validate_output(connection)
            report = build_report(connection, summary)
            temporary_output = Path(directory) / "gcs_harmonized.parquet"
            connection.execute("COPY gcs_harmonized TO ? (FORMAT PARQUET, COMPRESSION ZSTD)", [str(temporary_output)]).fetchall()
            exported_rows = connection.execute("SELECT COUNT(*) FROM read_parquet(?)", [str(temporary_output)]).fetchall()[0][0]
            if exported_rows != summary["total_rows"]:
                raise RuntimeError("Exported GCS row count mismatch")
            report["output_sha256"] = sha256_file(temporary_output)
            report["elapsed_seconds"] = time.monotonic() - started
            verify_inputs()
            temporary_report = Path(directory) / "gcs_harmonization.json"
            temporary_report.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
            publish_outputs(temporary_output, temporary_report)
    print(f"Harmonized GCS measurements: {summary['total_rows']:,}")
    print(f"GCS coverage: {summary['stays']:,} ICU stays")
    print(f"Output: {OUTPUT_FILE}")
    print(f"Report: {REPORT_FILE}")
    print(f"Success manifest: {SUCCESS_FILE}")
    print(f"Total elapsed minutes: {(time.monotonic() - started) / 60:.2f}")
if __name__ == "__main__":
    main()