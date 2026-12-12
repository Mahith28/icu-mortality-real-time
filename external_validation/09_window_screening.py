SCREENING_RANGES = {
    "Heart_Rate": (20, 300),
    "SBP": (30, 300),
    "DBP": (10, 200),
    "MAP": (15, 250),
    "Respiratory_Rate": (1, 100),
    "Temp": (25, 45),
    "SpO2": (20, 100),
    "GCS_Eye": (1, 4),
    "GCS_Verbal": (1, 5),
    "GCS_Motor": (1, 6)
}
WINDOW_MINUTES = 5
INTEGER_TYPES = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT")
EXPECTED_COHORT_ROWS = 199108
EXPECTED_ELIGIBLE_STAYS = 197811
SOURCE_VIEWS = ("periodic_input", "aperiodic_input", "temperature_input", "gcs_input")
REJECTION_REASONS = ("missing_value", "nonfinite_value", "unknown_vital", "ineligible_stay", "invalid_offset", "at_or_after_discharge", "outside_range", "invalid_gcs_score", "window_at_or_after_discharge", "accepted")
def create_screening_ranges(connection):
    connection.execute("CREATE OR REPLACE TEMP TABLE screening_ranges (vital_sign VARCHAR PRIMARY KEY, lower_bound DOUBLE NOT NULL, upper_bound DOUBLE NOT NULL)").fetchall()
    connection.executemany("INSERT INTO screening_ranges VALUES (?, ?, ?)", [(name, low, high) for name, (low, high) in SCREENING_RANGES.items()]).fetchall()
def create_eligible_cohort(connection, cohort_file, expected_rows=EXPECTED_COHORT_ROWS, expected_eligible=EXPECTED_ELIGIBLE_STAYS):
    connection.read_parquet(str(cohort_file)).create_view("screening_cohort_input", replace=True)
    try:
        rows, distinct_stays, invalid_ids = connection.execute("SELECT COUNT(*), COUNT(DISTINCT patientunitstayid), COUNT(*) FILTER (WHERE patientunitstayid IS NULL OR patientunitstayid <= 0) FROM screening_cohort_input").fetchall()[0]
        if rows != expected_rows or distinct_stays != rows or invalid_ids:
            raise RuntimeError(f"Invalid cohort inventory: rows={rows}, distinct_stays={distinct_stays}, invalid_ids={invalid_ids}")
        connection.execute("CREATE OR REPLACE TEMP TABLE screening_eligible_cohort AS SELECT patientunitstayid AS stay_id, unitdischargeoffset AS discharge_offset FROM screening_cohort_input WHERE age_missing_flag = 0 AND age_invalid_flag = 0 AND unit_los_invalid_flag = 0 AND unitdischargeoffset > 0").fetchall()
        eligible = connection.execute("SELECT COUNT(*) FROM screening_eligible_cohort").fetchall()[0][0]
        if eligible != expected_eligible:
            raise RuntimeError(f"Eligible cohort mismatch: expected={expected_eligible}, actual={eligible}")
        return {"cohort_rows": rows, "eligible_stays": eligible, "excluded_stays": rows - eligible}
    finally:
        connection.execute("DROP VIEW IF EXISTS screening_cohort_input").fetchall()
def create_unified_observations(connection):
    connection.execute("""
        CREATE OR REPLACE TEMP VIEW unified_observations AS
        SELECT patientunitstayid AS stay_id, observationoffset AS measurement_offset, observationoffset AS availability_offset, vital_sign, value, 'periodic' AS source
        FROM periodic_input
        CROSS JOIN LATERAL (VALUES ('Heart_Rate', Heart_Rate), ('Respiratory_Rate', Respiratory_Rate), ('SpO2', SpO2)) AS v(vital_sign, value)
        UNION ALL
        SELECT patientunitstayid AS stay_id, observationoffset AS measurement_offset, observationoffset AS availability_offset, vital_sign, value, 'aperiodic' AS source
        FROM aperiodic_input
        CROSS JOIN LATERAL (VALUES ('SBP', SBP), ('DBP', DBP), ('MAP', MAP)) AS v(vital_sign, value)
        UNION ALL
        SELECT stay_id, measurement_offset, availability_offset, 'Temp' AS vital_sign, temperature_c AS value, 'temperature' AS source
        FROM temperature_input
        UNION ALL
        SELECT stay_id, measurement_offset, availability_offset, CASE component WHEN 'eye' THEN 'GCS_Eye' WHEN 'verbal' THEN 'GCS_Verbal' WHEN 'motor' THEN 'GCS_Motor' ELSE 'UNKNOWN_GCS' END AS vital_sign, CAST(score AS DOUBLE) AS value, 'gcs' AS source
        FROM gcs_input
    """).fetchall()
def check_offset_types(connection):
    for table, columns in (("unified_observations", ("measurement_offset", "availability_offset")), ("screening_eligible_cohort", ("discharge_offset",))):
        relation = connection.table(table)
        types = dict(zip(relation.columns, map(str, relation.types)))
        for column in columns:
            if column not in types:
                raise RuntimeError(f"Missing offset column: {table}.{column}")
            if types[column] not in INTEGER_TYPES:
                raise RuntimeError(f"{table}.{column} must be an integer, got {types[column]}")
def create_screening_inventory(connection):
    connection.execute(f"""
        CREATE OR REPLACE TEMP VIEW screening_inventory AS
        SELECT o.stay_id, o.measurement_offset, o.availability_offset, o.vital_sign, o.value, o.source, c.discharge_offset,
        o.availability_offset // {WINDOW_MINUTES} AS window_id,
        CASE
            WHEN r.vital_sign IS NULL THEN 'unknown_vital'
            WHEN o.value IS NULL THEN 'missing_value'
            WHEN NOT isfinite(o.value) THEN 'nonfinite_value'
            WHEN c.stay_id IS NULL THEN 'ineligible_stay'
            WHEN o.measurement_offset IS NULL OR o.availability_offset IS NULL OR o.measurement_offset < 0 OR o.availability_offset < o.measurement_offset THEN 'invalid_offset'
            WHEN o.availability_offset >= c.discharge_offset THEN 'at_or_after_discharge'
            WHEN o.value < r.lower_bound OR o.value > r.upper_bound THEN 'outside_range'
            WHEN o.vital_sign IN ('GCS_Eye', 'GCS_Verbal', 'GCS_Motor') AND o.value != trunc(o.value) THEN 'invalid_gcs_score'
            WHEN o.availability_offset // {WINDOW_MINUTES} >= (c.discharge_offset - 1) // {WINDOW_MINUTES} THEN 'window_at_or_after_discharge'
            ELSE 'accepted'
        END AS screening_status
        FROM unified_observations o
        LEFT JOIN screening_eligible_cohort c ON o.stay_id = c.stay_id
        LEFT JOIN screening_ranges r ON o.vital_sign = r.vital_sign
    """).fetchall()
def create_screened_observations(connection):
    connection.execute("""
        CREATE OR REPLACE TEMP TABLE screened_observations AS
        SELECT stay_id, measurement_offset, availability_offset, vital_sign, value, source, window_id
        FROM screening_inventory
        WHERE screening_status = 'accepted'
    """).fetchall()
def build_screening_report(connection):
    rows = connection.execute("SELECT source, vital_sign, screening_status, COUNT(*) FROM screening_inventory GROUP BY source, vital_sign, screening_status ORDER BY source, vital_sign, screening_status").fetchall()
    totals = {reason: 0 for reason in REJECTION_REASONS}
    details = []
    for source, vital, status, count in rows:
        if status not in totals:
            raise RuntimeError(f"Unknown screening status: {status}")
        totals[status] += int(count)
        details.append({"source": source, "vital_sign": vital, "status": status, "rows": int(count)})
    accepted_rows = connection.execute("SELECT COUNT(*) FROM screened_observations").fetchall()[0][0]
    if accepted_rows != totals["accepted"]:
        raise RuntimeError(f"Screening accounting mismatch: expected={totals['accepted']}, actual={accepted_rows}")
    if totals["unknown_vital"]:
        raise RuntimeError(f"Unknown vital observations: {totals['unknown_vital']}")
    return {"total_observations": sum(totals.values()), "accepted_observations": accepted_rows, "rejected_observations": sum(totals.values()) - accepted_rows, "status_counts": totals, "details": details}
def screen_partition(connection):
    create_screening_ranges(connection)
    create_unified_observations(connection)
    check_offset_types(connection)
    create_screening_inventory(connection)
    create_screened_observations(connection)
    return build_screening_report(connection)