VITAL_SIGNS = ("Heart_Rate", "SBP", "DBP", "MAP", "Respiratory_Rate", "Temp", "SpO2", "GCS_Eye", "GCS_Verbal", "GCS_Motor")
STATISTICS = ("mean", "min", "max", "last")
METADATA = ("last_measurement_offset", "last_availability_offset")
WINDOW_MINUTES = 5
def create_vital_aggregates(connection):
    connection.execute("""
        CREATE OR REPLACE TEMP TABLE vital_aggregates AS
        SELECT stay_id, window_id, vital_sign,
        AVG(value) AS mean_value,
        MIN(value) AS min_value,
        MAX(value) AS max_value,
        FIRST(value ORDER BY measurement_offset DESC, availability_offset DESC) AS last_value,
        FIRST(measurement_offset ORDER BY measurement_offset DESC, availability_offset DESC) AS last_measurement_offset,
        FIRST(availability_offset ORDER BY measurement_offset DESC, availability_offset DESC) AS last_availability_offset,
        COUNT(*) AS observation_count
        FROM resolved_observations
        GROUP BY stay_id, window_id, vital_sign
    """).fetchall()
def create_wide_windows(connection):
    expressions = []
    for vital in VITAL_SIGNS:
        for statistic in STATISTICS:
            expressions.append(f"MAX({statistic}_value) FILTER (WHERE vital_sign = '{vital}') AS {vital}_{statistic}")
    for vital in VITAL_SIGNS:
        for metadata in METADATA:
            expressions.append(f"MAX({metadata}) FILTER (WHERE vital_sign = '{vital}') AS {vital}_{metadata}")
    columns = ",\n".join(expressions)
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE aggregated_windows AS
        SELECT stay_id, window_id, {columns}
        FROM vital_aggregates
        GROUP BY stay_id, window_id
    """).fetchall()
def validate_vital_aggregates(connection):
    invalid = connection.execute(f"""
        SELECT COUNT(*)
        FROM vital_aggregates
        WHERE stay_id IS NULL OR stay_id <= 0
        OR window_id IS NULL OR window_id < 0
        OR vital_sign IS NULL
        OR mean_value IS NULL OR min_value IS NULL OR max_value IS NULL OR last_value IS NULL
        OR NOT isfinite(mean_value) OR NOT isfinite(min_value) OR NOT isfinite(max_value) OR NOT isfinite(last_value)
        OR min_value > max_value
        OR mean_value < min_value - 1e-9 OR mean_value > max_value + 1e-9
        OR last_value < min_value OR last_value > max_value
        OR last_measurement_offset IS NULL OR last_availability_offset IS NULL
        OR last_measurement_offset < 0
        OR last_availability_offset < last_measurement_offset
        OR last_availability_offset // {WINDOW_MINUTES} != window_id
        OR observation_count <= 0
    """).fetchall()[0][0]
    if invalid:
        raise RuntimeError(f"Invalid vital aggregates: {invalid}")
    placeholders = ", ".join("?" for _ in VITAL_SIGNS)
    unknown = connection.execute(f"SELECT COUNT(*) FROM vital_aggregates WHERE vital_sign NOT IN ({placeholders})", list(VITAL_SIGNS)).fetchall()[0][0]
    if unknown:
        raise RuntimeError(f"Unknown aggregated vital signs: {unknown}")
def validate_wide_windows(connection):
    expected_columns = ["stay_id", "window_id"] + [f"{vital}_{statistic}" for vital in VITAL_SIGNS for statistic in STATISTICS] + [f"{vital}_{metadata}" for vital in VITAL_SIGNS for metadata in METADATA]
    actual_columns = connection.table("aggregated_windows").columns
    if actual_columns != expected_columns:
        raise RuntimeError(f"Window schema mismatch: {actual_columns}")
    invalid_conditions = []
    observed_expressions = []
    for vital in VITAL_SIGNS:
        columns = [f"{vital}_{statistic}" for statistic in STATISTICS] + [f"{vital}_{metadata}" for metadata in METADATA]
        null_count = " + ".join(f"CAST({column} IS NULL AS INTEGER)" for column in columns)
        invalid_conditions.append(f"({null_count}) NOT IN (0, {len(columns)})")
        observed_expressions.append(f"CAST({vital}_last IS NOT NULL AS INTEGER)")
    invalid_conditions.append("(" + " + ".join(observed_expressions) + ") = 0")
    conditions = " OR ".join(invalid_conditions)
    invalid = connection.execute(f"SELECT COUNT(*) FROM aggregated_windows WHERE {conditions}").fetchall()[0][0]
    if invalid:
        raise RuntimeError(f"Invalid wide windows: {invalid}")
    observed_groups = connection.execute("SELECT COALESCE(SUM(" + " + ".join(observed_expressions) + "), 0) FROM aggregated_windows").fetchall()[0][0]
    return int(observed_groups)
def build_aggregation_report(connection):
    input_rows = connection.execute("SELECT COUNT(*) FROM resolved_observations").fetchall()[0][0]
    vital_groups, aggregated_observations = connection.execute("SELECT COUNT(*), COALESCE(SUM(observation_count), 0) FROM vital_aggregates").fetchall()[0]
    if input_rows != aggregated_observations:
        raise RuntimeError(f"Aggregation accounting mismatch: input={input_rows}, aggregated={aggregated_observations}")
    validate_vital_aggregates(connection)
    observed_groups = validate_wide_windows(connection)
    if observed_groups != vital_groups:
        raise RuntimeError(f"Wide window accounting mismatch: expected={vital_groups}, actual={observed_groups}")
    expected_windows = connection.execute("SELECT COUNT(*) FROM (SELECT DISTINCT stay_id, window_id FROM resolved_observations) t").fetchall()[0][0]
    windows, distinct_windows, stays = connection.execute("SELECT COUNT(*), COUNT(DISTINCT (stay_id, window_id)), COUNT(DISTINCT stay_id) FROM aggregated_windows").fetchall()[0]
    if windows != expected_windows or distinct_windows != windows:
        raise RuntimeError(f"Window count mismatch: expected={expected_windows}, actual={windows}, distinct={distinct_windows}")
    details = connection.execute("SELECT vital_sign, COUNT(*), SUM(observation_count), COUNT(DISTINCT stay_id) FROM vital_aggregates GROUP BY vital_sign ORDER BY vital_sign").fetchall()
    if sum(row[1] for row in details) != vital_groups or sum(row[2] for row in details) != input_rows:
        raise RuntimeError("Vital aggregation detail accounting mismatch")
    return {"input_observations": int(input_rows), "aggregated_observations": int(aggregated_observations), "vital_groups": int(vital_groups), "windows": int(windows), "stays": int(stays), "output_columns": len(connection.table("aggregated_windows").columns), "details": [{"vital_sign": vital, "observed_windows": int(groups), "observations": int(observations), "stays": int(stay_count)} for vital, groups, observations, stay_count in details]}
def aggregate_partition(connection):
    create_vital_aggregates(connection)
    create_wide_windows(connection)
    return build_aggregation_report(connection)