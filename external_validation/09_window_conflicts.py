CONFLICT_KEYS = ("stay_id", "vital_sign", "measurement_offset", "availability_offset")
def create_conflict_groups(connection):
    keys = ", ".join(CONFLICT_KEYS)
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE observation_conflict_groups AS
        SELECT {keys}, COUNT(*) AS observation_count, COUNT(DISTINCT value) AS distinct_values
        FROM screened_observations
        GROUP BY {keys}
        HAVING COUNT(DISTINCT value) > 1
    """).fetchall()
def create_resolved_observations(connection):
    keys = ", ".join(CONFLICT_KEYS)
    connection.execute(f"""
        CREATE OR REPLACE TEMP TABLE resolved_observations AS
        SELECT s.*
        FROM screened_observations s
        ANTI JOIN observation_conflict_groups c USING ({keys})
    """).fetchall()
def build_conflict_report(connection):
    input_rows = connection.execute("SELECT COUNT(*) FROM screened_observations").fetchall()[0][0]
    output_rows = connection.execute("SELECT COUNT(*) FROM resolved_observations").fetchall()[0][0]
    conflict_groups, excluded_rows = connection.execute("SELECT COUNT(*), COALESCE(SUM(observation_count), 0) FROM observation_conflict_groups").fetchall()[0]
    if input_rows != output_rows + excluded_rows:
        raise RuntimeError(f"Conflict accounting mismatch: input={input_rows}, output={output_rows}, excluded={excluded_rows}")
    remaining_conflicts = connection.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT stay_id, vital_sign, measurement_offset, availability_offset
            FROM resolved_observations
            GROUP BY stay_id, vital_sign, measurement_offset, availability_offset
            HAVING COUNT(DISTINCT value) > 1
        ) t
    """).fetchall()[0][0]
    if remaining_conflicts:
        raise RuntimeError(f"Unresolved conflict groups: {remaining_conflicts}")
    duplicate_groups, duplicate_excess = connection.execute("""
        SELECT COUNT(*), COALESCE(SUM(observation_count - 1), 0)
        FROM (
            SELECT COUNT(*) AS observation_count
            FROM resolved_observations
            GROUP BY stay_id, vital_sign, measurement_offset, availability_offset
            HAVING COUNT(*) > 1
        ) t
    """).fetchall()[0]
    details = connection.execute("""
        SELECT vital_sign, COUNT(*), SUM(observation_count)
        FROM observation_conflict_groups
        GROUP BY vital_sign
        ORDER BY vital_sign
    """).fetchall()
    if sum(row[1] for row in details) != conflict_groups or sum(row[2] for row in details) != excluded_rows:
        raise RuntimeError("Conflict detail accounting mismatch")
    return {"input_observations": int(input_rows), "resolved_observations": int(output_rows), "conflict_groups": int(conflict_groups), "excluded_conflict_observations": int(excluded_rows), "remaining_conflicts": int(remaining_conflicts), "retained_duplicate_groups": int(duplicate_groups), "retained_duplicate_excess": int(duplicate_excess), "details": [{"vital_sign": vital, "conflict_groups": int(groups), "excluded_observations": int(rows)} for vital, groups, rows in details]}
def resolve_partition_conflicts(connection):
    create_conflict_groups(connection)
    create_resolved_observations(connection)
    return build_conflict_report(connection)