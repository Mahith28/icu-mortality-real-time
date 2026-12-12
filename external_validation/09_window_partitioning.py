from pathlib import Path
from numbers import Integral
import tempfile
import duckdb
PARTITION_COUNT = 32
def partition_id(stay_id):
    if isinstance(stay_id, bool) or not isinstance(stay_id, Integral) or stay_id <= 0:
        raise ValueError(f"Invalid stay_id: {stay_id}")
    return int(stay_id) % PARTITION_COUNT
def partition_source(connection, source_file, output_dir, stay_column):
    source_file = Path(source_file)
    output_dir = Path(output_dir).resolve()
    if any("=" in part for part in output_dir.parts):
        raise ValueError(f"Output path must not contain '=': {output_dir}")
    if not source_file.is_file():
        raise FileNotFoundError(source_file)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    if stay_column not in ("stay_id", "patientunitstayid"):
        raise ValueError(f"Invalid stay column: {stay_column}")
    source = connection.read_parquet(str(source_file))
    if stay_column not in source.columns:
        raise RuntimeError(f"Missing stay column: {stay_column}")
    if "partition_id" in source.columns:
        raise RuntimeError("Input already contains partition_id")
    stay_type = str(source.types[source.columns.index(stay_column)])
    if stay_type not in ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "UTINYINT", "USMALLINT", "UINTEGER", "UBIGINT", "UHUGEINT"):
        raise RuntimeError(f"Invalid stay identifier type: {stay_type}")
    columns = ", ".join('"' + name.replace('"', '""') + '"' for name in source.columns)
    source.create_view("partition_input", replace=True)
    try:
        input_rows, invalid_rows = connection.execute(f"SELECT COUNT(*), COUNT(*) FILTER (WHERE {stay_column} IS NULL OR {stay_column} <= 0) FROM partition_input").fetchall()[0]
        if input_rows == 0 or invalid_rows:
            raise RuntimeError(f"Invalid partition input: rows={input_rows}, invalid={invalid_rows}")
        output_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".partition_", dir=output_dir.parent) as temporary:
            staged = Path(temporary) / "data"
            connection.execute(f"COPY (SELECT *, CAST({stay_column} % {PARTITION_COUNT} AS INTEGER) AS partition_id FROM partition_input) TO ? (FORMAT PARQUET, PARTITION_BY (partition_id), COMPRESSION ZSTD)", [str(staged)]).fetchall()
            exported = connection.read_parquet(str(staged / "partition_id=*" / "*.parquet"), hive_partitioning=True)
            if exported.columns != source.columns + ["partition_id"]:
                raise RuntimeError("Partition output column mismatch")
            if exported.types[:-1] != source.types:
                raise RuntimeError("Partition output type mismatch")
            exported.create_view("partition_output", replace=True)
            try:
                output_rows, invalid_partitions = connection.execute(f"SELECT COUNT(*), COUNT(*) FILTER (WHERE partition_id IS NULL OR partition_id != {stay_column} % {PARTITION_COUNT}) FROM partition_output").fetchall()[0]
                if output_rows != input_rows or invalid_partitions:
                    raise RuntimeError(f"Partition verification failed: input={input_rows}, output={output_rows}, invalid={invalid_partitions}")
                input_fingerprint = connection.execute(f"SELECT SUM(hash({columns})::HUGEINT), BIT_XOR(hash({columns})) FROM partition_input").fetchall()[0]
                output_fingerprint = connection.execute(f"SELECT SUM(hash({columns})::HUGEINT), BIT_XOR(hash({columns})) FROM partition_output").fetchall()[0]
                if input_fingerprint != output_fingerprint:
                    raise RuntimeError("Partition content mismatch")
                counts = connection.execute("SELECT partition_id, COUNT(*) FROM partition_output GROUP BY partition_id ORDER BY partition_id").fetchall()
            finally:
                connection.execute("DROP VIEW IF EXISTS partition_output").fetchall()
            if output_dir.exists():
                raise FileExistsError(output_dir)
            staged.rename(output_dir)
        return {"input_rows": input_rows, "output_rows": output_rows, "invalid_partitions": invalid_partitions, "content_fingerprint_verified": True, "partition_counts": {int(key): int(value) for key, value in counts}}
    finally:
        connection.execute("DROP VIEW IF EXISTS partition_input").fetchall()