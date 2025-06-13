import os, glob, time
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor, as_completed

# -------- configurable bits --------
CSV_DIR = Path(r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results\simulation_results")
COMPRESSION = "zstd"        # zstd, snappy, gzip, brotli, etc.
N_PROCESSES = os.cpu_count()  # use all logical cores
# -----------------------------------

def convert_one(csv_path: Path) -> str:
    """CSV → Parquet, overwriting if it already exists."""
    parquet_path = csv_path.with_suffix(".parquet")
    df = pd.read_csv(csv_path)            # stream if files are huge → see note below
    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, parquet_path, compression=COMPRESSION)
    return f"{csv_path.name}  →  {parquet_path.name}"

def main() -> None:
    csv_files = list(CSV_DIR.rglob("simulation_results.csv"))
    start = time.perf_counter()

    with ProcessPoolExecutor(max_workers=N_PROCESSES) as pool:
        futures = {pool.submit(convert_one, p): p for p in csv_files}
        for f in as_completed(futures):
            print(f.result())

    elapsed = time.perf_counter() - start
    print(f"\n✔ Converted {len(csv_files)} files in {elapsed:,.1f} s")

if __name__ == "__main__":
    main()
