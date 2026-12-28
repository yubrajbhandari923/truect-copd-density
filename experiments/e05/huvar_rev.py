"""Helper pool: same clinical_one, case list reversed (existing outputs are skipped)."""
import sys
from multiprocessing import Pool
from pathlib import Path
import huvar
out = sys.argv[1]
jobs = [(out, r["dataset"], r["case"]) for r in huvar.rows(Path(out) / "clinical_cases.csv")][::-1]
with Pool(int(sys.argv[2]), maxtasksperchild=20) as p:
    for _ in p.imap_unordered(huvar.clinical_one, jobs, chunksize=1):
        pass
