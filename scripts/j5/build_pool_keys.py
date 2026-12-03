"""Build (or rebuild) the duplicate / isolation key cache of the existing text pool: data/pool-j5/keys-text-v1.pkl."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ingest_lib as L  # noqa: E402

if __name__ == "__main__":
    t = time.time()
    k = L.pool_keys(workers=8, rebuild=True)
    print(f"existing pool keys: rows {len(k['rows']):,}, held-out states {len(k['heldout_states']):,} "
          f"in {time.time() - t:.0f}s")
