"""Make a test batch like the grader's data/batch_01.csv, from YOUR OWN train.txt.
Usage: python3 scripts/make_test_batch.py batch_test 1000
Then:  git add data/batch_test.csv && git commit -m "test batch" && git push   (triggers Jenkins)"""
import random
import sys
from pathlib import Path

name = sys.argv[1] if len(sys.argv) > 1 else "batch_test"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 1000
ids = [l.strip() for l in open("train.txt") if l.strip()]
rows = random.sample(ids, n)
out = Path("data") / f"{name}.csv"
out.write_text("image_id,label\n" + "\n".join(f"{i},{i.split('/')[0]}" for i in rows) + "\n")
print(f"wrote {out} with {n} rows")
