import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--csv", default="hare_day_split.csv")
    ap.add_argument("--run", action="store_true")
    args = ap.parse_args()

    day, out = Path(args.day), Path(args.out)
    with open(args.csv, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    plan, missing = [], []
    for r in rows:
        if r["split"] == "excluded":
            continue
        rel = Path(r["rel_path"].replace("\\", "/"))
        src = day / rel
        if not src.exists():
            missing.append(str(src))
            continue
        plan.append((src, out / r["split"] / rel.parts[0] / rel.name, r["split"], r["class"]))

    c = Counter((s, k) for _, _, s, k in plan)
    classes = ["Fall", "NGD", "NGU", "SIT", "WALK"]
    print("split  " + "".join(k.rjust(7) for k in classes) + "  total")
    for s in ["train", "val", "test"]:
        n = [c[(s, k)] for k in classes]
        print(s.ljust(7) + "".join(str(x).rjust(7) for x in n) + str(sum(n)).rjust(7))
    print(f"\nto copy: {len(plan)}   missing on disk: {len(missing)}")
    for m in missing[:10]:
        print("  missing:", m)

    if not args.run:
        print("\nDry run. Add --run to copy.")
        return
    for i, (src, dst, _, _) in enumerate(plan, 1):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            shutil.copy2(src, dst)
        if i % 250 == 0 or i == len(plan):
            print(f"  {i}/{len(plan)}", flush=True)
    shutil.copy2(args.csv, out / "hare_day_split.csv")
    print(f"Done -> {out}")

if __name__ == "__main__":
    main()