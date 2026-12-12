import argparse
import hashlib
from collections import Counter
from pathlib import Path

def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    root = Path(ap.parse_args().root)
    files = sorted(p for p in root.rglob("*")
                   if p.is_file() and p.name not in ("SHA256SUMS.txt", "MANIFEST.txt"))
    counts, sizes, lines = Counter(), Counter(), []
    for i, p in enumerate(files, 1):
        rel = p.relative_to(root).as_posix()
        lines.append(f"{sha256(p)}  {rel}")
        folder = str(Path(rel).parent)
        counts[folder] += 1
        sizes[folder] += p.stat().st_size
        if i % 500 == 0:
            print(f"  {i}/{len(files)}", flush=True)
    (root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    total = sum(sizes.values())
    rep = [f"{'folder':30s} {'files':>7s} {'size (GB)':>10s}"]
    rep += [f"{k:30s} {counts[k]:7d} {sizes[k] / 1e9:10.2f}" for k in sorted(counts)]
    rep += [f"{'TOTAL':30s} {sum(counts.values()):7d} {total / 1e9:10.2f}"]
    (root / "MANIFEST.txt").write_text("\n".join(rep) + "\n", encoding="utf-8")
    print("\n".join(rep))
    print(f"\nWrote {root / 'SHA256SUMS.txt'} and {root / 'MANIFEST.txt'}")

if __name__ == "__main__":
    main()