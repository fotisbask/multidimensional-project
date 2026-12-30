"""Δοκιμή ενός δέντρου στα πραγματικά δεδομένα, με σύγκριση με εξαντλητική αναζήτηση.

  python scripts/demo_tree.py --tree kd
"""
import argparse
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mdindex import TREES, BruteForce

DIMS = ["Score", "Time", "HelpfulnessNumerator", "HelpfulnessDenominator"]


def unix(year, month, day):
    return int(datetime(year, month, day, tzinfo=timezone.utc).timestamp())


def timed(fn, *args):
    t = perf_counter()
    result = fn(*args)
    return result, (perf_counter() - t) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", choices=TREES, default="kd")
    ap.add_argument("--input", type=Path, default=ROOT / "data" / "reviews_clean.csv")
    args = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    df = pd.read_csv(args.input, usecols=["Id", *DIMS])
    points = list(df[DIMS].itertuples(index=False, name=None))
    ids = df["Id"].tolist()

    tree, brute = TREES[args.tree](), BruteForce().build(points, ids)
    _, ms = timed(tree.build, points, ids)
    print(f"{tree.name}: {len(ids):,} κριτικές, {len(set(points)):,} διαφορετικά σημεία")
    print(f"Build: {ms / 1000:.2f} s")

    all_ok = True

    def compare(label, method, *a):
        nonlocal all_ok
        got, t1 = timed(getattr(tree, method), *a)
        expected, t2 = timed(getattr(brute, method), *a)
        same = sorted(got) == sorted(expected)
        all_ok &= same
        print(f"\n{label}\n  αποτελέσματα: {len(got):,} | δέντρο {t1:.2f} ms | "
              f"εξαντλητικά {t2:.2f} ms | ίδια απάντηση: {'ΝΑΙ' if same else 'ΟΧΙ'}")
        return got

    # Το ερώτημα της εκφώνησης: 2008-2012, Score 4-5, Num >= 10, Den <= 30
    lo = (4, unix(2008, 1, 1), 10, 0)
    hi = (5, unix(2013, 1, 1) - 1, float("inf"), 30)
    compare("Ερώτημα περιοχής (εκφώνηση)", "range_query", lo, hi)

    q = (5, unix(2011, 6, 15), 12, 15)
    for i, d in compare(f"5 κοντινότεροι γείτονες του {q}", "knn", q, 5):
        print(f"    Id {i}: {brute.data[i]}  απόσταση {d:.5f}")

    # 1.000 κριτικές: διαγραφή, επανεισαγωγή, και ενημέρωση (μία επιπλέον χρήσιμη ψήφος)
    chosen = random.Random(0).sample(range(len(ids)), min(1000, len(ids)))
    batch = [(points[j], ids[j]) for j in chosen]
    bump = [(i, p, (p[0], p[1], p[2] + 1, p[3] + 1)) for p, i in batch]
    print(f"\nΜέσος χρόνος ανά πράξη ({len(batch):,} κριτικές)")
    for label, fn, jobs in (("Delete", tree.delete, batch), ("Insert", tree.insert, batch),
                            ("Update", tree.update, bump)):
        _, ms = timed(lambda: [fn(*job) for job in jobs])
        print(f"  {label}: {ms / len(jobs) * 1000:.1f} μs")
    for i, old, new in bump:
        brute.update(i, old, new)
    compare("Ίδιο ερώτημα περιοχής, μετά τις αλλαγές", "range_query", lo, hi)

    print("\nΟΛΑ ΣΩΣΤΑ" if all_ok else "\nΠΡΟΣΟΧΗ: βρέθηκε διαφορά")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
