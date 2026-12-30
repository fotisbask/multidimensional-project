"""Βήμα 1: Προετοιμασία του Amazon Fine Food Reviews.

Διαβάζει το αρχικό αρχείο (CSV ή ZIP), το καθαρίζει και γράφει:
  data/reviews_clean.csv   οι καθαρές κριτικές
  data/prep_report.json    πόσες γραμμές αφαιρέθηκαν σε κάθε έλεγχο

Χρήση (από τον φάκελο του project):
  python scripts/prepare_data.py                          # όλο το dataset
  python scripts/prepare_data.py --input data/sample.csv  # μόνο το δείγμα
"""
import argparse
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

# Οι 4 διαστάσεις ευρετηρίασης, με τη σειρά της εκφώνησης (d1..d4)
DIMS = ["Score", "Time", "HelpfulnessNumerator", "HelpfulnessDenominator"]
COLUMNS = ["Id", "ProductId", "UserId", *DIMS, "Summary", "Text"]

TAG = re.compile(r"</?[a-zA-Z][^>]*>")   # π.χ. <br />, <a href="...">
SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Αφαιρεί HTML και περιττά κενά. Πεζά/στίξη τα χειρίζεται το MinHash."""
    text = html.unescape(TAG.sub(" ", text))
    return SPACES.sub(" ", text).strip()


def prepare(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Επιστρέφει (καθαρά δεδομένα, αναφορά ελέγχων)."""
    report = {"rows_in": len(df)}

    def keep(name, mask):
        nonlocal df
        report[name] = int((~mask).sum())
        df = df[mask].copy()

    # 1. Ελλείπουσες τιμές στα πεδία που χρειαζόμαστε (το Summary δεν είναι ένα από αυτά)
    keep("removed_missing", df[["Id", "UserId", *DIMS, "Text"]].notna().all(axis=1))
    df["Summary"] = df["Summary"].fillna("")
    df["Text"] = df["Text"].map(clean_text)
    keep("removed_empty_text", df["Text"] != "")

    # 2. Αδύνατες τιμές: βαθμός εκτός 1-5, αρνητικοί ψήφοι,
    #    ή περισσότεροι "χρήσιμοι" ψήφοι από το σύνολο των ψήφων
    num, den = df["HelpfulnessNumerator"], df["HelpfulnessDenominator"]
    keep("removed_invalid",
         df["Score"].between(1, 5) & (df["Time"] > 0) & (num >= 0) & (num <= den))

    # 3. Διπλότυπα. Ταξινομούμε ως προς Id ώστε να μένει πάντα το μικρότερο.
    df = df.sort_values("Id")
    keep("removed_duplicate_id", ~df.duplicated("Id"))
    #    Ίδιος χρήστης + ίδια στιγμή + ίδιο κείμενο = η ίδια κριτική,
    #    καταχωρισμένη σε πολλές παραλλαγές προϊόντος.
    keep("removed_duplicate_review", ~df.duplicated(["UserId", "Time", "Text"]))

    # 4. Ενιαία ημερομηνία (UTC). Το Time μένει ακέραιος για τα δέντρα.
    df.insert(df.columns.get_loc("Time") + 1, "Date",
              pd.to_datetime(df["Time"], unit="s").dt.strftime("%Y-%m-%d"))

    report["rows_out"] = len(df)
    report["distinct_4d_points"] = len(df[DIMS].drop_duplicates())
    report["ranges"] = {d: [int(df[d].min()), int(df[d].max())] for d in DIMS}
    report["date_range"] = [df["Date"].min(), df["Date"].max()]
    return df.reset_index(drop=True), report


def main():
    ap = argparse.ArgumentParser(description="Καθαρισμός των Amazon reviews")
    ap.add_argument("--input", type=Path, help="CSV ή ZIP (προεπιλογή: data/Reviews.csv[.zip])")
    ap.add_argument("--output", type=Path, default=DATA / "reviews_clean.csv")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):      # ελληνικά στο τερματικό των Windows
        sys.stdout.reconfigure(encoding="utf-8")

    src = args.input or next(
        (p for p in (DATA / "Reviews.csv", DATA / "Reviews.csv.zip") if p.exists()), None)
    if src is None or not src.exists():
        sys.exit("Δεν βρέθηκε το αρχείο δεδομένων. Βάλε το Reviews.csv(.zip) στον φάκελο data.")

    print(f"Διαβάζω {src} ...")
    df, report = prepare(pd.read_csv(src, usecols=COLUMNS))

    df.to_csv(args.output, index=False, encoding="utf-8")
    args.output.with_name("prep_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"Έτοιμο: {args.output}")


if __name__ == "__main__":
    main()
