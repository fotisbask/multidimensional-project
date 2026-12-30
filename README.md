# Πολυδιάστατη ευρετηρίαση και ερωτήματα ομοιότητας

Εργασία 1 του μαθήματος Πολυδιάστατες Δομές Δεδομένων, 2026-2027.

Φιλτράρουμε κριτικές του Amazon ως προς 4 αριθμητικά γνωρίσματα (Score, Time,
HelpfulnessNumerator, HelpfulnessDenominator) με πολυδιάστατα δέντρα, και έπειτα
βρίσκουμε τις N πιο όμοιες ως προς το κείμενο με MinHash και LSH. Συγκρίνουμε
τέσσερα σχήματα: k-d Tree, 4D Quad Tree, Range Tree και R-Tree, το καθένα με LSH.

## Εγκατάσταση

    pip install -r requirements.txt

## Δεδομένα

Τα δεδομένα δεν περιλαμβάνονται στο repository λόγω μεγέθους.

1. Κατεβάστε το `Reviews.csv` από το
   [Amazon Fine Food Reviews](https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews).
2. Βάλτε το `Reviews.csv` ή το `Reviews.csv.zip` στον φάκελο `data/`.
3. Εκτελέστε:

       python scripts/prepare_data.py

Παράγονται το `data/reviews_clean.csv` (καθαρές κριτικές) και το
`data/prep_report.json` (πόσες εγγραφές αφαιρέθηκαν και γιατί).
