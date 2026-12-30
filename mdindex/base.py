"""Κοινή διεπαφή: κάθε δέντρο υλοποιεί τις ίδιες λειτουργίες, ώστε να συγκρίνονται δίκαια.

Σημείο (point): tuple 4 αριθμών. Κριτική: το μοναδικό Id της.
Πολλές κριτικές έχουν ακριβώς το ίδιο σημείο, γι' αυτό τα δέντρα αποθηκεύουν
κάθε διαφορετικό σημείο μία φορά, μαζί με το σύνολο των Id που του αντιστοιχούν.
"""
from abc import ABC, abstractmethod
from heapq import heappush, heapreplace

# Ανοχή στο κλάδεμα του kNN, για σφάλματα στρογγυλοποίησης
EPS = 1e-12


def group_by_point(points, ids):
    """{σημείο: σύνολο Id}"""
    groups = {}
    for p, i in zip(points, ids):
        groups.setdefault(tuple(p), set()).add(i)
    return groups


class KBest:
    """Κρατά τα k κοντινότερα Id. Στις ισοβαθμίες προηγείται το μικρότερο Id,
    ώστε όλα τα δέντρα να επιστρέφουν ακριβώς την ίδια απάντηση."""

    def __init__(self, k):
        self.k = k
        self.heap = []              # (-απόσταση², -Id): στην κορυφή το χειρότερο

    def bound(self):
        """Ό,τι απέχει περισσότερο από αυτό δεν μπορεί να μπει στη λύση."""
        return -self.heap[0][0] + EPS if len(self.heap) == self.k else float("inf")

    def add(self, dist2, ids):
        for i in ids:
            item = (-dist2, -i)
            if len(self.heap) < self.k:
                heappush(self.heap, item)
            elif item > self.heap[0]:
                heapreplace(self.heap, item)

    def result(self):
        """[(Id, απόσταση)], από το κοντινότερο στο μακρινότερο."""
        return [(-i, (-d) ** 0.5) for d, i in sorted(self.heap, reverse=True)]


class MultiDimIndex(ABC):
    name = "?"

    def __init__(self, scale=None):
        """scale: με τι διαιρείται κάθε διάσταση στον υπολογισμό απόστασης (kNN).
        Χωρίς αυτό, το Time (~10^9) θα έσβηνε τις υπόλοιπες διαστάσεις.
        Αν δεν δοθεί, το build χρησιμοποιεί το εύρος (max - min) κάθε διάστασης."""
        self.weights = tuple(1.0 / s for s in scale) if scale else None

    def _fit_scale(self, points):
        if self.weights is None:
            if not points:
                raise ValueError("Δώσε scale ή κάνε build με τουλάχιστον ένα σημείο")
            self.weights = tuple(1.0 / ((max(c) - min(c)) or 1) for c in zip(*points))

    def dist2(self, p, q):
        """Τετράγωνο της κανονικοποιημένης ευκλείδειας απόστασης."""
        return sum(((a - b) * w) ** 2 for a, b, w in zip(p, q, self.weights))

    @abstractmethod
    def build(self, points, ids):
        """Κατασκευή από την αρχή."""

    @abstractmethod
    def insert(self, point, id_):
        """Εισαγωγή μίας κριτικής."""

    @abstractmethod
    def delete(self, point, id_):
        """Διαγραφή. Επιστρέφει False αν δεν υπάρχει."""

    def update(self, id_, old, new):
        """Αλλαγή σημείου = διαγραφή + εισαγωγή."""
        if not self.delete(old, id_):
            return False
        self.insert(new, id_)
        return True

    @abstractmethod
    def range_query(self, lo, hi):
        """Λίστα των Id με lo[d] <= p[d] <= hi[d] σε κάθε διάσταση."""

    @abstractmethod
    def knn(self, q, k):
        """Τα k κοντινότερα στο q: [(Id, απόσταση)]."""
