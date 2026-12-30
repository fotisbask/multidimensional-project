"""Εξαντλητική αναζήτηση: ελέγχει τα πάντα. Μέτρο ορθότητας και σύγκρισης."""
from .base import KBest, MultiDimIndex


class BruteForce(MultiDimIndex):
    name = "Brute force"

    def build(self, points, ids):
        self._fit_scale(points)
        self.data = {i: tuple(p) for p, i in zip(points, ids)}
        return self

    def insert(self, point, id_):
        self.data[id_] = tuple(point)

    def delete(self, point, id_):
        if self.data.get(id_) != tuple(point):
            return False
        del self.data[id_]
        return True

    def range_query(self, lo, hi):
        return [i for i, p in self.data.items()
                if all(a <= x <= b for a, x, b in zip(lo, p, hi))]

    def knn(self, q, k):
        best = KBest(k)
        for i, p in self.data.items():
            best.add(self.dist2(p, q), (i,))
        return best.result()
