"""Έλεγχοι ορθότητας: κάθε δέντρο πρέπει να απαντά ακριβώς ό,τι η εξαντλητική αναζήτηση.

Εκτέλεση από τον φάκελο του project:  python -m unittest discover tests -v
"""
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from mdindex import TREES, BruteForce

INF = float("inf")


def random_point(rng):
    """Μιμείται τα πραγματικά δεδομένα: λίγες τιμές Score, πολλοί μηδενικοί ψήφοι."""
    den = rng.choice([0, 0, 0, 1, 2, rng.randrange(60)])
    return (rng.choice([1, 2, 3, 4, 5, 5, 5]), rng.randrange(300) * 86400,
            rng.randint(0, den), den)


def random_box(rng):
    a, b = random_point(rng), random_point(rng)
    lo, hi = [list(t) for t in zip(*(sorted(x) for x in zip(a, b)))]
    if rng.random() < 0.3:                      # ανοιχτό άκρο, π.χ. "Num >= 10"
        lo[rng.randrange(4)] = -INF
        hi[rng.randrange(4)] = INF
    return lo, hi


class TestIndexes(unittest.TestCase):
    def each_tree(self):
        for key, cls in TREES.items():
            with self.subTest(tree=key):
                yield cls

    def assert_same(self, tree, brute, rng, rounds=40):
        for _ in range(rounds):
            lo, hi = random_box(rng)
            got = tree.range_query(lo, hi)
            self.assertEqual(sorted(got), sorted(brute.range_query(lo, hi)))
            q, k = random_point(rng), rng.choice([1, 5, 20])
            self.assertEqual([i for i, _ in tree.knn(q, k)],
                             [i for i, _ in brute.knn(q, k)])

    def make(self, cls, points):
        ids = range(1, len(points) + 1)
        return cls().build(points, ids), BruteForce().build(points, ids)

    def test_build(self):
        for cls in self.each_tree():
            rng = random.Random(1)
            for n in (1, 2, 17, 3000):
                tree, brute = self.make(cls, [random_point(rng) for _ in range(n)])
                self.assert_same(tree, brute, rng)

    def test_mixed_updates(self):
        for cls in self.each_tree():
            rng = random.Random(2)
            tree, brute = self.make(cls, [random_point(rng) for _ in range(800)])
            next_id = 801
            for step in range(4000):
                op = rng.random()
                if op < 0.4:
                    p = random_point(rng)
                    tree.insert(p, next_id), brute.insert(p, next_id)
                    next_id += 1
                else:
                    i = rng.choice(list(brute.data))
                    old = brute.data[i]
                    if op < 0.75:
                        self.assertTrue(tree.delete(old, i))
                        brute.delete(old, i)
                    else:
                        new = random_point(rng)
                        self.assertTrue(tree.update(i, old, new))
                        brute.update(i, old, new)
                if step % 400 == 0:
                    self.assert_same(tree, brute, rng, 10)
            self.assert_same(tree, brute, rng)

    def test_sorted_inserts(self):
        """Εισαγωγή με χρονική σειρά: η δύσκολη περίπτωση για την ισορροπία."""
        for cls in self.each_tree():
            rng = random.Random(3)
            points = [(5, t * 86400, 0, 0) for t in range(2000)]
            tree, brute = self.make(cls, points[:1])
            for i, p in enumerate(points[1:], start=2):
                tree.insert(p, i), brute.insert(p, i)
            self.assert_same(tree, brute, rng)

    def test_all_identical(self):
        for cls in self.each_tree():
            tree, brute = self.make(cls, [(5, 86400, 0, 0)] * 500)
            self.assert_same(tree, brute, random.Random(4))

    def test_delete_everything_then_reuse(self):
        for cls in self.each_tree():
            rng = random.Random(5)
            tree, brute = self.make(cls, [random_point(rng) for _ in range(300)])
            for i, p in list(brute.data.items()):
                self.assertTrue(tree.delete(p, i))
                brute.delete(p, i)
            self.assertEqual(tree.range_query([-INF] * 4, [INF] * 4), [])
            self.assertEqual(tree.knn((5, 0, 0, 0), 3), [])
            for i in range(1, 50):
                p = random_point(rng)
                tree.insert(p, i), brute.insert(p, i)
            self.assert_same(tree, brute, rng)

    def test_missing_delete(self):
        for cls in self.each_tree():
            tree, _ = self.make(cls, [(5, 0, 0, 0), (4, 86400, 1, 2)])
            self.assertFalse(tree.delete((5, 0, 0, 0), 999))    # λάθος Id
            self.assertFalse(tree.delete((1, 1, 1, 1), 1))      # λάθος σημείο
            self.assertFalse(tree.update(999, (5, 0, 0, 0), (1, 0, 0, 0)))
            self.assertEqual(sorted(tree.range_query([-INF] * 4, [INF] * 4)), [1, 2])


class TestKDTreeBalance(unittest.TestCase):
    def test_height(self):
        tree = TREES["kd"]().build([(5, t, 0, 0) for t in range(1023)], range(1023))
        self.assertEqual(tree.height(), 10)                     # τέλεια ισορροπία
        for t in range(1023, 5000):
            tree.insert((5, t, 0, 0), t)
        self.assertLess(tree.height(), 30)                      # αντί για ~4000


if __name__ == "__main__":
    unittest.main()
