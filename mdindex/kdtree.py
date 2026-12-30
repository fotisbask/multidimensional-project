"""k-d Tree.

Κάθε κόμβος κρατά ένα σημείο και χωρίζει τα υπόλοιπα στα δύο ως προς μία διάσταση.
Η διάσταση αλλάζει κυκλικά με το βάθος: Score -> Time -> Num -> Den -> Score ...

Τρεις σχεδιαστικές επιλογές:
* Ισοβαθμίες: το Score έχει μόνο 5 τιμές, άρα "μικρότερο/μεγαλύτερο" δεν αρκεί για
  να χωριστούν τα σημεία στη μέση. Σε ισοβαθμία συγκρίνουμε και τις επόμενες
  διαστάσεις κυκλικά (superkey), οπότε δύο διαφορετικά σημεία ποτέ δεν ισοβαθμούν.
* Εισαγωγή: αν ένα μονοπάτι γίνει πολύ βαθύ, ξαναχτίζεται μόνο το υποδέντρο που
  έχασε την ισορροπία του (τεχνική scapegoat tree).
* Διαγραφή: ο κόμβος μένει κενός ως διαχωριστής. Όταν οι κενοί γίνουν περισσότεροι
  από τους μισούς, το δέντρο ξαναχτίζεται.

Πολυπλοκότητα (n διαφορετικά σημεία, k διαστάσεις, m αποτελέσματα):
  Build O(n log² n) | Insert/Delete O(log² n) / O(log n) amortized
  Range O(n^(1-1/k) + m) στη χειρότερη περίπτωση | Μνήμη O(n)
"""
from math import log

from .base import KBest, MultiDimIndex, group_by_point

ALPHA = 0.7     # ένα παιδί δεν πρέπει να έχει πάνω από το 70% του υποδέντρου


class Node:
    __slots__ = ("point", "ids", "axis", "left", "right", "size")

    def __init__(self, point, ids, axis):
        self.point = point
        self.ids = ids          # κενό σύνολο = διαγραμμένο σημείο
        self.axis = axis
        self.left = None
        self.right = None
        self.size = 1           # κόμβοι του υποδέντρου, μαζί με τους κενούς


def superkey(p, axis):
    """Κλειδί σύγκρισης που ξεκινά από τη διάσταση axis και συνεχίζει κυκλικά."""
    return p[axis:] + p[:axis]


class KDTree(MultiDimIndex):
    name = "k-d Tree"

    def __init__(self, scale=None):
        super().__init__(scale)
        self.root = None
        self.dead = 0           # πόσοι κόμβοι είναι κενοί

    # ---------- Κατασκευή ----------
    def build(self, points, ids):
        self._fit_scale(points)
        self.root = self._build(list(group_by_point(points, ids).items()), 0)
        self.dead = 0
        return self

    def _build(self, items, axis):
        """items: [(σημείο, Id)]. Ο διάμεσος γίνεται ρίζα, τα μισά πάνε σε κάθε πλευρά."""
        if not items:
            return None
        items.sort(key=lambda it: superkey(it[0], axis))
        mid = len(items) // 2
        node = Node(*items[mid], axis)
        nxt = (axis + 1) % len(node.point)
        node.left = self._build(items[:mid], nxt)
        node.right = self._build(items[mid + 1:], nxt)
        node.size = len(items)
        return node

    @staticmethod
    def _alive_items(node):
        """Τα μη κενά σημεία ενός υποδέντρου."""
        out, stack = [], [node]
        while stack:
            n = stack.pop()
            if n is None:
                continue
            if n.ids:
                out.append((n.point, n.ids))
            stack.append(n.left)
            stack.append(n.right)
        return out

    # ---------- Ενημερώσεις ----------
    def _find(self, point):
        node = self.root
        while node is not None and node.point != point:
            before = superkey(point, node.axis) < superkey(node.point, node.axis)
            node = node.left if before else node.right
        return node

    def insert(self, point, id_):
        point = tuple(point)
        path, node = [], self.root
        while node is not None:
            if node.point == point:             # το σημείο υπάρχει ήδη
                if not node.ids:
                    self.dead -= 1
                node.ids.add(id_)
                return
            path.append(node)
            before = superkey(point, node.axis) < superkey(node.point, node.axis)
            node = node.left if before else node.right

        if not path:
            self.root = Node(point, {id_}, 0)
            return
        parent = path[-1]
        new = Node(point, {id_}, (parent.axis + 1) % len(point))
        if before:
            parent.left = new
        else:
            parent.right = new
        for n in path:
            n.size += 1
        if len(path) > log(self.root.size, 1 / ALPHA) + 1:
            self._rebalance(path)

    def _rebalance(self, path):
        """Ξαναχτίζει το χαμηλότερο υποδέντρο του μονοπατιού που έχασε την ισορροπία του."""
        for depth in range(len(path) - 1, -1, -1):
            node = path[depth]
            biggest = max(c.size if c else 0 for c in (node.left, node.right))
            if biggest > ALPHA * node.size:
                break
        else:
            return
        fresh = self._build(self._alive_items(node), node.axis)
        removed = node.size - (fresh.size if fresh else 0)      # κενοί που πετάχτηκαν
        self.dead -= removed
        if depth == 0:
            self.root = fresh
            return
        parent = path[depth - 1]
        if parent.left is node:
            parent.left = fresh
        else:
            parent.right = fresh
        for n in path[:depth]:
            n.size -= removed

    def delete(self, point, id_):
        node = self._find(tuple(point))
        if node is None or id_ not in node.ids:
            return False
        node.ids.remove(id_)
        if not node.ids:
            self.dead += 1
            if self.dead * 2 > self.root.size:
                self.root = self._build(self._alive_items(self.root), 0)
                self.dead = 0
        return True

    # ---------- Ερωτήματα ----------
    def range_query(self, lo, hi):
        out, stack = [], [self.root]
        while stack:
            node = stack.pop()
            if node is None:
                continue
            p, axis = node.point, node.axis
            if node.ids and all(a <= x <= b for a, x, b in zip(lo, p, hi)):
                out.extend(node.ids)
            # Μπαίνουμε σε μια πλευρά μόνο αν το ορθογώνιο φτάνει ως εκεί
            if lo[axis] <= p[axis]:
                stack.append(node.left)
            if p[axis] <= hi[axis]:
                stack.append(node.right)
        return out

    def knn(self, q, k):
        best = KBest(k)
        if k > 0:
            self._knn(self.root, q, best, 0.0, (0.0,) * len(q))
        return best.result()

    def _knn(self, node, q, best, region2, offsets):
        """region2: ελάχιστη απόσταση² του q από την περιοχή του κόμβου.
        offsets: πόσο συνεισφέρει σε αυτήν κάθε διάσταση."""
        if node is None or region2 > best.bound():
            return
        if node.ids:
            best.add(self.dist2(node.point, q), node.ids)
        axis = node.axis
        diff = q[axis] - node.point[axis]
        near, far = (node.left, node.right) if diff < 0 else (node.right, node.left)
        self._knn(near, q, best, region2, offsets)      # πρώτα η πλευρά του q

        across = (diff * self.weights[axis]) ** 2       # απόσταση ως την άλλη πλευρά
        self._knn(far, q, best, region2 - offsets[axis] + across,
                  offsets[:axis] + (across,) + offsets[axis + 1:])

    # ---------- Διαγνωστικά ----------
    def height(self):
        best, stack = 0, [(self.root, 1)]
        while stack:
            node, d = stack.pop()
            if node:
                best = max(best, d)
                stack += [(node.left, d + 1), (node.right, d + 1)]
        return best
