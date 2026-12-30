"""Πολυδιάστατα ευρετήρια για 4D σημεία (Score, Time, Numerator, Denominator)."""
from .base import MultiDimIndex
from .brute import BruteForce
from .kdtree import KDTree

# Τα δέντρα που συγκρίνουμε. Οι έλεγχοι και τα πειράματα διατρέχουν αυτόν τον πίνακα.
TREES = {"kd": KDTree}
