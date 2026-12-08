"""Reproducibility helpers."""
import random

def seed_random(seed: int) -> None:
    """Seed Python's random generator."""
    random.seed(seed)
