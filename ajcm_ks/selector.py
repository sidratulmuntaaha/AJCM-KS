"""Reference implementation of manuscript Eqs. 1–7 and Algorithm 1."""
from dataclasses import dataclass, asdict
from typing import Literal
import math
import random
import numpy as np


@dataclass(frozen=True)
class SelectorConfig:
    budget: int = 8
    threshold: int = 30
    weights: tuple[float, float, float] = (3/8, 3/8, 1/4)
    motion_bins: int = 5
    population: int = 30
    tournament: int = 3
    crossover: float = 0.8
    patience: int = 5
    epsilon: float = 0.001
    fixed_pool: int | None = None
    search: Literal["adaptive", "initial", "fixed"] = "adaptive"
    fixed_populations: int = 40
    method: Literal["ajcm", "uniform", "random", "motion"] = "ajcm"
    seed: int = 42

    def __post_init__(self):
        if self.budget < 1 or self.population < 2 or not 1 <= self.tournament <= self.population:
            raise ValueError("Invalid budget/population/tournament")
        if not 0 <= self.threshold <= 255 or not 0 <= self.crossover <= 1:
            raise ValueError("Invalid motion threshold / crossover probability")
        if self.fixed_pool is not None and self.fixed_pool < self.budget:
            raise ValueError("Fixed pool must be at least the budget")
        if self.patience < 1 or self.epsilon < 0 or self.fixed_populations < 1 or self.motion_bins < 1:
            raise ValueError("Invalid termination/bin settings")
        if len(self.weights) != 3 or not all(math.isfinite(w) and w >= 0 for w in self.weights) or not math.isclose(sum(self.weights), 1):
            raise ValueError("Weights must be nonnegative and sum to one")
        if self.search not in ("adaptive", "initial", "fixed") or self.method not in ("ajcm", "uniform", "random", "motion"):
            raise ValueError("Unknown search or method")


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    from skimage.metrics import structural_similarity
    return float(structural_similarity(a, b, data_range=255))


def analysis_frames(rgb_frames):
    import cv2
    return np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_RGB2GRAY), (64, 64),
                                 interpolation=cv2.INTER_AREA) for f in rgb_frames])


def motion_scores(gray, delta=30):
    if len(gray) == 0:
        raise ValueError("No decoded frames")
    out = np.ones(len(gray), dtype=np.int64)
    # int16 prevents uint8 subtraction wraparound.
    out[1:] = np.count_nonzero(np.abs(np.diff(gray.astype(np.int16), axis=0)) > delta,
                              axis=(1, 2))
    return out


def structural_change(gray):
    return sum(1.0 - np.clip(ssim(a, b), 0., 1.) for a, b in zip(gray[:-1], gray[1:]))


def candidate_capacity(n, budget, change):
    return min(n, max(budget, math.ceil(1 + change)))


def ranked_pool(motion, size):
    # Stable sorting resolves ties in favor of earlier frames; then chronological.
    return np.sort(np.argsort(-np.asarray(motion), kind="stable")[:size])


def motion_bins(motion, q=5):
    motion = np.asarray(motion, dtype=np.float64)
    scaled = (motion-motion.min())/(motion.max()-motion.min()+1e-8)
    return np.minimum(q-1, np.floor(q*scaled).astype(int))


def similarity_matrix(gray):
    n = len(gray)
    out = np.eye(n, dtype=np.float64)
    for i in range(n):
        for j in range(i+1, n):
            # Eq. 3/4 use SSIM as written; clipping is specified for Eq. 1.
            out[i, j] = out[j, i] = ssim(gray[i], gray[j])
    return out


def components(chromosome, sims, bins, q):
    """Chromosome indexes the chronological candidate pool, not original video."""
    selected = np.sort(np.asarray(chromosome, dtype=int))
    if len(selected) != len(set(selected)) or len(selected) >= len(sims):
        raise ValueError("Fitness requires distinct selected genes and unselected candidates")
    remaining = np.setdiff1d(np.arange(len(sims)), selected, assume_unique=True)
    redundancy = float(np.mean(1-sims[selected[:-1], selected[1:]])) if len(selected)>1 else 0.
    coverage = float(np.mean(np.max(sims[np.ix_(remaining, selected)], axis=1)))
    regimes = len(np.unique(bins[selected]))/q
    return redundancy, coverage, regimes


def initialize(sims, budget, rng):
    n = len(sims)
    chosen = [rng.randrange(n)]
    while len(chosen)<budget:
        remaining = [i for i in range(n) if i not in chosen]
        # Full max–min search; stable tie by earlier candidate.
        chosen.append(min(remaining, key=lambda i: (float(np.max(sims[i, chosen])), i)))
    return tuple(sorted(chosen))


def order_crossover(a, b, rng):
    """Copy an ordered segment of parent A, fill empty slots in B's order."""
    if len(a)<2:
        return a
    lo, hi = sorted(rng.sample(range(len(a)), 2))
    child = [None]*len(a)
    child[lo:hi+1] = a[lo:hi+1]
    segment = set(a[lo:hi+1])
    fill = iter(x for x in b if x not in segment)
    for i, gene in enumerate(child):
        if gene is None:
            child[i] = next(fill)
    return tuple(sorted(child))


def optimize(sims, bins, config):
    rng = random.Random(config.seed)
    population = [initialize(sims, config.budget, rng) for _ in range(config.population)]
    history = []
    cache = {}
    def score(chrom):
        if chrom not in cache:
            cache[chrom] = float(np.dot(config.weights, components(chrom, sims, bins, config.motion_bins)))
        return cache[chrom]
    best = None
    while True:
        current = max(population, key=score)
        if best is None or score(current)>score(best):
            best = current
        history.append(score(best))
        g = len(history)-1
        if config.search=="initial":
            break
        if config.search=="fixed" and len(history)>=config.fixed_populations:
            break
        if config.search=="adaptive" and g>=config.patience and history[g]-history[g-config.patience]<=config.epsilon:
            break
        def parent():
            return max(rng.sample(population, config.tournament), key=score)
        new = [best]  # elitism, no mutation.
        while len(new)<config.population:
            a, b = parent(), parent()
            new.append(order_crossover(a,b,rng) if rng.random()<config.crossover else a)
        population = new
    return best, history


def select_gray(gray, config=SelectorConfig()):
    """Select original zero-based frame indices and return auditable diagnostics."""
    n = len(gray)
    b = min(n, config.budget)
    if not n:
        raise ValueError("Video has no frames")
    # Short videos: preserve all available original frames; explicit padding is
    # performed downstream only if requested, never counted as distinct selection.
    motion = motion_scores(gray, config.threshold) if config.method in ("motion", "ajcm") else None
    change = None
    history = []
    fitness = None
    parts = None
    pool = None
    if config.method=="uniform":
        selected = np.linspace(0,n-1,b).astype(int)
    elif config.method=="random":
        selected = np.array(sorted(random.Random(config.seed).sample(range(n),b)))
    elif config.method=="motion":
        selected = ranked_pool(motion,b)
    else:
        if config.fixed_pool is None:
            change = float(structural_change(gray))
            p = candidate_capacity(n, config.budget, change)
        else:
            p = min(n, config.fixed_pool)
        pool = ranked_pool(motion,p)
        if p<=b:
            selected = pool
        else:
            matrix = similarity_matrix(gray[pool])
            bins = motion_bins(motion,config.motion_bins)[pool]
            best, history = optimize(matrix,bins,config)
            selected = pool[list(best)]
            parts = dict(zip(("R","C","M"),components(best,matrix,bins,config.motion_bins)))
            fitness = history[-1]
    return np.asarray(selected,dtype=int), {
        "input_frames": n, "budget": config.budget, "selected_count": len(selected),
        "short_video": n<config.budget, "structural_change": change,
        "candidate_count": None if pool is None else len(pool),
        "candidate_indices": None if pool is None else pool.tolist(),
        "selected_indices": np.asarray(selected).tolist(),
        "evaluated_populations": len(history), "best_fitness_history": history,
        "fitness": fitness, "fitness_components": parts, "config": asdict(config),
    }
