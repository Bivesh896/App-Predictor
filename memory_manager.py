"""
AdaptiveMem — Memory Orchestrator + Evaluation
Compares AdaptiveMem vs LRU vs FIFO on simulated Android workloads.

Author: Bivesh Kumar Dalai | Team Arbitrash | Samsung EnnovateX 2026
"""

import argparse
import pickle
import numpy as np
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Dict, List

from simulator import UserTrace, AppEvent, APP_RAM_MB, AppID, N_APPS, APP_NAMES


TOTAL_RAM_MB = 6144
MAX_BG_APPS  = 12


# ─────────────────────────────────────────────────────────────
# Baseline policies
# ─────────────────────────────────────────────────────────────

class LRUPolicy:
    """Standard Android-style Least Recently Used eviction."""

    def __init__(self):
        self.cache: OrderedDict = OrderedDict()  # app_id → ram_MB
        self.ram_used = 0.0

    def access(self, app_id: int) -> bool:
        """Returns True if app was warm (cache hit)."""
        hit = app_id in self.cache
        ram_needed = APP_RAM_MB[AppID(app_id)]
        # Move to front (most recently used)
        if hit:
            self.cache.move_to_end(app_id)
        else:
            # Evict until we have space
            while self.ram_used + ram_needed > TOTAL_RAM_MB * 0.85 and self.cache:
                _, evicted_ram = self.cache.popitem(last=False)
                self.ram_used -= evicted_ram
            self.cache[app_id] = ram_needed
            self.ram_used += ram_needed
        return hit


class FIFOPolicy:
    """First In First Out eviction."""

    def __init__(self):
        self.queue: deque = deque()
        self.app_set = set()
        self.ram_used = 0.0

    def access(self, app_id: int) -> bool:
        hit = app_id in self.app_set
        ram_needed = APP_RAM_MB[AppID(app_id)]
        if not hit:
            while self.ram_used + ram_needed > TOTAL_RAM_MB * 0.85 and self.queue:
                old = self.queue.popleft()
                self.app_set.discard(old)
                self.ram_used -= APP_RAM_MB[AppID(old)]
            self.queue.append(app_id)
            self.app_set.add(app_id)
            self.ram_used += ram_needed
        return hit


# ─────────────────────────────────────────────────────────────
# AdaptiveMem Policy (predictor-guided)
# ─────────────────────────────────────────────────────────────

class AdaptiveMemPolicy:
    """
    Prediction-guided memory management.
    Instead of evicting the least-recently-used app, evicts the app
    predicted to be LEAST LIKELY to be used next.
    Uses a simple frequency predictor when full LSTM is not loaded.
    """

    def __init__(self, lookahead: int = 5):
        self.cache: Dict[int, float] = {}     # app_id → ram_MB
        self.ram_used = 0.0
        self.history: deque = deque(maxlen=20)
        self.lookahead = lookahead
        # Frequency-based predictor (replaces LSTM in eval mode)
        self.transition_counts = np.zeros((N_APPS, N_APPS))
        self.usage_counts = np.zeros(N_APPS)

    def _update_predictor(self, from_app: int, to_app: int):
        self.transition_counts[from_app, to_app] += 1
        self.usage_counts[to_app] += 1

    def _predict_next_probs(self, last_app: int) -> np.ndarray:
        """Predict next-app probabilities using Markov chain."""
        row = self.transition_counts[last_app]
        if row.sum() > 0:
            return row / row.sum()
        # Fallback: uniform
        freq = self.usage_counts.copy()
        if freq.sum() > 0:
            return freq / freq.sum()
        return np.ones(N_APPS) / N_APPS

    def _least_valuable_evict(self, last_app: int) -> int:
        """Find background app with lowest predicted future value."""
        if not self.cache:
            return -1
        probs = self._predict_next_probs(last_app)
        # Score each cached app by its predicted probability
        scores = {app_id: probs[app_id] for app_id in self.cache}
        return min(scores, key=scores.get)

    def access(self, app_id: int) -> bool:
        hit = app_id in self.cache
        ram_needed = APP_RAM_MB[AppID(app_id)]
        last_app = self.history[-1] if self.history else 0

        if not hit:
            while self.ram_used + ram_needed > TOTAL_RAM_MB * 0.85 and self.cache:
                victim = self._least_valuable_evict(last_app)
                if victim == -1:
                    break
                self.ram_used -= self.cache.pop(victim)
            self.cache[app_id] = ram_needed
            self.ram_used += ram_needed

        if self.history:
            self._update_predictor(int(self.history[-1]), app_id)
        self.history.append(app_id)
        return hit


# ─────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────

@dataclass
class EvalResult:
    policy_name: str
    hit_rate: float
    kill_rate: float
    avg_ram_pressure: float
    total_events: int
    hits: int
    kills: int


def evaluate_policy(policy, trace: UserTrace, policy_name: str) -> EvalResult:
    hits, kills, ram_samples = 0, 0, []
    prev_cache_size = 0

    for event in trace.events:
        warm = policy.access(event.app_id)
        if warm:
            hits += 1
        # Proxy for kills: when cache shrinks
        if hasattr(policy, 'cache'):
            cur_size = len(policy.cache)
            if cur_size < prev_cache_size:
                kills += prev_cache_size - cur_size
            prev_cache_size = cur_size
        ram_samples.append(getattr(policy, 'ram_used', 0) / TOTAL_RAM_MB)

    n = len(trace.events)
    return EvalResult(
        policy_name=policy_name,
        hit_rate=hits / n,
        kill_rate=kills / n,
        avg_ram_pressure=np.mean(ram_samples),
        total_events=n,
        hits=hits,
        kills=kills,
    )


def compare_policies(traces: List[UserTrace]):
    """Compare LRU, FIFO, and AdaptiveMem across all user traces."""
    policies = {
        "LRU": lambda: LRUPolicy(),
        "FIFO": lambda: FIFOPolicy(),
        "AdaptiveMem": lambda: AdaptiveMemPolicy(),
    }

    print(f"\n{'Policy':<14} {'Hit Rate':>10} {'Kill Rate':>11} {'Avg RAM%':>9}")
    print("─" * 48)

    all_results = {name: [] for name in policies}

    for trace in traces:
        for name, factory in policies.items():
            result = evaluate_policy(factory(), trace, name)
            all_results[name].append(result)

    for name in policies:
        results = all_results[name]
        avg_hit  = np.mean([r.hit_rate for r in results])
        avg_kill = np.mean([r.kill_rate for r in results])
        avg_ram  = np.mean([r.avg_ram_pressure for r in results])
        print(f"{name:<14} {avg_hit:>10.3f} {avg_kill:>11.3f} {avg_ram:>9.3f}")

    # Improvement over LRU
    lru_hit = np.mean([r.hit_rate for r in all_results["LRU"]])
    am_hit  = np.mean([r.hit_rate for r in all_results["AdaptiveMem"]])
    print(f"\nAdaptiveMem vs LRU — Hit rate improvement: {(am_hit - lru_hit):.3f} ({(am_hit/lru_hit - 1)*100:.1f}%)")


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AdaptiveMem Memory Manager Evaluation")
    parser.add_argument("--mode", choices=["eval", "compare"], default="compare")
    parser.add_argument("--data", default="synthetic_traces.pkl")
    parser.add_argument("--predictor", choices=["lru", "lstm"], default="lru")
    args = parser.parse_args()

    try:
        with open(args.data, "rb") as f:
            data = pickle.load(f)
        traces = data["traces"]
        print(f"Loaded {len(traces)} user traces")
    except FileNotFoundError:
        print(f"Data not found. Run: python simulator.py --mode generate first")
        exit(1)

    if args.mode == "compare":
        compare_policies(traces)
    elif args.mode == "eval":
        trace = traces[0]
        policy = LRUPolicy() if args.predictor == "lru" else AdaptiveMemPolicy()
        result = evaluate_policy(policy, trace, args.predictor.upper())
        print(f"\n{result.policy_name} on User 0:")
        print(f"  Hit Rate  : {result.hit_rate:.3f}")
        print(f"  Kill Rate : {result.kill_rate:.3f}")
        print(f"  Events    : {result.total_events}")
