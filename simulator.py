"""
Android Usage Trace Simulator
Generates synthetic mobile app usage sequences with realistic patterns:
- Time-of-day preferences (morning news, evening social, night music)
- Weekly periodicity (weekday vs weekend routines)
- RAM pressure events
- KV cache workload simulation for on-device LLM

Author: Bivesh Kumar Dalai | Team Arbitrash | Samsung EnnovateX 2026
"""

import argparse
import pickle
import numpy as np
from dataclasses import dataclass, field
from typing import List, Dict, Optional
from enum import IntEnum

np.random.seed(42)


# ─────────────────────────────────────────────────────────────
# App definitions
# ─────────────────────────────────────────────────────────────

class AppID(IntEnum):
    GMAIL       = 0
    CHROME      = 1
    YOUTUBE     = 2
    WHATSAPP    = 3
    INSTAGRAM   = 4
    MAPS        = 5
    SPOTIFY     = 6
    CAMERA      = 7
    CALCULATOR  = 8
    GALAXY_AI   = 9   # On-device LLM agent
    CALENDAR    = 10
    SETTINGS    = 11
    CLOCK       = 12
    GALLERY     = 13
    NEWS        = 14

N_APPS = len(AppID)
APP_NAMES = [a.name for a in AppID]

# RAM requirement per app (in MB)
APP_RAM_MB = {
    AppID.GMAIL: 180, AppID.CHROME: 400, AppID.YOUTUBE: 350,
    AppID.WHATSAPP: 150, AppID.INSTAGRAM: 300, AppID.MAPS: 250,
    AppID.SPOTIFY: 120, AppID.CAMERA: 200, AppID.CALCULATOR: 30,
    AppID.GALAXY_AI: 800,  # LLM agent needs significant RAM
    AppID.CALENDAR: 80, AppID.SETTINGS: 50, AppID.CLOCK: 25,
    AppID.GALLERY: 180, AppID.NEWS: 160,
}

# KV cache required (MB) — only Galaxy AI uses significant KV cache
APP_KV_CACHE_MB = {a: 0 for a in AppID}
APP_KV_CACHE_MB[AppID.GALAXY_AI] = 400
APP_KV_CACHE_MB[AppID.CHROME] = 20  # web browsing cache


# ─────────────────────────────────────────────────────────────
# Usage probability matrices (time-of-day × app)
# ─────────────────────────────────────────────────────────────

def build_time_priors() -> np.ndarray:
    """Return (24, N_APPS) probability matrix for time-of-day priors."""
    priors = np.ones((24, N_APPS)) * 0.02  # background probability

    for hour in range(6, 9):    # Morning routine
        priors[hour, [AppID.GMAIL, AppID.NEWS, AppID.CLOCK, AppID.CALENDAR]] += 0.2

    for hour in range(9, 12):   # Work hours
        priors[hour, [AppID.GMAIL, AppID.CHROME, AppID.CALENDAR, AppID.MAPS]] += 0.2

    for hour in range(12, 14):  # Lunch
        priors[hour, [AppID.WHATSAPP, AppID.INSTAGRAM, AppID.NEWS, AppID.MAPS]] += 0.2

    for hour in range(14, 18):  # Afternoon work
        priors[hour, [AppID.GMAIL, AppID.CHROME, AppID.GALAXY_AI]] += 0.2

    for hour in range(18, 21):  # Evening social
        priors[hour, [AppID.INSTAGRAM, AppID.YOUTUBE, AppID.WHATSAPP, AppID.SPOTIFY]] += 0.25

    for hour in range(21, 24):  # Night
        priors[hour, [AppID.YOUTUBE, AppID.SPOTIFY, AppID.GALAXY_AI]] += 0.2

    # Normalize
    priors = priors / priors.sum(axis=1, keepdims=True)
    return priors


# ─────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────

@dataclass
class AppEvent:
    timestamp: float          # Unix timestamp
    app_id: int
    duration_sec: float       # How long the app was in foreground
    hour: int
    day_of_week: int          # 0=Monday
    is_weekend: bool
    ram_pressure: float       # 0.0 (free) to 1.0 (critical)
    battery_level: float      # 0.0 to 1.0


@dataclass
class UserTrace:
    user_id: int
    events: List[AppEvent] = field(default_factory=list)
    n_days: int = 0


# ─────────────────────────────────────────────────────────────
# Simulator
# ─────────────────────────────────────────────────────────────

class MobileUsageSimulator:
    def __init__(self, seed: int = 42):
        self.rng = np.random.RandomState(seed)
        self.time_priors = build_time_priors()

    def simulate_user(self, user_id: int, n_days: int = 30) -> UserTrace:
        trace = UserTrace(user_id=user_id, n_days=n_days)

        # User-specific app preference modifier (personalization)
        user_bias = self.rng.dirichlet(np.ones(N_APPS) * 2)

        # Simulate day by day
        base_ts = 1_700_000_000.0  # Nov 2023 as base
        battery = 1.0
        ram_pressure = 0.2

        for day in range(n_days):
            ts = base_ts + day * 86400
            day_of_week = day % 7
            is_weekend = day_of_week >= 5

            # Weekend: more social/entertainment, less work
            weekend_modifier = np.ones(N_APPS)
            if is_weekend:
                weekend_modifier[[AppID.YOUTUBE, AppID.INSTAGRAM, AppID.SPOTIFY]] = 1.5
                weekend_modifier[[AppID.GMAIL, AppID.CHROME]] = 0.6

            # Simulate events across the day
            prev_app = None
            hour = 7  # Day starts at 7am

            while hour < 23:
                # Decide next app
                hourly_probs = self.time_priors[int(hour)] * user_bias * weekend_modifier
                hourly_probs = hourly_probs / hourly_probs.sum()

                # Transition probability (sequential dependency)
                if prev_app is not None:
                    hourly_probs[prev_app] *= 0.3  # less likely to reuse same app immediately

                hourly_probs = hourly_probs / hourly_probs.sum()
                app_id = self.rng.choice(N_APPS, p=hourly_probs)

                # Duration (log-normal: short interactions are most common)
                duration = np.exp(self.rng.normal(3.5, 1.2))  # seconds
                duration = np.clip(duration, 5, 3600)

                # RAM pressure dynamics
                ram_in = APP_RAM_MB[AppID(app_id)]
                ram_pressure = np.clip(ram_pressure + ram_in / 3000, 0.1, 0.95)
                ram_pressure *= 0.97  # slow decay (GC)

                # Battery
                battery -= self.rng.uniform(0.0005, 0.002)
                battery = max(0.05, battery)

                trace.events.append(AppEvent(
                    timestamp=ts + hour * 3600 + self.rng.uniform(0, 3600),
                    app_id=app_id,
                    duration_sec=duration,
                    hour=int(hour),
                    day_of_week=day_of_week,
                    is_weekend=is_weekend,
                    ram_pressure=round(ram_pressure, 3),
                    battery_level=round(battery, 3),
                ))

                # Advance time
                hour_advance = duration / 3600 + self.rng.uniform(0.05, 0.3)
                hour = min(23.0, hour + hour_advance)
                prev_app = app_id

        trace.events.sort(key=lambda e: e.timestamp)
        return trace

    def simulate_dataset(self, n_users: int = 10, n_days: int = 30) -> List[UserTrace]:
        traces = []
        for uid in range(n_users):
            sim = MobileUsageSimulator(seed=42 + uid)
            trace = sim.simulate_user(uid, n_days)
            traces.append(trace)
            print(f"  User {uid}: {len(trace.events)} events over {n_days} days")
        return traces


# ─────────────────────────────────────────────────────────────
# Feature extraction
# ─────────────────────────────────────────────────────────────

def extract_sequences(traces: List[UserTrace], seq_len: int = 10):
    """
    Extract (X, y) sequences for predictor training.
    X: (N, seq_len, features) — history of events
    y: (N,) — next app_id
    Features per event: [app_id_onehot(15), hour_sin, hour_cos, is_weekend,
                         ram_pressure, battery_level, day_of_week_sin, day_of_week_cos]
    """
    X_all, y_all = [], []
    n_feat = N_APPS + 6  # one-hot + temporal + contextual

    for trace in traces:
        events = trace.events
        for i in range(seq_len, len(events)):
            seq = events[i - seq_len:i]
            target = events[i].app_id
            features = []
            for e in seq:
                onehot = np.zeros(N_APPS)
                onehot[e.app_id] = 1.0
                hour_sin = np.sin(2 * np.pi * e.hour / 24)
                hour_cos = np.cos(2 * np.pi * e.hour / 24)
                dow_sin  = np.sin(2 * np.pi * e.day_of_week / 7)
                dow_cos  = np.cos(2 * np.pi * e.day_of_week / 7)
                row = np.concatenate([
                    onehot,
                    [hour_sin, hour_cos, float(e.is_weekend), e.ram_pressure, dow_sin, dow_cos]
                ])
                features.append(row)
            X_all.append(features)
            y_all.append(target)

    return np.array(X_all, dtype=np.float32), np.array(y_all, dtype=np.int64)


# ─────────────────────────────────────────────────────────────
# Gymnasium-style environment
# ─────────────────────────────────────────────────────────────

class MemorySimEnv:
    """
    RL environment: agent decides KEEP / EVICT / PREWARM for each background app.
    State:  [ram_usage_frac, n_background_apps, predictions_onehot, hour_enc]
    Action: 0=KEEP, 1=EVICT, 2=PREWARM (for target app)
    Reward: -kill_penalty * kills - latency_penalty * cold_starts + cache_hit_bonus
    """

    TOTAL_RAM_MB = 6144  # 6 GB device

    def __init__(self, trace: UserTrace, predictor=None):
        self.trace = trace
        self.predictor = predictor
        self.reset()

    def reset(self):
        self.step_idx = 20
        self.ram_used = 1000.0  # MB
        self.background_apps = {}  # app_id → ram_MB
        self.kv_caches = {}        # app_id → cache_MB
        self.stats = {"kills": 0, "cold_starts": 0, "cache_hits": 0, "total": 0}
        return self._obs()

    def _obs(self):
        ram_frac = self.ram_used / self.TOTAL_RAM_MB
        n_bg = len(self.background_apps)
        event = self.trace.events[self.step_idx]
        hour_sin = np.sin(2 * np.pi * event.hour / 24)
        hour_cos = np.cos(2 * np.pi * event.hour / 24)
        return np.array([ram_frac, n_bg / 15, hour_sin, hour_cos,
                         event.ram_pressure, event.battery_level], dtype=np.float32)

    def step(self, action: int):
        event = self.trace.events[self.step_idx]
        app_id = event.app_id
        self.stats["total"] += 1

        reward = 0.0

        # Check if app is in background (warm start vs cold start)
        if app_id in self.background_apps:
            self.stats["cache_hits"] += 1
            reward += 1.0  # warm start bonus
        else:
            self.stats["cold_starts"] += 1
            reward -= 0.5  # cold start penalty
            # App needs RAM → possibly evict
            needed = APP_RAM_MB[AppID(app_id)]
            while self.ram_used + needed > self.TOTAL_RAM_MB * 0.9 and self.background_apps:
                # Kill LRU app
                victim = next(iter(self.background_apps))
                self.ram_used -= self.background_apps.pop(victim)
                self.stats["kills"] += 1
                reward -= 1.0  # kill penalty

        # Register app in foreground → background after
        self.background_apps[app_id] = APP_RAM_MB[AppID(app_id)]
        self.ram_used += APP_RAM_MB[AppID(app_id)]

        # Advance
        self.step_idx += 1
        done = self.step_idx >= len(self.trace.events) - 1
        return self._obs(), reward, done, self.stats.copy()


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AdaptiveMem Usage Simulator")
    parser.add_argument("--mode", choices=["generate", "stats"], default="generate")
    parser.add_argument("--n_users", type=int, default=10)
    parser.add_argument("--n_days", type=int, default=30)
    parser.add_argument("--output", default="synthetic_traces.pkl")
    args = parser.parse_args()

    if args.mode == "generate":
        sim = MobileUsageSimulator()
        traces = sim.simulate_dataset(args.n_users, args.n_days)
        X, y = extract_sequences(traces)
        print(f"\nSequences: X={X.shape}, y={y.shape}")
        with open(args.output, "wb") as f:
            pickle.dump({"traces": traces, "X": X, "y": y}, f)
        print(f"Saved: {args.output}")

    elif args.mode == "stats":
        with open(args.output, "rb") as f:
            data = pickle.load(f)
        traces = data["traces"]
        for t in traces:
            app_counts = np.bincount([e.app_id for e in t.events], minlength=N_APPS)
            top3 = np.argsort(app_counts)[::-1][:3]
            print(f"User {t.user_id}: {len(t.events)} events | "
                  f"Top apps: {[APP_NAMES[i] for i in top3]}")
