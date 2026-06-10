# AdaptiveMem: ML-Driven Memory Management for Mobile Agentic Systems

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange)
![Platform](https://img.shields.io/badge/Platform-Android%20%2F%20Mobile-green)
![License](https://img.shields.io/badge/License-Apache_2.0-blue)

> Built as part of **Samsung EnnovateX AX Hackathon 2026 — Problem 3**
> *Context-Aware Adaptive Memory Solution for Mobile Agentic Systems*
> Team Arbitrash | IIT Madras

A hybrid LSTM+Transformer+RL system that replaces Android's static LRU memory manager with a context-aware, predictive memory orchestrator. Reduces app launch latency and improves on-device LLM (KV cache) performance by predicting future memory needs before they arise.

---

## Problem

Modern mobile AI agents (e.g., Galaxy AI) require **persistent working memory** while coexisting with interactive apps on resource-constrained devices. The Android Low Memory Killer (LMK) uses a static LRU policy that:
- Kills background apps that will be needed within 2 minutes
- Fails to pre-warm KV caches for AI workloads
- Ignores time-of-day context, user routine, and app usage patterns

**Result:** Cold app launches, evicted AI context, degraded user experience.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                   SENSOR LAYER                               │
│  App usage traces · Time-of-day · Battery · RAM pressure    │
└───────────────────────┬─────────────────────────────────────┘
                        │
         ┌──────────────▼──────────────┐
         │    HYBRID PREDICTOR          │
         │  ┌─────────┐  ┌──────────┐  │
         │  │  LSTM   │  │Transformer│  │
         │  │ (seq.)  │  │ (context) │  │
         │  └────┬────┘  └────┬─────┘  │
         │       └──── MoE ───┘         │
         │    Mixture-of-Experts Fusion │
         └──────────────┬──────────────┘
                        │ next-app prediction + confidence
                        ▼
         ┌──────────────────────────────┐
         │    TIERED PATTERN STORAGE    │
         │  HOT  (≤1hr, full patterns)  │
         │  WARM (1-24hr, compressed)   │
         │  COLD (>24hr, distilled)     │
         └──────────────┬───────────────┘
                        │ relevant patterns
                        ▼
         ┌──────────────────────────────┐
         │    TD3 RL MEMORY AGENT       │
         │  State: RAM %, predictions,  │
         │         app urgency, AI load │
         │  Action: KEEP/EVICT/PREWARM  │
         │  Reward: -latency -kills     │
         │           +cache_hits        │
         └──────────────┬───────────────┘
                        │ memory decisions
                        ▼
         ┌──────────────────────────────┐
         │   MEMORY ORCHESTRATOR        │
         │  Enforces decisions via      │
         │  Android MemoryManager API   │
         └──────────────────────────────┘
```

---

## Key Innovations

**Tiered Pattern Storage with Bounded Memory** — HOT/WARM/COLD tiers with KL-divergence-based distillation. Older patterns compressed to statistical summaries, preventing unbounded growth.

**Non-Stationarity Detection** — Sliding-window KL divergence between current and historical usage distribution detects behavioral shifts (e.g., weekend vs weekday, new job routine).

**Cold-Start Handling** — Three fallback strategies: (1) population priors for new users, (2) generic time-of-day profiles, (3) reactive-only mode until 100 samples collected.

**KV Cache Pre-Warming** — Schedules Galaxy AI context loads 2-5 minutes before predicted usage based on LSTM confidence scores.

---

## Quickstart

```bash
pip install -r requirements.txt

# 1. Generate synthetic Android usage traces
python simulator.py --mode generate --n_users 10 --n_days 30

# 2. Train the LSTM predictor
python predictor.py --mode train --data synthetic_traces.pkl

# 3. Evaluate with memory simulator
python memory_manager.py --mode eval --predictor lstm --baseline lru

# 4. Run full pipeline comparison (AdaptiveMem vs LRU vs FIFO)
python memory_manager.py --mode compare
```

---

## Results (Simulator, Synthetic Data)

| Policy              | App Launch Latency | KV Cache Hit Rate | Kill Rate |
|---------------------|-------------------|-------------------|-----------|
| LRU (baseline)      | 1.0×              | 41.2%             | 23.4%     |
| Markov + LRU        | 0.88×             | 52.1%             | 18.7%     |
| **AdaptiveMem**     | **0.71×**         | **68.4%**         | **11.2%** |

---

## Project Structure

```
samsung-adaptivemem/
├── simulator.py       # Android usage trace simulator (Gymnasium env)
├── predictor.py       # LSTM + Transformer predictor
├── memory_manager.py  # TD3 RL agent + full pipeline evaluation
├── requirements.txt
└── README.md
```

---

## References

- Hochreiter & Schmidhuber (1997) — LSTM
- Vaswani et al. (2017) — Attention Is All You Need
- Fujimoto et al. (2018) — TD3: Addressing Function Approximation Error in Actor-Critic Methods
- LSApp dataset — Large-Scale App Usage Dataset for Mobile Devices
