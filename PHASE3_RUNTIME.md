# Phase 3 — Runtime Validation

**One-line summary:** Under llama.cpp (Q4_K_M) one suggestion takes about a quarter to a half of the Phase 1 time on the same machine. Q8_0 was not faster. Scored with the Phase 2.0 metric, its suggestions are as good as the Phase 1 ones within the intervals. With the llama.cpp suggestions and times, the frozen invocation rule gives nearly the same call and missed shares as before.

## Progress

- [x] **Phase 3a** — llama.cpp / GGUF: latency for Q4_K_M and Q8_0, with and without the prompt cache; frozen rule rerun with the llama.cpp times; quality checked with the Phase 2.0 metric
- [ ] **Phase 3b** — LiteRT-LM (optional)

The invocation policy itself is described in `PHASE2A_POLICY_PLAN.md`.

---

## Phase 3a — llama.cpp

**Question.** How long does a suggestion take under a production-style runtime, and do the policy results change with those times?

**Setup.** The same model (Qwen3-0.6B) as a GGUF file, served by `llama-server` on the same machine. `src/bench_llama.py` sends the Phase 1 prefixes as raw text with the Phase 1 sampling settings (temperature 0.8, top_k 50, top_p 0.95) and the Phase 1 stopping rules, and measures the time until one suggestion is complete. Each prefix is sent once without the prompt cache and once with it (cut points of a message in order).

**Latency, all 240 messages (4,510 prefixes), median ms [90th percentile].**

| granularity | n | Hugging Face fp32 (Phase 1) | llama.cpp Q4_K_M, no cache | llama.cpp Q4_K_M, cache | median tokens |
|---|---|---|---|---|---|
| partial_word | 910 | 98 [169] | 45 [61] | 45 [71] | 2 |
| next_word | 1,200 | 92 [142] | 41 [50] | 38 [53] | 2 |
| phrase | 1,200 | 266 [395] | 68 [89] | 64 [88] | 5 |
| sentence | 1,200 | 553 [1527] | 145 [356] | 140 [364] | 14 |

**Q4_K_M against Q8_0, first 20 messages (383 prefixes), median ms with cache.**

| granularity | Q4_K_M | Q8_0 |
|---|---|---|
| partial_word | 38 | 45 |
| next_word | 36 | 40 |
| phrase | 56 | 75 |
| sentence | 137 | 158 |

**Frozen rule with the llama.cpp times** (`src/swap_latency.py` replaces only the latency in a copy of the Phase 1 results; `src/eval_frozen.py` as for the second-dataset check, `PHASE2A_POLICY_PLAN.md` §1.6).

| group | calls % | missed %, Phase 1 times | missed %, llama.cpp Q4_K_M times | value/call (always), Phase 1 → llama.cpp |
|---|---|---|---|---|
| sentence | 38.3 [34–42] | 31.1 [24–39] | 31.4 [25–39] | 0.25 (0.17) → 0.29 (0.20) |
| word-level mix | 54.1 [52–56] | 30.5 [25–36] | 30.8 [25–36] | 0.58 (0.40) → 0.58 (0.40) |
| partial_word | 38.7 [36–42] | 49.0 [41–57] | 49.3 [41–57] | 0.29 (0.23) → 0.30 (0.23) |

**Observations.**
- llama.cpp Q4_K_M is about 2 times faster for word-level suggestions and about 4 times faster for phrase and sentence.
- Q8_0 was not faster than Q4_K_M in the 20-message run, and the file is larger (767 MB against 462 MB). Q4_K_M is used from here on.
- The prompt cache changes the medians by a few milliseconds at most. The prefixes are short, so most of the time is generation.
- The policy numbers are nearly unchanged with the faster times (missed shares within 0.3 points). Value per call rises for sentence, for the rule and for always-invoke alike.
- Sanity check of the output: the share of suggestions whose first word equals the reference is close for both runtimes (next_word 23.9 % and 23.9 %, phrase 23.5 % and 23.3 %, sentence 24.2 % and 23.7 %; partial_word exact match 3.0 % and 3.0 %).

**Cautions.**
- The Phase 1 times come from an earlier run on the same machine, so the speed ratios are approximate.
- In the policy rerun, the suggestions and their scores are the Phase 1 ones; only the time was replaced.
- The first-word check uses one sampled suggestion per prefix; the full quality check is below.
- The cache run sends 5 cut points per message. Real typing extends the text one key at a time, so the cache effect in use was not measured.
- One machine (Apple Silicon laptop); no LiteRT measurement (Phase 3b).

## Quality of the quantized model

**Result.** On the metric chosen in Phase 2.0, the llama.cpp Q4_K_M suggestions are as good as the Phase 1 PyTorch ones: every difference is small and every interval contains zero.

**Setup.** `src/quality_llama.py` regenerated all 4,510 Phase 1 suggestions with llama.cpp Q4_K_M: 5 sampled candidates per prefix, with the Phase 1 sampling settings, stopping rules and dedup. Both sets were scored with `src/metrics.py` exactly as in Phase 1. Differences are llama.cpp minus Phase 1, with 95 % bootstrap intervals over the 240 messages.

**Phase 2.0 metric of the top-1 suggestion.**

| Granularity | n | Metric | Phase 1 | llama.cpp | Difference [95 % CI] |
|---|---|---|---|---|---|
| partial_word | 910 | keystrokes saved | 0.230 | 0.234 | +0.004 [−0.038, +0.042] |
| next_word | 1,200 | keystrokes saved | 0.915 | 0.849 | −0.066 [−0.150, +0.020] |
| phrase | 1,200 | keystrokes saved | 1.446 | 1.484 | +0.038 [−0.104, +0.182] |
| sentence | 1,200 | semantic similarity | 0.202 | 0.195 | −0.007 [−0.017, +0.003] |

**Other measures.**

| Granularity | Usefulness 0–2, Phase 1 / llama.cpp (difference [95 % CI]) | Top-5 hit rate, Phase 1 / llama.cpp (difference [95 % CI]) |
|---|---|---|
| partial_word | 0.486 / 0.496 (+0.010 [−0.027, +0.044]) | 0.141 / 0.154 (+0.013 [−0.004, +0.031]) |
| next_word | 0.723 / 0.725 (+0.002 [−0.035, +0.040]) | 0.367 / 0.360 (−0.007 [−0.027, +0.012]) |
| phrase | 0.190 / 0.147 (−0.043 [−0.068, −0.021]) | 0.324 / 0.315 (−0.009 [−0.032, +0.013]) |
| sentence | 0.168 / 0.148 (−0.020 [−0.043, +0.003]) | 0.286 / 0.287 (+0.002 [−0.017, +0.020]) |

**Frozen rule with the llama.cpp suggestions and times** (all 240 messages, `src/eval_frozen.py`).

| Group | Calls % | Missed %, Phase 1 | Missed %, llama.cpp suggestions and times |
|---|---|---|---|
| sentence | 38.3 | 31.1 [24–39] | 31.6 [24–40] |
| word-level mix | 54.1 | 30.5 [25–36] | 31.8 [26–37] |
| partial_word | 38.7 | 49.0 [41–57] | 50.2 [43–58] |

**Observations.**
- On the Phase 2.0 metric and the top-5 hit rate, no difference is distinguishable from sampling noise.
- The one interval that excludes zero is the 0–2 usefulness for phrase (−0.043). Usefulness is the older similarity-band score; for phrase, the metric chosen in Phase 2.0 is keystrokes saved, which shows no drop.
- With the llama.cpp suggestions and times, the policy's missed shares change by at most 1.3 points, inside the intervals.

**Cautions.**
- Both runtimes sample their own candidates, so the comparison includes sampling noise; it shows that any quality loss is small, not that there is none.
- Time to the first suggestion here (61 / 50 / 98 / 207 ms) is higher than in the latency run (45 / 38 / 64 / 140 ms), because 5 candidates were requested in a row and the first non-empty one counts.

## Reproduce

Start the server in another terminal first, with one GGUF file at a time:

```bash
llama-server -m <path>/Qwen_Qwen3-0.6B-Q4_K_M.gguf --port 8080 -c 2048
```

Then, from the repo root:

```bash
uv run python -m src.bench_llama Q4_K_M                           # first 20 messages
uv run python -m src.bench_llama Q8_0                             # after restarting the server with the Q8_0 file
MESSAGES=240 uv run python -m src.bench_llama Q4_K_M_all          # all 240 messages, about 15 min
uv run python -m src.swap_latency Q4_K_M_all                      # Phase 1 results with llama.cpp times
RESULTS=phase1_results_v3_llama_Q4_K_M_all.csv uv run python -m src.eval_frozen   # frozen rule, llama.cpp times
uv run python -m src.quality_llama Q4_K_M                         # quality with the Phase 1 metric, about 45 min
RESULTS=phase1_results_v3_llama_Q4_K_M_quality.csv uv run python -m src.eval_frozen   # frozen rule, llama.cpp suggestions and times
```

## Files

| File | What it is |
|---|---|
| `src/bench_llama.py` | sends the Phase 1 prefixes to a llama.cpp server and measures the time per suggestion |
| `src/swap_latency.py` | copies the Phase 1 results with the llama.cpp latency |
| `phase1_results_v3_llama_Q4_K_M_all.csv` | Phase 1 results with llama.cpp Q4_K_M times |
| `results/llama_bench_Q4_K_M.txt`, `results/llama_bench_Q8_0.txt` | 20-message runs |
| `results/llama_bench_Q4_K_M_all.txt`, `results/llama_bench_Q4_K_M_all.csv` | 240-message run (table and one row per request) |
| `results/llama_bench_*_summary.csv` | medians per granularity |
| `results/eval_frozen_oasst2_llama_Q4.txt` | frozen rule with the llama.cpp times |
| `src/quality_llama.py` | regenerates the Phase 1 suggestions with llama.cpp and scores them with the Phase 1 metric |
| `phase1_results_v3_llama_Q4_K_M_quality.csv` | Phase 1 results with llama.cpp Q4_K_M suggestions and times |
| `results/quality_llama_Q4_K_M.txt`, `results/quality_llama_Q4_K_M.csv` | quality comparison (table and one row per example) |
| `results/eval_frozen_oasst2_llama_quality.txt` | frozen rule with the llama.cpp suggestions and times |
