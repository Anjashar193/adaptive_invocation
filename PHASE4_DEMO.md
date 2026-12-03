# Phase 4 — Demo and Replay on Real Key Presses

**One-line summary:** A small demo server applies the frozen invocation rule after every key press and reuses the last suggestion while it still matches the typed text. Replaying whole messages one key at a time shows that reuse saves the most calls and model time. On top of reuse, the policy cuts calls by about a third, but saves only 5–14 % of model time and shows about a quarter to a third fewer correct suggestions.

## Progress

- [x] Demo server and page: `demo/server.py`, `demo/index.html`, `tests/test_demo_server.py`
- [x] Replay measurement: `src/replay_demo.py` on 240 OASST2 messages and 120 AESLC emails
- [ ] Next.js front end (the current page is plain HTML; the `/suggest` endpoint would stay the same)

The invocation rule is described in `PHASE2A_POLICY_PLAN.md`, the runtime in `PHASE3_RUNTIME.md`.

---

## The demo

`demo/server.py` uses only the Python standard library and calls the llama.cpp server (Qwen3-0.6B, Q4_K_M) from Phase 3a. After every change of the text, the page sends the text to `/suggest`, and the server does the following:

1. **Reuse:** if the last suggestion still matches what was typed since, its remaining part is shown. No model call.
2. **Policy:** otherwise `src/policy.py` decides whether to call the model and for which granularity (mid-word from 3 letters, next word at a word start, sentence from 11 words).
3. **Model:** the llama.cpp server is called with the Phase 1 sampling settings and stopping rules.

The page shows the suggestion as grey text after the cursor (Tab accepts it) and counts key presses, model calls, reused and skipped key presses, and model time. A menu switches between four modes:

| mode | what it does |
|---|---|
| `always` | a model call at every key press |
| `always_reuse` | a model call at every key press, unless the last suggestion still matches |
| `policy_no_reuse` | the frozen rule only (as evaluated in Phase 2a) |
| `policy` | the frozen rule plus reuse |

`always_reuse` is the fair baseline for `policy`: both reuse in the same way, so the difference between them is the effect of the policy alone.

## Replay measurement

**Question.** How many model calls, how much model time, and how many correct suggestions on screen does each mode give when every key press of a message is typed, not only 5 cut points?

**Setup.** `src/replay_demo.py` types each message one character at a time through the same code as the demo server, in all four modes. Messages are cut at 400 characters. A suggestion counts as *correct shown* when it is on screen and equals the next characters of the message. Intervals are 95 % bootstrap intervals over messages (1,000 resamples).

**Result, OASST2 (240 messages, 29,545 key presses per mode).**

| mode | model calls % | reused % | suggestion shown % | correct shown % | model time per key press | total model time |
|---|---|---|---|---|---|---|
| always | 100.0 | 0.0 | 100.0 | 6.6 [6–7] | 72.2 ms | 2,133 s |
| always_reuse | 64.3 [63–65] | 35.7 | 100.0 | 18.2 [17–19] | 38.5 ms | 1,137 s |
| policy_no_reuse | 62.3 [62–63] | 0.0 | 62.3 | 4.9 [5–5] | 63.2 ms | 1,868 s |
| policy | 41.7 [41–42] | 27.0 | 68.6 | 13.8 [13–15] | 36.7 ms | 1,084 s |

**Result, AESLC (120 emails, 27,626 key presses per mode).**

| mode | model calls % | reused % | suggestion shown % | correct shown % | model time per key press | total model time |
|---|---|---|---|---|---|---|
| always | 100.0 | 0.0 | 100.0 | 5.7 [5–6] | 60.2 ms | 1,663 s |
| always_reuse | 66.8 [66–68] | 33.2 | 100.0 | 15.7 [15–17] | 35.7 ms | 986 s |
| policy_no_reuse | 61.7 [61–62] | 0.0 | 61.7 | 4.3 [4–5] | 51.0 ms | 1,409 s |
| policy | 43.3 [43–44] | 23.6 | 67.0 | 10.9 [10–12] | 30.8 ms | 851 s |

Total model time for AESLC is model time per key press × key presses.

**Policy against the fair baseline (`policy` relative to `always_reuse`).**

| | OASST2 | AESLC |
|---|---|---|
| model calls | 35 % fewer (64.3 → 41.7 %) | 35 % fewer (66.8 → 43.3 %) |
| total model time | 5 % less (1,137 → 1,084 s) | 14 % less (986 → 851 s) |
| correct shown | 24 % fewer (18.2 → 13.8 %) | 31 % fewer (15.7 → 10.9 %) |

**Observations.**
- Reuse gives the largest saving: against `always`, it cuts calls to 64–67 % and model time by 42–47 % on both datasets.
- Reuse also keeps a correct suggestion on screen while it is typed out, so `always_reuse` shows a correct suggestion about 2.5 to 3 times as often as `always`. Without reuse, a correct suggestion is replaced by a new sample at the next key press.
- The policy without reuse calls at about 62 % of key presses on both datasets, close to the share expected from `src/policy.py`.
- On top of reuse, the policy cuts calls by about a third on both datasets, but model time much less (5 % on OASST2, 14 % on AESLC). The calls it skips are mostly cheap word-level calls; sentence calls after 11 words are made by both modes at the same positions. This is why the model time per call is higher for the policy modes.
- The policy shows about a quarter (OASST2) to a third (AESLC) fewer correct suggestions than `always_reuse`, in line with the 24–31 % missed in Phase 2a.

**Cautions.**
- The text is typed without typos, corrections or accepted suggestions, and as fast as the server answers. A suggestion never arrives late, so staleness is not part of this measurement.
- Each mode samples its own suggestions (one per call), so small differences in *correct shown* are noise.
- *Correct shown* counts key presses at which the shown text equals the next characters. It is a simple measure, not the Phase 1 quality metric.
- Times come from one laptop. They vary between runs (for example, 72.2 ms per call for `always` on OASST2 against 59.7 ms in a 60-message run), so the ratios are more reliable than the absolute values.
- The sentence threshold of 11 words was not adapted to AESLC (see `PHASE2A_POLICY_PLAN.md` §4.13).

**Conclusion.** Reusing a still-valid suggestion is the largest and cheapest saving. The position rule reduces the number of calls, but most of the model time is spent on sentence suggestions, which it does not reduce. Choosing which granularity to request, and when a sentence suggestion is worth its cost, is the next lever for model time (Phase 2b).

## Reproduce

Start the llama.cpp server first (see `PHASE3_RUNTIME.md`):

```bash
llama-server -m <path>/Qwen_Qwen3-0.6B-Q4_K_M.gguf --port 8080 -c 2048
```

Then, from the repo root:

```bash
uv run pytest tests/test_demo_server.py -q                       # logic tests, no model needed
uv run python -m demo.server                                     # demo on http://127.0.0.1:8000
MESSAGES=240 uv run python -m src.replay_demo                    # OASST2, about 1 h 45 min
DATASET=aeslc MESSAGES=120 uv run python -m src.replay_demo      # AESLC, about 1 h 20 min
```

## Files

| File | What it is |
|---|---|
| `demo/server.py` | demo server: `/suggest`, `/reset`, `/health`, and the page |
| `demo/index.html` | the page: ghost text, mode menu, counters |
| `tests/test_demo_server.py` | tests of reuse, trimming, granularity choice and counters (fake model) |
| `src/replay_demo.py` | types whole messages through the demo logic in all four modes |
| `results/replay_demo_oasst2.txt`, `results/replay_demo_oasst2.csv` | first run, 60 OASST2 messages, three modes |
| `results/replay_demo_oasst2_240.txt`, `results/replay_demo_oasst2_240.csv` | 240 OASST2 messages, four modes |
| `results/replay_demo_aeslc.txt`, `results/replay_demo_aeslc.csv` | 120 AESLC emails, four modes |
