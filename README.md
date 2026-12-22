# Adaptive Invocation for Autocomplete

Can a lightweight policy decide *when* to call a language model during typing, so that fewer calls are made without losing useful suggestions?

This repository holds the code, data and results for that question. A small model (Qwen3-0.6B) suggests text while a user types. Calling it at every key press is expensive. We compare simple and learned rules for when to call, measure them on simulated typists, run the model on a production runtime (llama.cpp), and replay real messages key by key through a small demo.

| | |
|---|---|
| Model | [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B), served with llama.cpp (Q4_K_M) |
| Data | [OASST2](https://huggingface.co/datasets/OpenAssistant/oasst2) user messages (240 evaluated), [AESLC](https://huggingface.co/datasets/Yale-LILY/aeslc) emails (120) as a second dataset |
| Typing | pace from [AmazonQAC](https://huggingface.co/datasets/amazon/AmazonQAC), gaps between keys from the [Aalto 136M Keystrokes](https://userinterfaces.aalto.fi/136Mkeystrokes/) dataset |
| Status | all planned phases have results; report in progress |

## Main result

Replaying every key press of 240 OASST2 messages and 120 AESLC emails through the demo:

| Mode | Model calls<br>OASST2 / AESLC | Correct suggestion on screen<br>OASST2 / AESLC | Total model time<br>OASST2 / AESLC |
|---|---|---|---|
| Call at every key press | 100 % / 100 % | 6.6 % / 5.7 % | 2133 s / 1663 s |
| Call at every key press, reuse a still-valid suggestion | 64.3 % / 66.8 % | 18.2 % / 15.7 % | 1137 s / 986 s |
| Policy only | 62.3 % / 61.7 % | 4.9 % / 4.3 % | 1868 s / 1409 s |
| Policy + reuse | **41.7 % / 43.3 %** | 13.8 % / 10.9 % | **1084 s / 851 s** |

What we found:

1. How much has been typed predicts whether a call pays off. Pauses in typing do not.
2. A simple threshold works as well as a learned policy. A ceiling analysis shows that no policy using only timing and position inputs could do clearly better.
3. Keeping a suggestion on screen while the typed text still matches it is the largest single saving.
4. On top of reuse, the policy cuts calls by about a third, but model time by only 5 % (OASST2) and 14 % (AESLC), and shows 24–31 % fewer correct suggestions. Most model time goes to sentence suggestions, which the position rule does not reduce.

The frozen policy (`src/policy.py`):

```text
inside a word    call once the word has 3 letters   -> rest of the word
at a word start  call                               -> next word
                 and, from 11 words typed            -> rest of the sentence
reuse            no call while the typed text still matches the shown suggestion
```

The 11-word sentence threshold was chosen on chat messages. On emails it calls far too often, so it has to be set per domain.

## Project phases

| Phase | Question | Outcome | Details |
|---|---|---|---|
| 1 | Is the model better than simple baselines? | Yes, at every granularity; sentence calls are the most expensive | [below](#phase-1-generation-quality) |
| 2.0 | Which metric agrees with human judgement? | keystrokes saved for word-level, semantic similarity for sentence | [below](#phase-20-metric-validation) |
| 2a | When should the model be called? | threshold on letters / words typed; pauses do not help | [PHASE2A_POLICY_PLAN.md](PHASE2A_POLICY_PLAN.md) |
| 3a | How fast is it on llama.cpp, and is it as good? | 2–4x faster than Phase 1; same quality on the Phase 2.0 metric; policy results unchanged | [PHASE3_RUNTIME.md](PHASE3_RUNTIME.md) |
| 4 | What happens on every real key press? | table above | [PHASE4_DEMO.md](PHASE4_DEMO.md) |

Not done: LiteRT runtime (3b), choosing which granularity to request (2b), a Next.js front end, content-based policy inputs.

## Getting started

Requirements: Python 3.12+, [uv](https://docs.astral.sh/uv/), and for Phases 3–4 [llama.cpp](https://github.com/ggml-org/llama.cpp) (`brew install llama.cpp` on macOS) with the Qwen3-0.6B Q4_K_M GGUF file.

```bash
git clone https://github.com/Anjashar193/adaptive_invocation.git
cd adaptive_invocation
uv sync
uv run pytest
```

### Run the demo

```bash
# terminal 1: the model
llama-server -m Qwen_Qwen3-0.6B-Q4_K_M.gguf --port 8080 -c 2048

# terminal 2: the demo, then open http://127.0.0.1:8000
uv run python -m demo.server
```

Type in the text box. The grey text is the suggestion and Tab accepts it. The counters show how many key presses led to a model call, and the mode menu switches between the four modes in the table above.

## Repository layout

```text
src/
  run_eval.py, run_eval_v3.py   Phase 1: model and baselines at 5 cut points per message
  baselines.py, metrics.py      baselines (frequency, n-gram, random) and scoring
  control_set.py, decide_metric.py, inter_annotator.py, power_recheck.py
                                Phase 2.0: labelled control set and metric decision
  typing_sim.py, gap_shape.py   simulated typists (AmazonQAC pace, Aalto gaps)
  policy_eval_v3.py             Phase 2a: timing rules
  learned_policy.py, ceiling.py Phase 2a: position rules, learned policy, ceiling analysis
  policy.py                     the frozen policy
  aeslc_prep.py, run_eval_aeslc.py, eval_frozen.py
                                second dataset and frozen-policy check
  bench_llama.py, swap_latency.py, quality_llama.py
                                Phase 3a: llama.cpp latency and quality
  replay_demo.py                Phase 4: type messages key by key through the demo
demo/                           demo server (standard library only) and page
tests/                          unit tests
results/                        saved outputs of every run (.txt tables, .csv data)
PROJECT_GUIDELINE.md            the original project plan
```

## Phase 1: generation quality

Each OASST2 message is cut at 15/30/50/70/85 % of its length to imitate a user in mid-typing. Qwen and three baselines suggest four kinds of continuation: the rest of the word (partial_word), the next word, the next five words (phrase), and the rest of the sentence.

| Granularity | Qwen usefulness (0–2) | Best baseline | Top-5 accuracy | Latency (5 candidates) |
|---|---|---|---|---|
| next_word | 0.833 | 0.435 | 0.420 | 413 ms |
| partial_word | 0.628 | 0.535 | 0.046 | 456 ms |
| phrase | 0.182 | 0.010 | 0.323 | 1098 ms |
| sentence | 0.195 | 0.000 | 0.278 | 3181 ms |

Qwen beats the baselines at every granularity, most clearly for phrase and sentence. Latency grows sharply with the length of the suggestion, which is why the invocation policy matters.

## Phase 2.0: metric validation

Round 1 compared 300 hand-labelled examples with the automatic scorer: 59 % exact agreement, and the scorer was usually harsher than the human.

Round 2 built a control set of 345 items (120 partial_word, 75 each for the others), labelled on two questions: is the suggestion plausible (reference hidden), and does it match the reference (reference shown). A second labeller labelled 100 of the items. Each labelled item is counted once.

For each granularity, a paired bootstrap compared how well each metric correlates with the human `matches` scores. The rule was fixed beforehand: if the 95 % interval excludes zero, take the better metric, otherwise take `keystrokes_saved`.

| Granularity | Result | Metric used |
|---|---|---|
| partial_word | keystrokes_saved clearly better | keystrokes_saved |
| next_word | no clear difference | keystrokes_saved |
| phrase | no clear difference | keystrokes_saved |
| sentence | semantic_similarity clearly better | semantic_similarity |

The decision is stored in `metric_choice.json`. Agreement between the two labellers:

| Axis | next_word | partial_word | phrase | sentence |
|---|---|---|---|---|
| plausible, exact agreement / κ | 95.5 % / 0.88 | 94.3 % / 0.84 | 90.9 % / −0.05 | 95.2 % / 0.64 |
| matches, exact agreement / κ | 68.2 % / 0.51 | 94.3 % / 0.69 | 54.5 % / 0.03 | 71.4 % / 0.45 |

The negative κ for plausible phrase comes with 91 % exact agreement and was judged not to be a problem.

## Reproducing the results

Each command writes its table to `results/`. Runs that need the model server say so.

```bash
# Phase 1
uv run python -m src.run_eval_v3                 # 240 messages, about 2.5 h

# Phase 2.0
uv run python -m src.control_set
uv run python -m src.decide_metric               # writes metric_choice.json
uv run python -m src.inter_annotator

# Phase 2a
uv run python -m src.policy_eval_v3 aalto        # timing rules
uv run python -m src.learned_policy              # position rules and learned policy, about 30 min
uv run python -m src.ceiling                     # ceiling analysis
RESULTS=phase1_results_v3.csv    uv run python -m src.eval_frozen
RESULTS=phase1_results_aeslc.csv uv run python -m src.eval_frozen

# Phase 3a (needs llama-server on port 8080)
MESSAGES=240 uv run python -m src.bench_llama Q4_K_M_all
uv run python -m src.swap_latency Q4_K_M_all
uv run python -m src.quality_llama Q4_K_M        # quality with the Phase 1 metric, about 45 min

# Phase 4 (needs llama-server on port 8080)
MESSAGES=240 uv run python -m src.replay_demo                  # about 1 h 45 min
DATASET=aeslc MESSAGES=120 uv run python -m src.replay_demo    # about 1 h 20 min
```

AmazonQAC and Aalto are large downloads and only needed to rebuild the two small tables that are already committed (`amazonqac_pace_quantiles.csv`, `aalto_gap_shape.csv`).

## Limitations

- Typing is simulated. No real users typed, and the Aalto gaps come from copy-typing.
- Phase 2a uses 5 fixed cut points per message. Phase 4 covers every key press, but without typos, corrections, accepted suggestions or late arrivals.
- The Phase 2a test half was looked at several times, so its numbers are exploratory. No fresh set of messages has been evaluated.
- The targets used to judge policies (at most 50 % of the calls, at most 25 % of useful suggestions missed) are a proposal.
- The quantized model was compared with Phase 1 on sampled suggestions, so the comparison includes sampling noise. It rules out a large quality loss, not a small one.
- All timings come from one MacBook Air. Ratios are more reliable than absolute values.
- The partial_word metric decision has 68 % power against an 80 % target; its `matches` labels are very unbalanced (139 / 12 / 4).

## References

- Chen et al. *Gmail Smart Compose: Real-Time Assisted Writing.* KDD 2019.
- Chitnis et al. *Sequential Decision-Making for Inline Text Autocomplete.* Findings of EMNLP 2024.
- *ChaI-TeA: A Benchmark for Evaluating Autocompletion of Interactions with LLM-based Chatbots.* 2025.
- Köpf et al. *OpenAssistant Conversations.* NeurIPS 2023 Datasets and Benchmarks.
- Zhang and Tetreault. *This Email Could Save Your Life: Introducing the Task of Email Subject Line Generation (AESLC).* ACL 2019.
- Dhakal et al. *Observations on Typing from 136 Million Keystrokes.* CHI 2018.
