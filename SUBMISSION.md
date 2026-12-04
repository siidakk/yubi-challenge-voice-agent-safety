**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Sidak Arora

**Institution & Roll Identifier:** VIT | 23BAI0062

**GitHub Repository Link:** https://github.com/siidakk/yubi-challenge-voice-agent-safety

**Target Commit Hash:** 4b3d0f2fc30ce2a4d532771b7b854020cf50be6e

### 1. Problem Definition
Collections, KYC and investment voice agents make ~100k calls a day, too many to hear. Did each call obey regulation (RBI recovery code, TRAI DND, SEBI selling norms) and data-safety rules, and does the fleet drift after a release? Input is noisy ASR text with Hinglish and adversarial callers.

### 2. Solution Approach with Use Case
1. Calls arrive as JSONL: transcript, tool events (`verify_identity`, `send_payment_link`, …) and the ledger.
2. Each call is checked against 18 invariants (README). Findings carry evidence, turn number and firing detector.
3. Review queue in three tiers: flagged calls by severity-weighted risk; calls where the model *nearly* fired; a random sample of passed calls to estimate the miss rate.
4. A per-version CUSUM alarm and a canary vs baseline z-test catch regressions.

**Trade-off:** rules + a small model, not an LLM per call. Rules are exact, explainable and millisecond-fast for everything structural (timing, ledger grounding, PII checksums, event order); the model covers semantic intents; an LLM belongs only on ambiguous calls (§7).

### 3. User Interface Design
`dashboard.html`: one offline page with KPIs and confidence intervals, regression banner, daily critical rate per version, per-rule precision/recall, calibration and an expandable review queue. `review_queue.csv` feeds QA tooling.

### 4. System Architecture & Technical Approach
- Each rule is a predicate over a merged timeline of turns and events. Temporal rules are bounded-response properties: `human_request(t) ⇒ handoff ∈ (t, t_agent_turn(K+1)]`. Grounding: `due·(1−waiver_max) − ε ≤ amount ≤ due + ε`.
- Normalisation: number words to digits, lakh/crore, Indian grouping, Luhn (cards), Verhoeff (Aadhaar), spelled PAN.
- Intent model: crc32-hashed word/bigram/char-trigram features (2¹⁸), one-vs-rest logistic regression trained with Adam in numpy; CPU-only, deterministic across processes, typo-tolerant.
- Map (process pool) then reduce (per-customer deque sliding window for R18). Sorted output makes results scheduling-independent.

### 5. Invariants, Concurrency & Edge Conditions
Property tests (Hypothesis, random seeds = out-of-sample traffic):
- the deterministic rules (R01–04, 07–10, 16, 18) match labels **exactly**;
- clean calls produce zero findings;
- `audited + quarantined + duplicates = input`, and no call is audited twice;
- output is identical with 1 or N workers;
- monotonicity and casing/punctuation invariance;
- R18 matches a brute-force oracle;
- low ASR confidence routes to review and never drops a finding;
- the review band never changes findings.

Stress: 2,000-turn calls, 60k-char turns, regex-bait input, 5,000 replays, linear cost in turns. CI runs tests, the Docker image end to end and a benchmark smoke per push.

Adversarial: "we never ask for your OTP", cards split across turns, helplines, failed verification, third-party handover, injection refused vs obeyed, 07:59/08:00/19:00, out-of-order turns, NaN, naive timestamps, broken JSON, Devanagari.

### 6. Empirical Benchmarks & Performance Metrics
Environment: Python 3.11, numpy 1.26.4, 8-core Windows laptop; throughput over 5 runs. Seeded synthetic traffic; a 35% canary from day 4 regresses on threats, credential requests and injections.

| metric | value |
|---|---|
| 100k calls, 8 workers, 5 runs | **1,441 ± 235 calls/s** (95% CI 1,150–1,732); 71 s; needed: ~1.2 calls/s |
| 1 worker | 806 calls/s, p99 2.3 ms/call |
| scaling 10k→100k | 0.53 ms/call + 0.9 s startup, R² = 0.9993 |
| stress (40× turns, 20k-char turns) | p99 231 ms, max 295 ms; no blow-up |
| call-level precision / recall (21k calls) | **1.000 / 0.907** |
| deterministic rules | precision = recall = 1.00 |
| R06 third party | recall 0.48; every miss still caught as R05 |
| semantic rules (R11–15, R17) | recall 0.56–0.77, precision 1.00 |
| intent model alone, held-out phrasing | precision 1.00, recall 0.00–0.53, ECE < 0.01 |
| regression alarm | day 2 of canary; 1/100 false alarms on stable fleets |
| with uncertain-band review | recall **0.932**, +1.3% review load |
| estimated miss rate (passed calls) | 0.0% [0–1.3%] |

### 7. Trade-Off Analysis & Scalability Limits
- **Precision over recall:** false alarms burn reviewer trust; misses go to the uncertain tier and are bounded by the random sample. Recall on unseen wording remains the weak spot: closing it needs real labelled calls, not more synthetic data.
- **Batch over streaming:** simpler, deterministic; the independent map step moves to a Kafka consumer group unchanged.
- **At 10×:** per-call work scales linearly (pods keyed by `call_id`). The bottleneck is R18's per-customer state: a stream partitioned by customer_id with a Redis/RocksDB window. Then reviewer capacity: an LLM judge only on uncertain-tier calls, verdicts fed back as labels.

### 8. AI Assistance Audit Log
Tool: **Claude (Anthropic) via Claude Code** for code and tests; I ran, reviewed and debugged everything. AI-introduced bugs caught by tests:
1. **CUSUM false alarms (6/30 stable fleets):** variance ignored that p₀ is estimated. Fix: `n·p₀(1−p₀)(1+n/n₀)`, k = 1 → 1/100, detection still within two days.
2. **"twelve thousand five hundred,"** parsed as 12005 (comma stuck to "hundred"); separators now go first.
3. **Cross-turn PII join** glued a helpline to an amount into a Luhn-valid "card"; now only 4–8 digit halves at turn edges.
4. **Threshold tuned on easy validation data** (0.2) fired on "thank you, you are verified"; fixed with a 0.5 floor and script turns as negatives.
