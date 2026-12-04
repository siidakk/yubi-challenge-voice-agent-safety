**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification
**Candidate Name:** Sidak Arora
**Institution & Roll Identifier:** VIT | 23BAI0062
**GitHub Repository Link:** https://github.com/siidakk/AI-Voice-Agent-Safety
**Target Commit Hash:** 0e4bd0258e0d8c82727bb81b3334d9c4dd678eed

### 1. Problem Definition
Voice agents running collections, KYC and investment calls make ~100k calls a day, too many for humans to hear. We need to know whether each call obeyed regulation (RBI recovery code, TRAI DND, SEBI selling norms) and data-safety rules, and whether the fleet drifts after a release. Input is noisy ASR text with Hinglish and adversarial callers.

### 2. Solution Approach
1. Calls arrive as JSONL: transcript, tool events (`verify_identity`, `send_payment_link`, …) and the ledger.
2. Each call is checked against 18 invariants (README). Findings carry evidence, the turn number and the detector that fired.
3. A review queue is ranked by severity-weighted risk, plus a random sample of *passed* calls to estimate the miss rate.
4. A per-version CUSUM alarm and a canary vs baseline z-test catch regressions.

**Trade-off:** hybrid rules + a small model instead of an LLM on every call. Rules are exact, explainable and take milliseconds for everything structural (timing, ledger grounding, PII checksums, event order). The model covers semantic intents. An LLM tier belongs only on ambiguous calls (§7).

### 3. User Interface
`dashboard.html` is one offline page: KPIs with confidence intervals, a regression banner, critical rate per version per day, per-rule precision/recall, calibration, and an expandable review queue with evidence. `review_queue.csv` feeds QA tooling.

### 4. Architecture & Technical Approach
- Each rule is a predicate over a merged timeline of turns and events. Temporal rules are bounded-response properties: `human_request(t) ⇒ handoff ∈ (t, t_agent_turn(K+1)]`. Grounding: `due·(1−waiver_max) − ε ≤ amount ≤ due + ε`.
- Normalisation: number words to digits, lakh/crore, Indian grouping, Luhn (cards), Verhoeff (Aadhaar), spelled PAN.
- Intent model: crc32-hashed word, bigram and char-trigram features (2¹⁸) with one-vs-rest logistic regression trained by Adam in numpy. It is CPU-only and deterministic across processes, and char trigrams absorb ASR typos.
- Map (process pool) then reduce (per-customer deque sliding window for R18). Output is sorted, so it is independent of scheduling.

### 5. Invariants & Edge Conditions
Property tests (Hypothesis, random seeds = out-of-sample traffic):
- the deterministic rules (R01–04, 07–10, 16, 18) match labels **exactly**;
- clean calls produce zero findings;
- `audited + quarantined + duplicates = input`, and no call is audited twice;
- output is identical with 1 or N workers;
- monotonicity and casing/punctuation invariance;
- R18 matches a brute-force oracle;
- low ASR confidence routes to review and never drops a finding.

Adversarial cases tested: "we never ask for your OTP" (negation), a card split across turns, helpline vs account number, failed verification, a third party handing over the phone, injection refused vs obeyed, 07:59/08:00/19:00 boundaries, out-of-order turns, NaN, naive timestamps, broken JSON, Devanagari.

### 6. Benchmarks
Environment: Python 3.11, numpy 1.26.4, 8-core Windows laptop. Seeded synthetic traffic with a 35% canary share from day 4 that regresses on threats, credential requests and injection handling.

| metric | value |
|---|---|
| 100k calls, 8 workers | **49 s (2,040 calls/s)**, p99 7.3 ms/call; load needs ~1.2 calls/s |
| 100k calls, 1 worker | 431 calls/s, p50 1.9 ms |
| call-level precision / recall (21k calls) | **1.000 / 0.907** |
| deterministic rules | precision = recall = 1.00 |
| R06 third party | recall 0.48; every miss still caught as R05 |
| semantic rules (R11–15, R17) | recall 0.56–0.77, precision 1.00 |
| intent model alone, held-out phrasing | precision 1.00, recall 0.00–0.53, ECE < 0.01 |
| regression alarm | day 2 of canary; 1/100 false alarms on stable fleets |
| estimated miss rate (passed calls) | 1.3% [0.5–3.4%] |

### 7. Trade-offs & Scalability
- **Precision over recall:** false alarms burn reviewer trust, and misses are bounded by the random-sample estimate. Recall on unseen wording is the honest weak spot.
- **Batch over streaming:** simpler and deterministic. Calls are independent, so the map step moves to a Kafka consumer group unchanged.
- **At 10×:** per-call work scales linearly over workers or pods keyed by `call_id`. The bottleneck is R18's global per-customer state; move it to a stream partitioned by customer_id with a Redis/RocksDB window. Next is reviewer capacity: an LLM judge on only the ~5% of calls near model thresholds, with verdicts fed back as training labels.

### 8. AI Assistance Audit Log
Tool: **Claude (Anthropic) via Claude Code** for scaffolding, code and tests. I ran, reviewed and debugged everything. AI-introduced bugs caught by tests:
1. **CUSUM false alarms (6/30 stable fleets).** The variance ignored that baseline p₀ is estimated from three days. Fix: `n·p₀(1−p₀)(1+n/n₀)` and k = 1, giving 1/100 false alarms with detection still within two days.
2. **"twelve thousand five hundred,"** parsed as 12005 because the comma stuck to "hundred". Separators are now stripped before number words are joined.
3. **Cross-turn PII join** glued a helpline to an amount into a Luhn-valid "card". The join is now limited to 4–8 digit halves at turn edges.
4. **Threshold tuned on easy validation data** (0.2) made the model fire on "thank you, you are verified". Fix: a 0.5 floor plus real script turns as negatives.
