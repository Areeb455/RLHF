# Review of scanvik/RLHF

**Areeb Imam** · commit reviewed: `51727ca` · 26 December 2026

All 233 tests in the repo pass. I still found 15 serious bugs that I could reproduce, including one that lets a user read internal network pages and one that freezes the server for good. Each has a regression test that fails on the original code and passes with my fixes.

| | Original | This fork |
| --- | --- | --- |
| Existing tests | 233 pass | 233 pass (one edited, see "A test that tested nothing") |
| New regression tests (20, covering 15 findings) | 20 fail | 20 pass |

**If you only read three, read 1, 2 and 6.**

## How to check this

```bash
uv sync --extra dev
uv run pytest -q                                      # this fork: 253 pass

git checkout 51727ca -- .                             # put the original code back, keep the new tests
uv run pytest tests/test_audit_regressions.py --tb=no --show-capture=no   # 20 fail
git checkout HEAD -- .                                # return to the fixed version
```

The new tests are in `tests/test_audit_regressions.py`.

## The most serious findings

### 1. Any user can read pages on the internal network (SSRF) · Critical
`ingestion/sources/crawler.py:74,88`

If a query is a URL containing a word like `python` or `docs.`, the router sends it to the crawler, which fetches it with no check on where it points. It also follows redirects. I sent `POST /query` with a `http://127.0.0.1:<port>/python/runbook` address. The page, including a test password I had planted, came back in the `evidence` field. It was also saved to `knowledge_corpus.jsonl`, so later users can be served it too. In the cloud, the same route could reach other internal services.

**Fix:** resolve the host, refuse any non-public address, and check every redirect the same way.
**Still open:** a host could change its DNS answer between the check and the fetch. Blocking internal ranges at the network level closes that.

### 2. One rollback during a live query freezes the server permanently · Critical
`apps/server.py:192,303`

`/query` takes the read lock on the event loop, then waits for the model. `/models/rollback` runs on the same event loop and blocks until all readers finish. The reader can only finish on the loop that rollback is now blocking, so neither ever completes. In my test, `/health` stopped answering as well. `/models/promote` has the same problem.

Rollback is the emergency button, and it is most likely to be pressed while there is traffic. The existing tests only call it when the server is idle.

**Fix:** hold the read lock inside the worker thread, and run rollback and promote in worker threads.

### 3. Loading a checkpoint can run hidden code · High
`dpo_trainer.py:269`, `ppo_trainer.py:305`, `grpo_trainer.py:209`, `reward_trainer.py:218`, `generate.py:33`

All five use `torch.load(..., weights_only=False)`, which unpickles arbitrary objects. A harmless test payload in a `.pt` file ran as soon as it was loaded.

**Fix:** `weights_only=True`, with only `GPTConfig` allowed. This needs torch 2.5 or newer; the lock file already has 2.14.1.

### 4. A model the gate rejected can still be deployed · High
`orchestration/loop_orchestrator.py:446`

After a rejection, `candidate_model` is kept. `POST /models/promote` deploys whatever is there without looking at the gate result. I had a model rejected, called promote, and it went live. This affects the injected orchestrator path. The default app does not set `candidate_model`, so it returns 409.

### 5. A web page can write its own training answers · High
`training/m3_sft/prompt.py:81`

Scraped text is placed in ChatML without removing `<|im_end|>` or `<|im_start|>`. A page containing those tags closes the user turn and opens an assistant turn, and the trainer then learns the attacker's text as a correct answer.

### 6. The release gate approves a model that has forgotten things · High
`evaluation/statistical_gating.py:610`

This gate exists to stop catastrophic forgetting. For the replay cases it only counts scores that cross the 3.5 pass mark, and never looks at the size of the drop.

| Replay cases | Other cases | Regressions counted | Decision |
| --- | --- | --- | --- |
| 4.5 → 3.5 | 4.0 → 4.9 | 0 | `PROCEED_DEPLOY` |
| 3.4 → 2.4 (already failing) | 4.0 → 4.9 | 0 | `PROCEED_DEPLOY` |

**Fix:** apply the same non-inferiority check to replay cases that core cases already have.

## Other confirmed findings

| # | Where | What goes wrong | Severity |
| --- | --- | --- | --- |
| 7 | `statistical_gating.py:706` | The minimum improvement is ignored if the confidence interval is above zero. +0.001 was approved when +0.300 was required. | High |
| 8 | `llm_judge.py:602,630` | If the judge model is down, the "fallback" calls itself. It made about 1,000 calls and crashed with `RecursionError`. | Medium |
| 9 | `citation_verifier.py:384` | Citation IDs match on substrings, so an invented `[17]` counts as source `[1]`. The existing test uses `[999]`, which has no 1 in it. | High |
| 10 | `citation_verifier.py:320` | One "not" anywhere in the source rejects every true positive claim and accepts false negative ones. "Aspirin is not safe" passed against a source saying it is safe. Contractions like "isn't" are never detected. | High |
| 11 | `loop_orchestrator.py:239` | "I couldn't find source evidence" is cached with no expiry. One failed search breaks that question until the cache is cleared or fills up. | Medium |
| 12 | `semantic_cache.py:83` | The cache compares character patterns, not meaning. "Revenue in 2024" got the 2023 answer, and "is it unsafe" got the answer to "is it safe". | High |
| 13 | `hf_worker.py:209` | One counter picks both pools, so some web records are never used. With 5 records (the default trigger), only 3 can ever be trained on; with 10, still 3. | High |
| 14 | `m5_preference/dataset.py:68` | Long prompts push the answer out of the window. At the default length of 128, one built-in DPO pair keeps 0 answer tokens and two end up with identical chosen and rejected inputs. The loss is 0.693 with no gradient, and nothing warns you. | High |
| 15 | `live_knowledge.py:52` | One half-written line in the corpus stops the server from starting. | Medium |

## A test that tested nothing

Because of finding 14, `test_ppo_trainer_convergence_on_synthetic_rollout` ran on a batch with **0 answer tokens** in both rows. It passed because there was nothing to train on. With real tokens in the batch, its learning rate was too high for its own clip limit. I lowered the learning rate and added a check that the batch is not empty. This is the only existing test I changed.

I also saw some smaller issues, which I left out to keep this focused.

## Seen but not fixed

These are design decisions I would want to discuss first:

- **No login on the control endpoints.** The README does warn about this, but it also starts the server on `0.0.0.0`, and `scripts/run_tunnel.sh` puts it on a public URL.
- **Learning never happens on its own.** Scraped pages are saved without the `instruction` and `answer` fields that training needs, so jobs started from them return `BLOCKED`. The README suggests otherwise.
- **Learning does not add up.** Every run starts from the original Hugging Face model, not from the last promoted one.
- **Queries wait in line.** One lock covers the whole web search. Four identical 1-second searches took 4 seconds, and even cached questions search first.
- **The README is out of date.** It says 212 tests, and lists files that do not exist, such as `ingestion/scraper.py`.

## What I did not test

I ran everything on CPU, on Python 3.13 (the project asks for 3.10 to 3.12), with stand-in models and local test servers. I did not run real Ollama, the full Hugging Face training job, a GPU, or live web searches. The new crawler check was tested with blocked addresses and simulated redirects, not against real public sites.

I used an AI assistant (Claude) to help read the code and write the tests and fixes.
