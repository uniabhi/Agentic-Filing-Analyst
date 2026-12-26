# How well does the filing analyst retrieve evidence?

On 12 development questions, FAISS found the labeled evidence in 11 cases.
The earlier tree navigation pilot found it in six. **Start with FAISS for
paraphrased questions.** Keep tree navigation available for explicit section
lookups and use the comparison engine for complete year-over-year inventories.
The pilot tested the retrievers directly. Automatic routing still needs its
own labels and evaluation.

## Retrieval

The [questions](../benchmarks/questions.jsonl) cover Item 1A of Microsoft
FY2025–26 and Alphabet FY2024–25. Each factual case has one required group.
A hit needs both the right passage ID and a verbatim evidence span in the
same chunk. Both methods use up to five chunks and the same 1,000-unit prompt
budget. A unit here is a word or punctuation mark as counted by the prompt
builder. The sparse labels may omit other defensible answers.

| December 23 paired pilot | Recall@5 | MRR | Context precision | Context recall | Median / p95 retrieval |
|---|---:|---:|---:|---:|---:|
| FAISS | 11/12 | 0.917 | 20.0% | 91.7% | 23.5 / 47 ms, n=12 |
| Tree navigation | 6/12 | 0.500 | 45.8% | 50.0% | 2,922 / 15,125 ms, n=11 |

The [paired run](../benchmarks/retrieval_pilot.json) includes a tree provider
failure on dev12. It counts as a miss. Its duration was unavailable and was
excluded from latency. Tree navigation used 22 successful navigation calls,
including nine handled by Gemini. Returning fewer windows can raise context
precision while missing evidence. The methods differ in both compute and
network use.

**A missed passage.** Ask dev11 about what drives Microsoft's
need for more computing capacity in FY2026. The labeled passage, 0071, links
traffic, service growth and product complexity to capacity demand. Its first
matching FAISS chunk ranked 31st. The top five included related infrastructure
topics. Raising the cutoff to ten would still miss the evidence. Test a
lexical-plus-dense retriever in a separate experiment before changing defaults.

## Local performance

The [December 26 run](../benchmarks/performance.json) used Python 3.11.7
on Windows CPU, pinned MiniLM and four local FAISS partitions. It stores
the base Git commit, package versions, hashes, raw samples and rankings.
The benchmark code was added on top of that base. It refused to mix
different question or filing snapshots.

| Operation | Timed samples | Median | p95 |
|---|---:|---:|---:|
| FAISS with context assembly | 60 | 31 ms | 47 ms |
| Microsoft FY2025–26 comparison | 5 | 203.80 ms | 235.31 ms |
| Alphabet FY2024–25 comparison | 5 | 249.42 ms | 269.07 ms |

Model loading took 33.09 seconds once. After one warm-up, each factual
query ran five times. Each measurement includes opening and checking the
index, embedding, search and context assembly. The diagnostic top-100
search for a miss runs outside the timer. Scores count each question once.
Rankings stayed stable. The three adversarial inputs were all blocked locally.
This run skipped the three unanswerable questions because retrieval alone
cannot establish whether a generator will abstain.

An initial local run recorded a 16 ms median and 32 ms p95 for the same
60-query schedule. Expect variation with machine load and timer resolution.
The table uses the later run with miss diagnostics. The median averages
the middle two values for even samples. The p95 uses nearest rank, so for
five samples it is just the maximum. These measurements exclude HTTP,
agent orchestration, generation and judging. They do not predict concurrent
service latency.

### Disclosure coverage

| Issuer | Headings verified | Candidate pairs | Groups | Identical | Pending | Unresolved |
|---|---:|---:|---:|---:|---:|---:|
| Microsoft | 49 | 598 | 24 | 4 | 16 | 4 |
| Alphabet | 56 | 784 | 29 | 1 | 26 | 2 |

Each comparison had one warm-up. The benchmark verified that each parsed
risk heading appeared exactly once on the correct side with matching ID,
text, offsets and SEC section link. All five timed repetitions produced
the same report with zero provider calls. This checks coverage of the
parsed inventory. A human still needs to check the original section boundaries,
the proposed pairs and the meaning of any changes.

## Answer evaluation

The [saved December 23 trial](../benchmarks/answer_pilot.json) covered dev01
and dev02 only. Groq GPT-OSS-20B generated answers and Gemini 3.1 Flash
Lite graded them. The original file predates snapshot hashes. The offline
audit rechecked quote offsets against the current parsed filings. The
original input snapshot cannot be independently confirmed.

| Method | Factual answers | Exact quotes | Judge-supported claims | Judge-correct answers | Reported tokens |
|---|---:|---:|---:|---:|---:|
| FAISS | 2/2 | 2/2 | 2/2 | 2/2 | 2,051 |
| Tree | 1/2 | 1/1 | 0/1 | 0/1 | 5,906 |

Token totals include navigation and generation where recorded. Judge usage
and unreported retries are unavailable for this trial. The tree abstention
on dev02 received no grade. No unanswerable cases were in this trial.

**Why an exact quote can mislead.** In dev01, the tree answer linked
Alphabet's tax exposure to blocked overseas cash transfers. Its quote
from passage 0109 mentions taxes but gives no such link. The judge marked
it unsupported. Passage 0040 directly discusses foreign exchange controls.
Check both quote fidelity and whether the text supports the conclusion.

### Reproduce or extend

For a local raw report from the Phase 10 answer runner or the bounded run
below, run the audit offline. Use the path to your own report. Raw runs
and review sheets stay under the ignored runtime directory.

```powershell
$report = Read-Host "Path to local answer run JSON"
uv run --offline --locked python -m filing_analyst.evaluation.answers --from-run $report
```

The following optional command **uses hosted model quota**. It runs FAISS
only, allows at most 15 generations and 12 independent grades, and disables
fallback, retries, web search and trace export. It saves after each case.
The command requires the cached model, parsed filings, indexes and configured
provider credentials. The three adversarial cases stay local.

```powershell
uv run --locked python -m filing_analyst.evaluation.answers --live
```

Add `--publish` to either command only when replacing the local dashboard's
answer snapshot. Keep the paired pilot separate when comparing methods.
Missing grades stay missing. An outage counts against answer coverage
and never earns credit for abstention. The review JSON omits the method
and judge verdict. Read each source, record a support decision and rationale,
then compare against the grades. Keep the human labels separate.

## Release assessment

FAISS exceeded the proposed 80% development retrieval target. Tree navigation
fell short. The provisional 18 cases come from two issuers. The [evaluation
plan](BUILD_PLAN.md#9-benchmark-and-release-tests) still calls for 50 human-reviewed
questions with 20 held out, 40 reviewed alignment groups and calibration
against human claim labels. The proposed 90% human support target remains
unmeasured. These results do not establish production readiness.
