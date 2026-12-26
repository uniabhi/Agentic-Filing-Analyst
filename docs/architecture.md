# From an SEC filing to a cited answer

[Overview](../README.md) · [Setup guide](guide.md) · [Node-level graph](workflow.md) · [Results](results.md)

The application separates three questions. Which passage answers a question? Which disclosures correspond across years? What external context is worth reviewing? Each needs a different evidence check.

```mermaid
flowchart TD
    F[Four SEC 10-K documents] --> P[Parse Item 1A and assign passage IDs]
    P --> D[MiniLM and FAISS per accession]
    P --> T[Topic and risk hierarchy]
    U[Streamlit or REST client] --> A[FastAPI]
    A --> Q[Ask a scoped question]
    Q --> G{LangGraph router}
    G -->|paraphrase| D
    G -->|section| T
    G -->|unclear scope| C[Ask for clarification]
    D --> V[Check passage ID and offsets]
    T --> V
    V --> R[Cited answer or abstention]
    A --> Y[Compare years]
    D --> M[Score every risk pair]
    Y --> M
    M --> I[Inventory and review status]
    A --> H{Approve research plan?}
    H -->|reject or expire| X[Stop]
    H -->|approve| S[Deep Agents filing specialist]
    S -->|verified pair| W[Web specialist]
    W --> B[Brief with separate issuer context]
```

## Verify the example

The claim that Microsoft first mentioned autonomous AI agents in FY2026 fails a simple check. Read the earlier disclosure before interpreting the new wording.

| Item 1A | Citation ID | What to look for |
|---|---|---|
| [MSFT FY2025](https://www.sec.gov/Archives/edgar/data/789019/000095017025100235/msft-20250630.htm#item_1a_risk_factors) | `0000950170-25-100235:v1:1A:0062` | Human review of inputs and outputs for systems that can act autonomously |
| [MSFT FY2026](https://www.sec.gov/Archives/edgar/data/789019/000119312526323660/msft-20260630.htm#item_1a_risk_factors) | `0001193125-26-323660:v1:1A:0068` | The sentence also refers to other forms of human oversight |

Run this in PowerShell against the native API in local single-user mode after parsing. The requests only read local passages.

```powershell
$base = "http://127.0.0.1:8000"
$ids = "0000950170-25-100235:v1:1A:0062", "0001193125-26-323660:v1:1A:0068"
foreach ($id in $ids) {
    $entry = Invoke-RestMethod "$base/evidence/$id"
    $entry.period_end
    $entry.excerpt -split '(?<=\.) ' | Where-Object { $_ -like '*agentic AI*' }
}
```

The passages establish a prior mention and a wording change. They cannot establish when Microsoft first used the term in its entire filing history, whether controls improved or whether exposure increased. This is a manual reading of two returned passages. The zero-review comparison leaves the interpretation pending.

## Three decisions worth inspecting

### 1. Route a question without losing its scope

[LangGraph](../src/filing_analyst/graph/workflow.py) resets temporary evidence on each turn. After a successful answer, the thread retains the previous query, issuer and period for follow-ups. FastAPI uses SQLite checkpoints and isolates peer branches. Long-term user preferences are outside this implementation.

A Pydantic decision selects a [LangChain tool](../src/filing_analyst/graph/tools.py) or requests clarification. The application supplies the validated scope. [Dense retrieval](../src/filing_analyst/retrieval/dense.py) uses normalized 384-dimensional MiniLM vectors and a separate FAISS index for each accession. [Tree retrieval](../src/filing_analyst/retrieval/tree.py) asks a model to select up to three branches, then up to five passage windows. A direct passage ID skips both navigation calls.

[Context assembly](../src/filing_analyst/rag/context.py) checks accession, offsets and exact text before merging overlapping windows. The generator chooses from labeled sentences. Python resolves the labels into quotes, links and offsets. An insufficient answer can trigger one attempt with the other method. A blocked input or damaged source stops the turn. [Benchmark runs](../src/filing_analyst/evaluation/runner.py) bypass routing to keep the two measurements independent.

### 2. Compare all risk blocks before interpreting changes

A top-five search could miss a relevant earlier disclosure. The [alignment engine](../src/filing_analyst/comparison/align.py) compares all old and new risk blocks. It combines best chunk matches in both directions, heading similarity and word overlap. Microsoft has 23 × 26 candidate pairs and Alphabet has 28 × 28.

[The report](../src/filing_analyst/comparison/report.py) preserves both sides of each group. Identical text can be marked unchanged. Potential splits, unmatched headings and uncertain evidence need review. An optional limit controls new model reviews. A partial result is useful because it shows which decisions remain open.

In the dashboard, select group 10 in the unfiltered Microsoft comparison with no focus topic. Both headings match. Their IDs end in 0061 and 0067. The example above checks the next **body passages**, 0062 and 0068, where the wording differs.

![A Microsoft risk group with the FY2025 and FY2026 headings displayed side by side](assets/comparison.png)

### 3. Require a decision before spending research quota

[The approval graph](../src/filing_analyst/research/approval.py) interrupts before research and saves its state in SQLite. The digest binds the request, owner, plan, scope and 30-minute expiry. A stale or repeated decision is rejected. The service can restore an already saved report after interruption. It avoids automatically replaying uncertain external work.

[Deep Agents middleware](../src/filing_analyst/research/workflow.py) delegates in a fixed order through the task tool. The filing specialist verifies a pair for one topic per issuer. If that fails, the web step is skipped. Otherwise [Tavily discovers URLs](../src/filing_analyst/research/web.py) and issuer pages must pass host and date checks. The coordinator keeps intermediate notes in a per-run state backend.

The approved plan caps the run at 12 model attempts, eight filing and network operations, an estimated 20,000 input units and a cooperative 120-second deadline. Each issuer allows one search and up to two page fetches. A web page can supply context, while the filings establish the wording change.

## Operational boundaries

| Concern | Implementation and limit |
|---|---|
| Providers | [LiteLLM gateway](../src/filing_analyst/llm/gateway.py) assigns models by role and bounds retries and fallback. The judge runs directly and skips self-grading. |
| Guardrails | [Middleware](../src/filing_analyst/guardrails/middleware.py) screens inputs and outputs. Exact quote checks establish provenance. Semantic support requires separate review. |
| Observability | [Metadata-only spans](../src/filing_analyst/observability.py) record stages, attempts, latency and reported usage. Optional LangSmith export is separate from local checkpoints, which can contain sensitive data. |
| Delivery | [FastAPI](../src/filing_analyst/api/main.py) handles questions synchronously and queues comparison and research jobs. [Streamlit](../src/filing_analyst/ui/app.py) uses the API and reads saved evaluation snapshots. |
| Deployment | [Docker Compose](../compose.yaml) runs one API worker and one UI. Keep it local. A public service would need managed authentication, transport security, per-user limits and durable worker coordination. |

See the [development results](results.md) for a real failure in which an exact quote did not support the generated claim.
