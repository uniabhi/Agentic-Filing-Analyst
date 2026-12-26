# Engineering decisions

## Phase 0 · Local setup

- Use UV with Python 3.11 and commit the lockfile so contributors can reproduce the environment with `uv sync --locked`.
- Install the package from `src/filing_analyst` in editable mode. Tests import the installed package without modifying the Python search path.
- Resolve the dataset manifest relative to the checkout so commands can run from other working directories. A standalone wheel would need a configurable data path.
- Keep pytest in the development group. Use standard Python logging and environment variables until the application needs provider configuration.
- Keep the four filing references in Git. Exclude downloaded documents, generated indexes, local databases and credentials.

## Phase 1 · Reproducible downloads

- The CIK identifies the issuer. An accession identifies a specific filing. Preserve leading zeros as text and use the fiscal period end for comparisons. The period end can differ from the submission date.
- Fetch only the pinned primary 10-K HTML for each accession. The SEC index URL in the manifest is for human reference. The filename rule is specific to this snapshot.
- Use one synchronous HTTPX client with a one-second interval and bounded retries. Reject redirects so the contact header stays on the approved host. Stop on a 403. Respect Retry-After and abort long waits.
- Check file length against the manifest and inspect HTML markers before writing. A local SHA-256 digest detects later changes but cannot independently authenticate the first download. Each file is replaced atomically. A missing sidecar triggers a fresh download.
- Offline tests use synthetic HTML and HTTPX MockTransport. All four live downloads passed a subsequent offline check. Each response included a 110-byte trailing script. Remove only a matching delivery script that accounts for the exact size difference. Record both received and saved hashes in metadata.

## Phase 2 · Item 1A extraction

- Use BeautifulSoup with the lxml HTML parser. Preserve visible inline XBRL and split words across adjacent spans. Remove hidden facts, scripts and recurring page labels. Require a single substantive Item 1A to Item 1B interval outside tables.
- Microsoft uses uppercase category titles and often combines a bold heading with its first paragraph. Alphabet uses bold categories and bold-italic risk headings. Keep Microsoft's bold-italic subheadings and inline regulatory labels inside their parent risk.
- Join likely sentence continuations across page breaks using punctuation and bullet boundaries. This heuristic and the style rules are specific to the four snapshot documents. Validate new layouts before extending coverage.
- Keep a single ordered passage list with typed heading and paragraph entries. The tree references those entries by ID. Section URLs open the Item, and local IDs resolve individual excerpts. Bump the parser version if segmentation changes so citations remain reproducible.
- Validate the snapshot against independently selected XPath text blocks after excluding page labels, whitespace and bullet marks. Check topic counts, first and last passages, linked anchors and tree references. These checks do not establish semantic risk matching accuracy.

## Phase 3 · LangChain and LiteLLM gateway

- Use one in-process LiteLLM Router behind ChatLiteLLMRouter. Separate deployment aliases from task roles so the same model can serve several roles. Keys stay out of serialized settings. Preserve the existing GOOGLE_API_KEY configuration.
- The application controls retry and fallback. Disable nested retries. Retry a temporary failure once with jitter. Skip the retry if Retry-After exceeds two seconds or cannot be interpreted. Credentials, invalid requests and malformed structured output fail immediately.
- Keep the judge on its configured model. Later evaluations must compare actual generator and judge model IDs because a fallback to Gemini may leave both using the same model.
- The live smoke check uses LangChain prompt templates and Pydantic tool schemas. The judge route receives the same extraction task as the generator. This checks model connectivity and output format only.
- Both providers passed twice on 22 December 2026. The two end-to-end invocation times were 36,984 and 1,875 ms for Groq and 1,703 and 781 ms for Gemini. These samples include local processing and are insufficient for latency benchmarks.
- Check failure handling offline by replacing LiteLLM's provider completion function. The pinned LangChain integration reads deprecated LiteLLM Router properties. Retest this integration when upgrading either dependency.

## Phase 4 · Filing-scoped semantic retrieval

- Use the CPU version of all-MiniLM-L6-v2 at the pinned revision in dense.py. Encode passages and queries with the same model and normalize both to unit length. IndexFlatIP then returns exact cosine similarity for this small corpus.
- Keep headings searchable. Prefix body embeddings with the parent risk title if it fits in 80 tokens. Keep that prefix separate from the source excerpt. Split only inside one passage with a 30-token overlap and a 220-token cap including context and special tokens. Recheck each window after tokenization because splitting a word can change token counts.
- Resolve ticker and fiscal year before searching a per-accession index. Store metadata as JSON. Check the parsed source fingerprint and FAISS digest before loading local artifacts. Regenerate files after changing the parser or chunking algorithm.
- The four snapshot indexes contain 660 chunks. In the Microsoft FY2026 oversight query two nearby windows from one passage appear in the top three. Phase 5 should merge overlapping evidence before prompt assembly.

## Phase 5 · Single-filing RAG

- Restrict each query to one manifest entry, with at most five dense hits. Check every offset and excerpt against Phase 2. Merge overlapping windows only within a single citation, preserving gaps and the best score.
- Live trials showed that generated quotes could add punctuation or ellipses. Assign short labels to spans inside the retrieved context. Let the model choose a label and copy the quote, offsets, link and citation ID in Python. Reject the whole draft for any unknown label.
- Span boundaries use punctuation heuristics and may split abbreviations or end at a chunk boundary. Source fidelity does not prove that a quote supports a claim. Semantic checking and systematic evaluation remain separate phases.
- Empty retrieval skips generation. An empty claim list means insufficient retrieved evidence. Provider failures and invalid citations return separate statuses. No similarity cutoff has been calibrated yet.

## Phase 6 · Vectorless Item 1A navigation

- The custom navigator reads Phase 2 JSON. It does not call PageIndex or reuse FAISS rankings. The first menu groups the 23–28 risk headings by topic. The second menu uses passage previews, including a query-related sentence when applicable. Window scores preserve selection order only.
- Validate IDs against the menu for this filing at each step. Reject duplicate or unknown labels and excessive selections. Explicit IDs skip navigation. The final answer uses the same quote extraction and citation checks as dense mode.
- Early live trials produced missing tool calls or invalid labels. Require tool use for structured requests and show an example key in the selection prompt. General tool invocation remains optional. Both Groq and Gemini subsequently completed navigation on the two filing questions and chose no section for the unrelated question.
- The common generation cap is measured in words and punctuation. Token accounting uses provider reports separately. Preview truncation can hide evidence, so an empty selection is not proof of absence.

### Live checks on 22 December 2026

One run per question and mode using Groq GPT-OSS-20B for navigation and generation. Times sum retrieval and generation, excluding model initialization. Tokens sum reported input and output over successful calls. These checks cannot estimate population accuracy or latency percentiles.

| Question | Dense ms / tokens | Tree ms / tokens | Observation |
|---|---:|---:|---|
| MSFT FY2026 oversight for autonomous agentic AI | 1,132 / 1,408 | 4,223 / 2,691 | Both cited passage 0068 |
| GOOG FY2025 effect of lower advertiser spending | 966 / 1,076 | 2,455 / 3,404 | Dense used 0003 and 0023. Tree used 0003 alone |
| MSFT FY2025 cafeteria menu for tomorrow | 815 / 1,142 | 1,226 / 1,073 | Both abstained. Tree stopped after its first router call |

## Phase 7 · Stateful single-filing routing

- LangGraph owns the bounded workflow. A typed model decision proposes dense retrieval, tree navigation or clarification. The manifest sets the allowed company and fiscal year. Explicit Item 1A questions use the tree after checking for ambiguity.
- The graph invokes one of two read-only LangChain tools with the validated filing scope. A separate node checks retrieved text against the parsed evidence before calling the shared Phase 5 generator. The model cannot choose arbitrary tools or file paths.
- An empty answer permits one alternate retrieval. Provider failures, data errors and invalid citations stop the graph. No year comparison is inferred from two separate answers.
- Short-term memory keeps the most recent answered question and scope, or an incomplete question awaiting clarification. Clear prior evidence and drafts on every turn. SQLite records graph history on disk, including intermediate state. A thread ID is local conversation state and must be paired with authorization before remote use.
- The first live trial exposed a rejected tool request and an explicit Item question routed to dense search. Added an example decision and enforced the Item rule. The subsequent live trial resolved a Microsoft FY2026 question to passage 0068 and the FY2025 follow-up to passage 0062 after reopening SQLite. The same follow-up in a fresh thread requested clarification. The Alphabet FY2025 Item 1A question selected tree passage 0003.
- The first dense attempt includes CPU encoder startup. Compare warmed queries separately from cold CLI starts. Routing and answer usage are reported separately. No new performance benchmark is claimed.

## Phase 8 · Year-over-year risk comparison

- Score the full cross-product of Item 1A inventories using stored, normalized MiniLM chunks. Score each direction by averaging the best opposite chunk for every window. Give each direction 35%, heading similarity 20% and heading word overlap 10%. Retain the union of both top-three lists as candidates.
- Provisional matching rules use 0.68 for reciprocal pairs, 0.63 and 0.74 directional coverage for possible splits and merges, and a 0.03 ambiguity margin. These are engineering defaults awaiting development labels. Never use held-out examples to tune them.
- Absence review checks the full opposing risk inventory and title terms against all opposing passages. Only very weak matches with sufficient title terms qualify as possible added or removed disclosures. Missing-side evidence stays empty. Absence in text cannot establish that business exposure disappeared.
- Paired risk menus keep headings and omit matching sentences with multiplicity. A 13,000-character prompt cap sends oversized pairs to review. The model selects one older and one newer sentence. Python copies the text and normalized offsets. Reject invalid labels and unsupported numbers. A pair of percentage bounds cannot establish the direction of a change in the underlying share.
- Successful semantic decisions are cached by source hashes, model settings, prompt and evidence. Failed pairs move behind unprocessed groups on subsequent runs. Retain partial reports and keep model interpretations flagged for human verification. A change in wording alone may still yield a false positive.
- The report is an inventory of Item 1A disclosure changes. Query terms affect ordering. They do not filter out the rest of the filing. LangGraph displays a small preview and writes the full report locally.

## Phase 9 · Guardrails and middleware

- The synchronous graph wrapper screens input before LangGraph can persist the initial turn. Only the question enters from the caller. A rejected question becomes an empty string and a fixed reason code. Tests exercise both invoke and stream with a real temporary SQLite database.
- The custom StateGraph explicitly calls LangChain before-agent and after-agent hooks through an adapter. It rechecks follow-ups, router rewrites and generated statements. Only state updates and values are exposed through the wrapper because raw model streams can contain unverified drafts.
- The manifest and the tool map control access. Each retrieval mode may run once. Reject more than five hits or more than 8,000 characters in a hit. Screen parsed passages and tree headings before model use. A single suspect passage can block the filing. Local artifacts and the configured clients still require a trusted environment.
- Context-local counters include provider retries and fallback attempts. Nested calls share the same counters. A cooperative deadline rejects late tool results and stops subsequent attempts. Running CPU work may finish after the deadline. Provider requests also use the gateway timeout.
- For single-filing answers check each issuer and year recognized by the scope parser and compare quantities against the selected quote and period. Only Python assembles source links and offsets. Keep both citations for comparisons and recheck cached summaries before display. Flag unsafe comparisons for review.
- Deterministic checks cannot verify semantic entailment or cover every sensitive input. Phase 10 will evaluate unsupported interpretations against human labels. This phase introduces no extra judge calls.

## Phase 10 · Development benchmark

- The first slice contains 12 factual questions with exact source anchors and six abstention or refusal cases. Labels are provisional. Reserve the human-reviewed test split, change alignments and multi-step cases for separate work. Keep risk families together when assigning splits.
- Compare the raw first five hits before merging. Evaluate context separately using the shared generator sentence menu. A different window of the same paragraph cannot earn credit unless it contains the labeled span. The dataset currently has a single anchor per fact, so alternative support may be undercounted.
- Run the judge on completed factual answers inside the evaluation runner. Gemini receives each claim with its quote and a separate reference for correctness. A missing grade, inconsistent claim count or same-model fallback does not earn a score. This diagnostic does not change the online answer.
- A two-question live trial used Groq GPT-OSS-20B and Gemini 3.1 Flash Lite. Gemini accepted both dense answers. The tree route abstained once. For dev01 it cited Alphabet FY2024 paragraph 0109, which lists tax exposures, and asserted that these could prevent cash repatriation. The judge marked the answer relevant but unsupported and incorrect. Paragraph 0040 explicitly mentions exchange controls. Retain this failure for review.

## Phase 11 · Metadata-only tracing

- Disable automatic tracing inside the request and build a tree of explicit spans. Keep stream iteration in a separate context so suspended streams do not share budgets or parent IDs with other requests.
- The gateway records each attempt separately. Token totals cover successful calls that reported usage. Failures expose only a category. Graph node and root timings include child work, so summing them would double-count latency.
- Store local JSON before optional synchronous batch export. Export latency is excluded from the root duration but can delay CLI completion. Tests disable export by default and exercise the client with mocks.
- Use one trace per evaluation case and mode, linked to a timestamped experiment. Store numeric scores and public citation IDs. Keep generated text in the local evaluation report.
- The live Alphabet FY2025 run produced eleven local spans. The default LangSmith endpoint returned HTTP 403 on batch upload and readback. After selecting the AWS US API endpoint for the AWS US workspace, a separate connection test verified upload and readback of both the root and its child. Cloud export remains opt-in.

## Phase 12 · Research

- The approved plan fixes the query, hosts, issuer and periods. The coordinator uses Deep Agents SubAgentMiddleware and StateBackend inside a small LangGraph. Its only exposed tool is task. A deterministic queue controls order and depth. Each specialist receives a scoped service. This keeps web access out of the filing path and avoids a general-purpose shell or filesystem.
- Topic ranking uses a small keyword vocabulary and reciprocal risk matches. It can surface broad infrastructure disclosures without an explicit AI claim. The output is a focused comparison of passages. It cannot establish absence elsewhere in a filing or a change in actual business exposure.
- Cache only validated filing verdicts. The web specialist can select a returned page identifier and relationship label. Python supplies the actual paragraph, title, dates and link. A partial result preserves available evidence. Phase 13 supersedes the reusable Phase 12 digest.
- In the approved Microsoft trial, Tavily returned six results and none passed the URL filter. One direct issuer page returned 403. A second page, the [FY2025 Q4 release](https://www.microsoft.com/en-us/Investor/earnings/FY-2025-Q4/press-release-webcast), had a visible July 30, 2025 dateline. The initial brief was partial. A parser for that release recovered the dated excerpt from the saved HTML. It repeated older infrastructure risk wording. The web specialist classified it as background. The demo used one search, two issuer GETs and two model attempts across both steps.
- An offline replay used the saved release, cached filing verdict and a simulated context selection to exercise the updated fallback end to end. No additional live search was made.

## Phase 13 · Durable approval

- Use a fresh UUID as the request ID and LangGraph thread ID. Keep the plan, scope, owner fingerprint, UTC deadline and outcome in `data/runtime/research/approvals.sqlite`. The CLI uses the local account. The owner must come from an authenticated principal when this service becomes remote.
- Bind each decision to one interrupt, request, owner, 30-minute deadline and scope, including filing accessions, allowed hosts, fallback URLs and budgets. Compare the current plan with the saved scope on resume. A digest is a consistency check. Local database access must remain private.
- Hold one OS file lock per request across the decision and its execution. Another process cannot consume the same approval concurrently. Commit the running state synchronously with LangGraph before dispatching the private coordinator. This isolates the temporary specialist notes from the approval database and prevents the private graph from inheriting synchronous checkpoint writes.
- Prefer at-most-once dispatch. A killed process can leave uncertain external effects. On status inspection with the lock released, validate a saved JSON report against the request and restore the Markdown, or mark the job interrupted. Never repeat a provider call during recovery. An unstarted plan can still be resumed after reopening SQLite.

## Phase 14 · FastAPI

- Bind the launcher to loopback with proxy headers disabled. Local single-user mode shares one namespace. Optional client keys select distinct owner namespaces. Derive thread storage keys from owner, client thread and peer branch. Never accept an owner ID or report path in request bodies.
- Ask runs synchronously. A single request can run two issuer scopes independently. Keep citations with their own periods. Annual comparison runs only through the queue to avoid synchronous comparison work and leaking CLI file paths.
- Run one bounded worker and persist each status transition with its progress event in SQLite. A process lock prevents two servers from recovering the same queue. On restart, mark unfinished comparisons interrupted. Reconcile research jobs against their Phase 13 checkpoints. Never dispatch external calls automatically after restart.
- Validate approval ownership, expiry, scope and credentials before queueing. Repeat the decision check inside the worker under the request lock. Only final reports are downloadable. Events expose status and sequence numbers. Validation failures omit submitted values.
- Local HTTP checks used real filing indexes and no paid calls. The Alphabet FY2024–25 offline comparison returned 29 groups, including 26 pending and two unresolved. The server delivered a partial Markdown report. Model-backed answers and approval execution use test doubles in the HTTP suite.

## Phase 15 · Streamlit dashboard

- Use FastAPI for filing data, evidence, questions, job status and decisions. Keep model and search credentials on the backend. The dashboard reads one tracked file directly, the saved retrieval pilot. The pilot is available even during an API outage.
- Request filing counts only on the overview. The counts cover the whole Item 1A snapshot. Repeated headings count separately in each period. Preserve manifest links and show unavailable totals when the parsed corpus is incomplete.
- Keep a separate session conversation for each ordered set of issuer and period pairs. Show exact period ends because Microsoft and Alphabet use different fiscal calendars. Clear the UI state on account changes. Reopen saved work through the caller's latest 20 runs or by UUID.
- Poll only an open queued or running job every two seconds. Stop polling on a terminal result. Comparison starts at zero new model reviews. Only a confirmed research decision submits the plan digest for live execution. Render external context separately from SEC evidence.
- In Chrome the offline Microsoft FY2025–26 comparison scored 598 pairs and returned 24 groups. The partial report displayed both periods and the FY2025 competition citation resolved to the original passage. Streamlit tests use a temporary API database to exercise review, rejection and account changes without live quota.

## Phase 16 · Regression tests and continuous integration

- Use one Windows runner with Python 3.11 and UV 0.6.11. This matches the development platform and avoids the Linux CUDA dependency set in the current lockfile. The workflow uses read-only repository access, pinned actions and no provider secrets. Only test and coverage XML files are uploaded.
- Separate portable checks from the `local_corpus` group. Synthetic filings exercise real parser boundaries, FAISS persistence, vectorless navigation, graph tools, checkpoints and HTTP evidence lookup. Deterministic model substitutes make this a correctness test. The retrieval pilot remains a separate measurement of model performance.
- A regression test exposed five ways damaged parsed data could pass the loader. Check the parser version and tree root, reconstruct each citation from the accession and ordinal, and compare offsets and stored text digests before serving evidence. These consistency checks detect accidental damage. They cannot authenticate files rewritten along with their digests.
- Preserve LF line endings for the questions file so Windows checkouts reproduce its saved digest. Recompute the pilot summary from the saved rows. Use the full local suite to check the reference spans against the parsed filings and their source digests.
- The clean local CI rehearsal passed 241 tests with 11 corpus cases deselected. Combined statement and branch coverage was 82.80% (3,006 of 3,535 statements and 734 of 982 branches). Set the initial CI threshold to 80% with CLI entry points included. The full local run passed 252 tests. Both runs emitted 83 warnings, including LangChain LiteLLM adapter deprecations. The [first hosted run](https://github.com/uniabhi/Agentic-Filing-Analyst/actions/runs/51800882798) also passed with 241 tests and 82.80% coverage. Set UV_LINK_MODE to copy in the Windows job because the cache and workspace were on separate filesystems.

## Phase 17 · Local Docker Compose deployment

- Build one non-root Linux image for the preparation job, FastAPI and Streamlit. The UV builder installs the locked runtime dependencies and selects the PyTorch CPU index on Linux x86-64. Keep the application source in the same layout as the editable checkout. The image excludes local credentials, downloaded data, indexes and run history.
- The one-off preparation job checks the host SEC cache and writes the parsed filings, FAISS indexes and MiniLM cache into named volumes. Mount these read-only for the API and keep SQLite and reports in a separate writable volume. Stop the services before rebuilding the corpus.
- Streamlit shares the API network namespace so its requests use loopback in single-user mode. Only the API receives model credentials. Publish both ports on the host loopback interface. Host requests through the Docker bridge still need client authentication on protected routes.
- The Windows Docker Desktop check used cached SEC HTML and a local copy of the pinned MiniLM snapshot. Four filings yielded 548 passages and 660 indexed chunks. An offline query loaded the model from the read-only cache. Streamlit AppTest opened a saved report, expanded evidence and rendered 24 pilot rows inside the UI container.
- The Microsoft FY2025–26 comparison checked 598 pairs. Four groups were unchanged, 16 pending and four unresolved. Removing and recreating both containers preserved the same run ID, both citations and the SHA-256 digest of the 13,643-byte Markdown download. This check used zero provider calls. It did not test fresh model downloads, hosted inference or a public deployment.

## Phase 18 · Performance and answer evaluation

- Keep retrieval scores per question and latency per execution. Compare the question digest and filing hashes to the saved pilot before running. Record startup separately and inspect missed evidence outside the timed loop. The [development report](results.md) includes the two local timing runs and the rank-31 miss.
- Check coverage against the entire parsed risk inventory. Scoring 1,382 candidate pairs and accounting for all 105 headings demonstrates scope. Measuring alignment quality requires independently labeled pairs.
- Separate quote matching from claim support. Recheck the saved two-question trial against the current filings and flag the missing historical snapshot hashes. Keep raw answers and ungraded review sheets in the ignored runtime folder. The dashboard reads only saved measurements.
- Use a separate opt-in command for a bounded dense answer run. Disable retries and fallback in this experiment so a model change cannot obscure the results. The normal application retains its existing gateway policy.
- The local Windows CI rehearsal passed 248 portable tests with 82.31% combined coverage. The full suite passed 259 tests. Both reported 83 warnings. Docker Compose reported healthy API and UI services. Streamlit AppTest rendered 24 retrieval rows, two issuer comparisons and two answer summaries in the updated image.
