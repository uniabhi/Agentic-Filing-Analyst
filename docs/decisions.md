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
