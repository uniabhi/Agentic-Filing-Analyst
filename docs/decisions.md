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
