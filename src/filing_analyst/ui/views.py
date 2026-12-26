"""Interactive screens. Only explicit submissions start a request or spend quota."""
from datetime import datetime, timezone
from html import escape
from uuid import UUID

import streamlit as st

from filing_analyst.ui.client import ApiError, pilot, safe_link, years
from filing_analyst.ui.overview import BLUE, TEAL, NAMES, run_label, tag, title

TOPICS = {"ai-infrastructure": "AI infrastructure", "cybersecurity": "Cybersecurity",
          "competition": "Competition"}


def evidence(api, ref, key):
    cid = ref["citation_id"]
    st.text(ref["quote"])
    with st.expander("Evidence · " + cid.split(":")[-1]):
        st.code(cid, language=None, wrap_lines=True)
        if url := safe_link(ref["url"]):
            st.link_button("Open SEC filing ↗", url)
        if st.toggle("Full passage", key=key + cid):
            source = api.request("/evidence/" + cid)
            st.caption(" · ".join(source["section_path"][:4]))
            st.text(source["excerpt"])


def ask(api, filings):
    title("Ask filings", "Ask about one annual report or compare two companies with separate citations.")
    state = st.session_state
    with st.container(border=True, key="panel_ask"):
        company, fy, peer = st.columns([2, 1, 1.4])
        ticker = company.selectbox("Company", list(NAMES), format_func=NAMES.get)
        year = fy.selectbox("Fiscal year", years(filings, ticker), key=f"year_{ticker}")
        other = next(t for t in NAMES if t != ticker)
        compare_peer = peer.toggle("Include " + NAMES[other])
        scopes = [{"ticker": ticker, "year": year}]
        if compare_peer:
            peer_year = peer.selectbox(NAMES[other] + " fiscal year", years(filings, other))
            scopes.append({"ticker": other, "year": peer_year})
            st.caption("Use a neutral question without company names or years.")
        periods = {(f["ticker"], int(f["period_end"][:4])): f["period_end"] for f in filings}
        st.caption(" · ".join(f"{s['ticker']} period ending {periods[s['ticker'], s['year']]}"
                             for s in scopes))
        with st.form("question", clear_on_submit=True, border=False):
            topic = st.text_area("Question", placeholder="What risks are disclosed about AI infrastructure?",
                                 max_chars=1150, height=104)
            st.caption("Uses model quota. Answers are limited to Item 1A.")
            submit = st.form_submit_button("Ask filings", type="primary")
    scope_id = tuple((s["ticker"], s["year"]) for s in scopes)
    sessions = state.setdefault("conversations", {})
    conversation = sessions.setdefault(scope_id, {"history": []})
    if submit and not topic.strip():
        st.warning("Enter a question about the selected filings.")
    elif submit:
        body = {"question": topic, "scopes": scopes}
        if "thread" in conversation:
            body["thread_id"] = conversation["thread"]
        with st.spinner("Checking the selected filings…"):
            response = api.request("/ask", body)
        conversation["thread"] = response["thread_id"]
        blocked = any(a["status"] == "blocked" for a in response["answers"])
        conversation["history"].append(("Request withheld" if blocked else topic, response["answers"]))
    if conversation["history"] and st.button("New conversation", icon=":material/add_comment:"):
        del sessions[scope_id]
        st.rerun()
    for i, (question, answers) in reversed(list(enumerate(conversation["history"]))):
        st.text(question)
        for j, (column, answer) in enumerate(zip(st.columns(len(answers)), answers)):
            with column, st.container(border=True, key=f"panel_answer{i}_{j}"):
                if len(answers) == 1 and len(scopes) > 1:
                    st.subheader("Request status")
                else:
                    st.subheader(f"{NAMES[scopes[j]['ticker']]} · FY{scopes[j]['year']}")
                st.html(tag(answer["status"]))
                if answer["message"]:
                    st.text(answer["message"])
                for k, claim in enumerate(answer["claims"]):
                    st.text(claim["statement"])
                    st.caption("Supporting excerpt")
                    evidence(api, claim, f"qa{i}_{j}_{k}")
                if answer["mode"]:
                    st.caption(f"{answer['mode'].title()} retrieval · {answer['reported_tokens'] or '—'} tokens")


def compare(api, filings, go):
    title("Compare years", "Review one issuer’s risk disclosures across consecutive fiscal years.")
    ticker = st.selectbox("Company", list(NAMES), format_func=NAMES.get)
    options = years(filings, ticker)
    start = st.selectbox("Reporting periods", [y for y in options if y + 1 in options],
                         format_func=lambda y: f"FY {y}  →  FY {y + 1}")
    with st.form("compare"):
        focus = st.text_input("Prioritize a topic (optional)", max_chars=1200, placeholder="e.g. cybersecurity")
        limit = st.slider("Maximum new model reviews", 0, 10, 0)
        st.caption("Set to 0 for offline comparison. Higher limits spend model quota. All risk groups remain in the report.")
        if st.form_submit_button("Compare filings", type="primary"):
            job = api.request("/compare-years", {"ticker": ticker, "start": start, "end": start+1,
                                                 "limit": limit, "focus": focus})
            go("Run history", job["run_id"])
            st.rerun()


def research(api, go):
    title("Research", "Plan a focused comparison with dated issuer context. Review the scope before execution.")
    with st.form("research"):
        issuer = st.selectbox("Companies", ["both", *NAMES],
                              format_func=lambda t: NAMES.get(t, "Microsoft and Alphabet"))
        topic = st.selectbox("Research topic", list(TOPICS), format_func=TOPICS.get)
        today = datetime.now(timezone.utc).date()
        cutoff = st.date_input("Web publication cutoff", value=today, max_value=today)
        st.caption("Planning is offline. Only approval authorizes web searches and model calls.")
        if st.form_submit_button("Create review plan", type="primary"):
            job = api.request("/research", {"issuer": issuer, "topic": topic, "as_of": cutoff.isoformat()})
            go("Run history", job["run_id"])
            st.rerun()


def history(api, go):
    title("Run history", "Reopen a saved decision or download a report from this API account.")
    with st.form("lookup"):
        field, action = st.columns([4, 1], vertical_alignment="bottom")
        uid = field.text_input("Open by run ID")
        if action.form_submit_button("Open run", width="stretch"):
            try:
                uid = str(UUID(uid.strip()))
            except ValueError:
                st.error("Enter a valid run ID.")
            else:
                api.request("/runs/" + uid)
                go("Run history", uid)
                st.rerun()
    runs = api.request("/runs")
    st.caption("Latest 20 requests" if runs else "No comparisons or research requests yet.")
    for job in runs:
        uid = job["run_id"]
        with st.container(border=True, key="panel_" + uid):
            a, b, c = st.columns([3, 1, 1], vertical_alignment="center")
            a.html(run_label(job))
            b.caption(uid[:8])
            c.button("Open", key=uid, on_click=go, args=("Run history", uid), width="stretch")


def review(api, job):
    review_data = job["review"]
    scope = review_data["scope"]
    st.subheader("Review the research plan")
    st.caption(f"Expires {review_data['expires_at']} · Web publication cutoff {scope['web_published_through']}")
    for item in scope["tasks"]:
        with st.container(border=True, key="panel_" + item["issuer"]):
            st.subheader(item["query"])
            st.text("Item 1A · " + " → ".join(item["periods"]))
            st.caption("SEC accessions · " + " / ".join(item["accessions"]))
            st.text("Approved sites · " + ", ".join(item["allowed_hosts"]))
            for link in item["fallback_pages"]:
                st.text("Fallback · " + link)
    st.info(f"Up to {scope['max_searches']} Tavily searches, {scope['max_page_fetches']} page downloads "
            f"and {scope['max_model_attempts']} model attempts. "
            f"Input reservation {scope['input_reservation']:,} units · {scope['active_seconds']} seconds.")
    uid = job["run_id"]
    confirmed = st.checkbox("I reviewed the scope and authorize live quota use.", key="confirm"+uid)
    a, b = st.columns(2)
    action = None
    if a.button("Approve and start", disabled=not confirmed, type="primary", key="yes"+uid) and confirmed:
        action = "approve"
    if b.button("Reject plan", key="no"+uid):
        action = "reject"
    if action:
        api.request(f"/research/{uid}/approve", {"decision": action,
                                                 "approval_digest": review_data["approval_digest"]})
        st.rerun()


def comparison_report(api, data, uid):
    st.subheader(f"{data['ticker']} · {data['old_period']} → {data['new_period']}")
    st.caption(f"{data['old_risks']} older headings · {data['new_risks']} newer headings · "
               f"{data['pairs_scored']} pairs checked")
    if data["offline"]:
        st.info("Offline alignment. Pending rows have not received a model review.")
    selected = st.selectbox("Review status", ["All", *data["counts"]], key="status"+uid,
                            format_func=lambda s: f"{s.capitalize()} ({data['counts'].get(s, len(data['rows']))})")
    filtered = [i for i, row in enumerate(data["rows"]) if selected in ("All", row["status"])]
    if not filtered:
        return
    def label(index):
        row = data["rows"][index]
        refs = row["new"] or row["old"]
        return f"{index+1:02}  ·  {refs[0]['quote'][:118]}"
    i = st.selectbox("Risk group", filtered, format_func=label, key="row"+uid+selected)
    row = data["rows"][i]
    st.html(tag(row["status"]) + " &nbsp; " + escape(row["alignment"].replace("_", " ")))
    if row["reason"] != "offline":
        st.text(row.get("summary") or row["reason"].replace("_", " ").capitalize())
    if coverage := row.get("coverage"):
        st.caption(f"Checked {coverage['risks_checked']} headings and {coverage['passages_checked']} "
                   "passages in the other filing. Unmatched wording alone cannot establish absence.")
    for column, side in zip(st.columns(2), ["old", "new"]):
        with column, st.container(border=True, key="panel_" + side):
            st.subheader("FY " + data[side+"_period"][:4])
            for ref in row[side]:
                evidence(api, ref, f"{uid}{side}{i}")
            if not row[side]:
                st.caption("No matched heading. Check the full filing before inferring absence.")
            if row.get(side+"_evidence"):
                st.caption("Selected support")
                evidence(api, row[side+"_evidence"], f"{uid}{side}{i}_support")


def research_report(api, data):
    st.caption(f"Web publication cutoff {data['scope']['web_published_through']} · "
               "This review covers one matched risk per issuer.")
    if data["status"] == "partial":
        st.warning("Review incomplete. Missing evidence cannot establish absence or agreement.")
    st.subheader("SEC filing findings")
    for row in data["rows"]:
        filing = row["filing"]
        st.markdown("**" + NAMES[row["ticker"]] + "**")
        st.html(tag(filing["status"]))
        if filing.get("summary"):
            st.text(filing["summary"])
        for column, year, key in zip(st.columns(2), row["periods"], ["old_evidence","new_evidence"]):
            if filing.get(key):
                with column:
                    st.caption(f"FY {year}")
                    evidence(api, filing[key], row["ticker"]+key)
    st.subheader("External context")
    st.caption("Issuer publications are background. Check the filing quotes for disclosure changes.")
    for row in data["rows"]:
        context = row["context"]
        st.text(f"{row['ticker']} · " + context["status"].replace("_", " "))
        if page := context.get("page"):
            st.text(page["title"])
            st.caption(f"Published {page['published']} · Accessed {page['accessed']}")
            st.text(page["quote"])
            if url := safe_link(page["url"]):
                st.link_button("Open issuer publication ↗", url)


@st.fragment(run_every=2)
def progress(api, uid):
    try:
        job = api.request("/runs/" + uid)
        if job["status"] not in ("queued", "running"):
            st.rerun()
        st.info("Queued for the local worker…" if job["status"] == "queued" else "Analysis in progress…")
        st.caption("Checking every two seconds. You can leave this page and return through Run history.")
    except ApiError as error:
        st.warning(str(error))


def run_detail(api, uid, go):
    st.button("All runs", icon=":material/arrow_back:", type="tertiary", on_click=go, args=("Run history",))
    job = api.request("/runs/" + uid)
    title("Year comparison" if job["kind"] == "comparison" else "Research brief", "Run " + uid)
    st.html(tag(job["status"]))
    if job["status"] in ("queued", "running"):
        progress(api, uid)
    elif job["status"] == "pending":
        review(api, job)
    elif data := job["report"]:
        st.download_button("Download Markdown", api.request(f"/runs/{uid}/report", download=True),
                           file_name=uid+".md", mime="text/markdown", icon=":material/download:", on_click="ignore")
        if job["kind"] == "comparison":
            comparison_report(api, data, uid)
        else:
            research_report(api, data)
        st.caption(data["notice"])
    elif job["status"] == "rejected":
        st.info("Plan rejected. No research was started.")
    else:
        st.warning("Review the run status and quota before creating a new request.")


def evaluate():
    title("Retrieval evaluation", "Development pilot · 12 factual questions · provisional labels")
    data = pilot()
    summary = data["summary"]
    st.caption("Saved benchmark " + data["run"] + " · Values do not update when you submit new questions.")
    for key, label in [("recall_at_5", "Recall @ 5"), ("mrr", "Mean reciprocal rank"),
                       ("context_precision", "Context precision"), ("context_recall", "Context recall")]:
        with st.container(border=True, key="panel_"+key):
            st.subheader(label)
            for method, name, color in [("dense", "FAISS", BLUE), ("tree", "Tree navigation", TEAL)]:
                value = summary[method][key]["mean"]
                display = f"{value:.3f}" if key == "mrr" else f"{value:.1%}"
                st.html(f'<div class="phead small">{name}<b>{display}</b></div>'
                        f'<div class="evalbar"><i style="width:{100*value}%;background:{color}"></i></div>')
    st.caption("One tree retrieval error counted as a miss. This pilot measures retrieval, not answer correctness.")
    with st.expander("Inspect individual results"):
        st.dataframe([{"Case": r["id"], "Method": r["mode"], "Status": r["status"],
                       "Recall @ 5": r["recall_at_5"], "Latency (ms)": r.get("retrieval_ms")}
                      for r in data["rows"]], hide_index=True)

    perf = pilot("performance")
    dense = perf["dense"]
    times = dense["latency_ms"]
    st.subheader("Local performance")
    st.caption(f"{perf['platform']} CPU · {times['n']} warm FAISS queries · "
               f"{perf['repeats']} repeats per question · embedding, search and context assembly")
    first, second, third = st.columns(3)
    first.metric("Median retrieval", f"{times['p50']} ms")
    second.metric("95th percentile", f"{times['p95']} ms")
    third.metric("Model load", f"{perf['model_load_ms']/1000:.1f} s")
    for row in dense["rows"]:
        if ranks := row.get("group_ranks_at_100"):
            display = ", ".join(str(rank or ">100") for rank in ranks)
            st.caption(f"{row['id']} · Evidence ranks beyond the top-five test · {display}")
    st.dataframe([{"Issuer": r["ticker"], "Headings verified": r["headings_verified"],
                   "Groups": r["groups"], "Pending": r["counts"].get("pending", 0),
                   "Unresolved": r["counts"].get("unresolved", 0),
                   "Median (ms)": r["latency_ms"]["p50"], "p95 (ms)": r["latency_ms"]["p95"]}
                  for r in perf["comparisons"]], hide_index=True)
    st.caption("Offline comparisons check disclosure coverage. Matching accuracy still needs human labels.")

    answers = pilot("answer_pilot")
    st.subheader("Answer review")
    st.caption("Saved run " + answers["run"] + " · An exact quote can still fail to support a claim.")
    st.dataframe([{"Method": "FAISS" if mode == "dense" else "Tree navigation",
                   "Factual answers": f"{sum(r.get('answered', 0) for r in answers['rows'] if r['mode'] == mode)}/{s['answered']['n']}",
                   "Exact quotes": f"{s['exact_quotes']}/{s['claims']}",
                   "Judge-supported claims": f"{s['supported_claims']}/{s['graded_claims']}"
                   if s["graded_claims"] else "Ungraded"}
                  for mode, s in answers["summary"].items()], hide_index=True)
    st.caption("Independent model grades are provisional. Human calibration is pending.")
