"""Run with uv run --locked streamlit run src/filing_analyst/ui/app.py."""
from pathlib import Path

import streamlit as st

from filing_analyst.ui.client import ApiError, Client
from filing_analyst.ui.overview import overview
from filing_analyst.ui.views import ask, compare, evaluate, history, research, run_detail

st.set_page_config(page_title="Filing Analyst", page_icon=":material/finance:", layout="wide")
st.html(Path(__file__).with_name("style.css"))
state = st.session_state
state.setdefault("page", "Overview")


def go(page, run_id=None):
    state.page = page
    state.detail_id = run_id


def change_account():
    key = state.get("client_key", "")
    state.clear()
    state.client_key = key
    state.page = "Overview"


api = Client(state.get("client_key", ""))
pages = {"Overview": "dashboard", "Ask filings": "forum", "Compare years": "compare_arrows",
         "Research": "travel_explore", "Run history": "history", "Evaluation": "bar_chart"}
with st.sidebar:
    st.html('<div class="brand"><div class="mark"><i></i><i></i><i></i></div>Filing Analyst</div>')
    for name, icon in pages.items():
        if name in ("Overview", "Run history"):
            label = "Workspace" if name == "Overview" else "Activity"
            st.html(f'<div class="label">{label}</div>')
        st.button(name, key=f"nav_{icon}", icon=f":material/{icon}:", width="stretch",
                  type="primary" if name == state.page else "tertiary",
                  on_click=go, args=(name,))
    st.divider()
    connection = st.empty()
    with st.expander("API access"):
        st.text_input("Client key", type="password", key="client_key", on_change=change_account,
                      help="Only needed when the API requires X-API-Key. Use a client key, never a provider key.")
        st.button("Reconnect", icon=":material/refresh:")
    st.caption("For filing research only. This is not investment advice.")

try:
    filings = api.request("/filings?stats=true" if state.page == "Overview" else "/filings")
    connection.html('<div class="health"><i></i>API connected</div>')
except ApiError as error:
    connection.html('<div class="health off"><i></i>API unavailable</div>')
    if state.page != "Evaluation":
        st.error(str(error))
        if error.status == 0:
            st.code("uv run --locked python -m filing_analyst.api", language="powershell")
        st.button("Retry connection")
        st.stop()

try:
    if state.page == "Overview":
        overview(filings, api.request("/runs"), go)
    elif state.page == "Ask filings":
        ask(api, filings)
    elif state.page == "Compare years":
        compare(api, filings, go)
    elif state.page == "Research":
        research(api, go)
    elif state.page == "Evaluation":
        evaluate()
    elif state.get("detail_id"):
        run_detail(api, state.detail_id, go)
    else:
        history(api, go)
except ApiError as error:
    st.error(str(error))
    st.button("Refresh view")
