"""Display counts derived from the current filing manifest and saved jobs."""
from base64 import b64encode
from html import escape
from math import ceil

import streamlit as st

from filing_analyst.ui.client import safe_link

NAMES = {"MSFT": "Microsoft", "GOOG": "Alphabet"}
BLUE, TEAL = "#315ee6", "#15aa9a"
ICONS = {
    "Companies": '<path d="M3 21h18M5 21V4h10v17m0-12h4v12M8 8h4m-4 4h4m-4 4h4"/>',
    "10-K filings": '<path d="M6 3h8l5 5v13H6zM14 3v6h5M9 13h7m-7 4h5"/>',
    "Risk factors": '<path d="M12 2 3 6v6q1 7 9 10 8-3 9-10V6zM12 7v6m0 3v1"/>',
    "Passages": '<path d="m2 7 10-5 10 5-10 5zM2 12l10 5 10-5M2 17l10 5 10-5"/>',
}


def glyph(name, color):
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" width="19" height="19" viewBox="0 0 24 24" '
           f'fill="none" stroke="{color}" stroke-width="1.8" stroke-linejoin="round" '
           f'stroke-linecap="round">{ICONS[name]}</svg>')
    encoded = b64encode(svg.encode()).decode()
    return (f'<span class="glyph" style="background:{color}12">'
            f'<img alt="" src="data:image/svg+xml;base64,{encoded}"></span>')


def tag(status):
    return f'<span class="tag {escape(status)}">{escape(status.replace("_", " ").capitalize())}</span>'


def title(label, sub):
    st.html(f'<h1>{escape(label)}</h1><div class="subtitle">{escape(sub)}</div>')


def run_label(run):
    comparison = run["kind"] == "comparison"
    icon = glyph("10-K filings" if comparison else "Passages", BLUE if comparison else TEAL)
    label = "Year comparison" if comparison else "Research brief"
    subject = run["subject"] or run["run_id"][:8]
    return (f'<div class="runrow">{icon}<div class="runname">{label}'
            f'<div class="small">{escape(subject)}</div></div>{tag(run["status"])}</div>')


def chart(filings):
    maximum = max(f["risk_count"] for f in filings)
    step = max(1, ceil(maximum / 3))
    ticks = "".join(f'<div class="tick" style="bottom:{i/3*100}%"><span>{step*i}</span></div>'
                    for i in range(4))
    groups, legend = "", ""
    for ticker, color in zip(NAMES, (BLUE, TEAL)):
        legend += f'<span><i style="background:{color}"></i>{NAMES[ticker]}</span>'
        bars = ""
        for f in sorted(filings, key=lambda x: x["period_end"]):
            if f["ticker"] == ticker:
                value = f["risk_count"]
                year = f["period_end"][:4]
                bars += (f'<div class="bar" title="{ticker} FY{year} · {value} headings" '
                         f'style="--bar:{color};height:{value/(3*step)*100}%">'
                         f'<b>{value}</b><small>FY {year}</small></div>')
        groups += f'<div class="group">{bars}</div>'
    st.html(f'<div class="paper"><div class="phead"><div class="ptitle">Risk factors by filing</div>'
            f'<div class="legend">{legend}</div></div><div class="plot">{ticks}'
            f'<div class="groups">{groups}</div></div></div>')


def overview(filings, runs, go):
    left, right = st.columns([4, 1], vertical_alignment="center")
    with left:
        title("Research overview", "Explore risk disclosures in SEC 10-K filings · Item 1A")
    right.button("Ask a question", icon=":material/arrow_forward:", icon_position="right",
                 type="primary", width="stretch", on_click=go, args=("Ask filings",))
    complete = bool(filings) and all(f.get("risk_count") is not None and
                                    f.get("passage_count") is not None for f in filings)
    counts = [len(set(f["ticker"] for f in filings)), len(filings)]
    counts.extend(sum(f[k] for f in filings) if complete else "—" for k in ("risk_count", "passage_count"))
    cards = "".join(
        f'<div class="stat"><div class="statname">{name}{glyph(name, color)}</div>'
        f'<strong>{n}</strong></div>'
        for name, n, color in zip(ICONS, counts, (BLUE, "#7754d1", "#d17a17", TEAL)))
    st.html(f'<div class="statgrid">{cards}</div>')
    left, right = st.columns([1.55, 1], gap="medium")
    with left:
        if complete:
            chart(filings)
        else:
            st.info("Parse all filings to see the risk factor chart.")
    with right, st.container(border=True, key="panel_recent"):
        st.html('<div class="ptitle">Recent runs</div>')
        if runs:
            st.html("".join(run_label(r) for r in runs[:3]))
        else:
            st.caption("Your comparisons and research briefs will appear here.")
            st.button("Compare years", on_click=go, args=("Compare years",))
        st.button("View run history", type="tertiary", icon=":material/arrow_forward:",
                  icon_position="right", on_click=go, args=("Run history",))
    rows = ""
    for f in sorted(filings, key=lambda f: (f["ticker"], f["period_end"]), reverse=True):
        url = safe_link(f["url"])
        link = f'<a href="{escape(url)}" target="_blank" rel="noopener noreferrer">Open 10-K ↗</a>' if url else ""
        rows += (f'<tr><td>{escape(NAMES[f["ticker"]])}<span class="ticker">{escape(f["ticker"])}</span></td>'
                 f'<td>FY {f["period_end"][:4]}</td><td>{escape(f["period_end"])}</td>'
                 f'<td>{f["risk_count"] if f["risk_count"] is not None else "—"}</td>'
                 f'<td>{f["passage_count"] if f["passage_count"] is not None else "—"}</td><td>{link}</td></tr>')
    st.html('<div class="paper"><div class="phead" style="margin-bottom:15px">'
            '<div class="ptitle">Filing library</div><span class="small">Source · SEC EDGAR</span></div>'
            '<div class="scroll"><table class="library"><thead><tr><th>Company</th><th>Fiscal year</th>'
            '<th>Period end</th><th>Risk factors</th><th>Passages</th><th>Source</th></tr></thead>'
            f'<tbody>{rows}</tbody></table></div></div>')
    st.caption("Risk factors count extracted headings in each filing. Repeated disclosures count in each year.")
