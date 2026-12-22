"""Extract Item 1A from the Microsoft and Alphabet HTML layouts in filings.csv."""

import re
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag

START = re.compile(r"item\s+1a\.?\s*risk factors\.?", re.I)
END = re.compile(r"item\s+1b\.?\s*unresolved staff comments\.?", re.I)
PAGE = re.compile(r"\d{1,3}\.?|Part I|Item 1A|Item 1B, 1C|Table of Contents", re.I)
HIDDEN = re.compile(r"(?:display\s*:\s*none|visibility\s*:\s*hidden)", re.I)
BOLD = re.compile(r"font-weight\s*:\s*(?:bold|[7-9]00)", re.I)
ITALIC = re.compile(r"font-style\s*:\s*italic", re.I)


@dataclass
class Block:
    kind: str
    text: str


def clean(text: str) -> str:
    return " ".join(text.split())


def visible_blocks(data: bytes) -> list[tuple[Tag, str]]:
    # Preserve inline word fragments. A space between every span breaks words.
    # Inline XBRL filings may prepend an XML declaration to HTML.
    data = re.sub(rb"^\s*<\?xml[^>]*\?>", b"", data, count=1)
    soup = BeautifulSoup(data, "lxml", from_encoding="utf-8")
    for tag in soup.find_all(["script", "style", "noscript", "ix:header", "ix:hidden"]):
        if tag.parent:
            tag.decompose()
    for tag in soup.find_all(attrs={"hidden": True}) + soup.find_all(style=HIDDEN):
        if tag.parent:
            tag.decompose()
    for br in soup.find_all("br"):
        br.replace_with(" ")

    result = []
    for node in soup.find_all(["p", "div", "h1", "h2", "h3", "h4", "li"]):
        if node.name in {"div", "li"} and node.find(["div", "p", "h1", "h2", "h3", "h4", "li"]):
            continue
        text = clean(node.get_text())
        if text:
            result.append((node, text))
    return result


def classify(node: Tag, text: str, ticker: str) -> list[Block]:
    if "item-list-element-wrapper" in node.parent.get("class", []):
        return [Block("paragraph", "• " + text)]
    if text.startswith("•"):
        return [Block("paragraph", "• " + text[1:].lstrip())]

    first = node.find(string=lambda s: s and s.strip())
    tags = []
    if first:
        for parent in first.parents:
            tags.append(parent)
            if parent is node:
                break
    bold = any(t.name in {"b", "strong"} or BOLD.search(t.get("style", "")) for t in tags)
    italic = any(t.name in {"i", "em"} or ITALIC.search(t.get("style", "")) for t in tags)
    if ticker == "GOOG":
        if bold and italic:
            return [Block("risk", text)]
        if bold and re.match(r"^(Risks (Specific|Related) to|General Risks)", text, re.I):
            return [Block("topic", text)]
    elif ticker == "MSFT":
        if text.isupper() and "RISKS" in text.split():
            return [Block("topic", text)]
        if bold and italic:
            return [Block("subheading", text)]
        if bold:
            # A bold "AI:" is a list label within a risk, not a new risk.
            prefix = clean(str(first))
            if prefix.endswith(":"):
                return [Block("paragraph", text)]
            # Collect all contiguous bold fragments, even inside nested spans.
            fragments = []
            for string in node.strings:
                if string.strip() and not any(
                    t.name in {"b", "strong"} or BOLD.search(t.get("style", ""))
                    for t in string.parents
                ):
                    break
                fragments.append(str(string))
            title = clean("".join(fragments))
            body = text[len(title):].strip()
            if body.startswith("."):
                title += "."
                body = body[1:].strip()
            parts = [Block("risk", title)]
            if body:
                parts.append(Block("paragraph", body))
            return parts
    return [Block("paragraph", text)]


def extract_section(data: bytes, ticker: str) -> tuple[str | None, list[Block]]:
    if ticker not in {"GOOG", "MSFT"}:
        raise ValueError(f"Unsupported layout for {ticker}")
    rows = visible_blocks(data)
    boundaries = []
    for i, (node, text) in enumerate(rows):
        if (START.fullmatch(text) or END.fullmatch(text)) and not node.find_parent("table"):
            boundaries.append((i, bool(START.fullmatch(text))))
    candidates = [
        (a, b) for (a, is_start), (b, next_start) in zip(boundaries, boundaries[1:])
        if is_start and not next_start and b - a > 3
    ]
    if len(candidates) != 1:
        raise ValueError("Missing or ambiguous Item 1A boundaries")
    start, end = candidates[0]
    heading = rows[start][0]
    anchor = heading.get("id")
    if not anchor:
        for sibling in heading.previous_siblings:
            if isinstance(sibling, Tag):
                if sibling.get("id") and not clean(sibling.get_text()):
                    anchor = sibling["id"]
                    break
                if clean(sibling.get_text()) and not sibling.find("table"):
                    break

    blocks = []
    page_break = False
    for node, text in rows[start + 1:end]:
        if PAGE.fullmatch(text):
            page_break = True
            continue
        if re.match(r"^ITEM\s+(?:1C|2)\.", text, re.I):
            raise ValueError("Unexpected section inside Item 1A")
        parts = classify(node, text, ticker)
        if (page_break and blocks and blocks[-1].kind == parts[0].kind == "paragraph"
                and not blocks[-1].text.endswith((".", "!", "?", ":", ";"))
                and not text.startswith("•")):
            blocks[-1].text += " " + parts.pop(0).text
        blocks.extend(parts)
        page_break = False
    return anchor, blocks
