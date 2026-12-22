"""Keep source text and character offsets separate from embedding context."""

from langchain_core.documents import Document

LIMIT = 220
OVERLAP = 30


def chunks(doc, tokenizer):
    filing = doc["filing"]
    for row in doc["passages"]:
        text = row["text"]
        path = row["section_path"]
        context = path[-1] if row["kind"] == "paragraph" and len(path) >= 5 else ""
        prefix = context + "\n" if context else ""
        if len(tokenizer.encode(prefix)) > 80:
            prefix = ""
        budget = LIMIT - len(tokenizer.encode(prefix))
        tokens = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                           verbose=False)
        spans = tokens["offset_mapping"]
        if not spans:
            raise ValueError(f"Empty passage {row['id']}")
        start = 0
        while start < len(spans):
            stop = min(start + budget, len(spans))
            left = spans[start][0]
            right = spans[stop - 1][1]
            excerpt = text[left:right]
            count = len(tokenizer.encode(prefix + excerpt))
            # A wordpiece at a new window boundary can tokenize differently.
            while count > LIMIT:
                stop -= 1
                if stop <= start + OVERLAP:
                    raise ValueError(f"Token budget exceeded for {row['id']}")
                right = spans[stop - 1][1]
                excerpt = text[left:right]
                count = len(tokenizer.encode(prefix + excerpt))
            yield Document(page_content=excerpt, metadata={
                "chunk_id": f"{row['id']}:{left}-{right}",
                "citation_id": row["id"], "kind": row["kind"],
                "section_path": path, "section_url": doc["section_url"],
                "ticker": filing["ticker"], "period_end": filing["period_end"],
                "accession": filing["accession"], "item": "1A",
                "start": row["start"] + left, "end": row["start"] + right,
                "prefix": prefix, "tokens": count,
            })
            if stop == len(spans):
                break
            start = stop - OVERLAP
