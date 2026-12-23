"""Compare all risk blocks using the existing normalized Phase 4 embeddings."""

import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np

from filing_analyst.rag.context import aggregate, read_source
from filing_analyst.retrieval.dense import load_index


@dataclass
class Risk:
    passages: list[dict]
    vectors: np.ndarray

    @property
    def title(self):
        return self.passages[0]["text"]

    @property
    def key(self):
        return self.passages[0]["id"]

    @property
    def text(self):
        return " ".join(p["text"] for p in self.passages)


def inventory(item):
    source = read_source(item)
    index, docs = load_index(item)
    aggregate([(1.0, d) for d in docs], source)  # verify quoted text and offsets
    rows = {p["id"]: p for p in source["passages"]}
    grouped = defaultdict(list)
    matrix = index.reconstruct_n(0, index.ntotal)
    for doc, vector in zip(docs, matrix):
        grouped[doc.metadata["citation_id"]].append(vector)
    if set(rows) != set(grouped) or len(rows) != len(source["passages"]):
        raise ValueError("Incomplete filing index")
    risks = []
    visited = list(source["tree"]["intro_ids"])
    for topic in source["tree"]["topics"]:
        visited.extend([topic["id"], *topic["intro_ids"]])
        for risk in topic["risks"]:
            ids = [risk["id"], *risk["passage_ids"]]
            visited.extend(ids)
            if not risk["passage_ids"] or rows[risk["id"]]["kind"] != "risk":
                raise ValueError("Invalid risk block")
            risks.append(Risk([rows[i] for i in ids], np.vstack([v for i in ids for v in grouped[i]])))
    if not risks or visited != list(rows):
        raise ValueError("Incomplete or reordered Item 1A")
    return source, risks


def terms(text):
    return set(re.findall(r"\w{4,}", text.casefold()))


def similarity(a, b):
    """Best opposite chunk for each window, scored in both directions."""
    if a.text == b.text:
        return 1.0, 1.0, 1.0
    matrix = a.vectors @ b.vectors.T
    left = float(matrix.max(axis=1).mean())
    right = float(matrix.max(axis=0).mean())
    x, y = terms(a.title), terms(b.title)
    lexical = len(x & y) / max(1, len(x | y))
    return .35 * (left + right) + .2 * float(matrix[0, 0]) + .1 * lexical, left, right


def scores(old, new):
    return np.array([[similarity(a, b) for b in new] for a in old])

@dataclass
class Group:
    old: list[Risk]
    new: list[Risk]
    alignment: str
    candidates: list[dict]


def align(old, new):
    """Reciprocal best pairs, then directional containment for split/merge candidates."""
    values = scores(old, new)
    sim = values[:, :, 0]
    forward = np.argsort(-sim, axis=1, kind="stable")[:, :3]
    reverse = np.argsort(-sim.T, axis=1, kind="stable")[:, :3]
    edges = {(i, int(j)) for i, js in enumerate(forward) for j in js}
    edges.update((int(i), j) for j, ii in enumerate(reverse) for i in ii)
    pairs = [(i, int(js[0])) for i, js in enumerate(forward)
             if reverse[js[0], 0] == i and sim[i, js[0]] >= .68]
    paired_old = {i for i, _ in pairs}
    paired_new = {j for _, j in pairs}
    used_old, used_new = set(), set()
    groups = []

    def emit(left, right, kind):
        used_old.update(left)
        used_new.update(right)
        selected = [(i, j) for i, j in edges if i in left or j in right]
        candidates = [{"old": old[i].key, "new": new[j].key,
                       "score": round(float(sim[i, j]), 4)}
                      for i, j in sorted(selected, key=lambda p: (-sim[p], p))]
        groups.append(Group([old[i] for i in sorted(left)], [new[j] for j in sorted(right)],
                            kind, candidates))

    for i, j in pairs:
        left, right = [i], [j]
        if old[i].text != new[j].text:
            left += [k for k in reverse[j] if k not in paired_old and forward[k, 0] == j
                     and sim[k, j] >= .63 and values[k, j, 1] >= .74]
            right += [k for k in forward[i] if k not in paired_new and reverse[k, 0] == i
                      and sim[i, k] >= .63 and values[i, k, 2] >= .74]
        if len(left) > 1 or len(right) > 1:
            kind = "complex" if min(len(left), len(right)) > 1 else (
                "possible_split" if len(right) > 1 else "possible_merge")
        else:
            alternatives = [sim[k, j] for k in reverse[j][1:]] + [sim[i, k] for k in forward[i][1:]]
            kind = "ambiguous" if max(alternatives, default=-1) >= sim[i, j] - .03 else "pair"
        emit(left, right, kind)
    for i in range(len(old)):
        if i not in used_old:
            emit([i], [], "unmatched_old")
    for j in range(len(new)):
        if j not in used_new:
            emit([], [j], "unmatched_new")
    return groups

