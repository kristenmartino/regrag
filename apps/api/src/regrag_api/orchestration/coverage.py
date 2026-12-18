"""Keep each explicitly requested order represented in the bounded prompt."""
import re
from itertools import zip_longest

from ..retrieval.identifiers import primary_citation_accessions


def order_sources(state: dict) -> dict[str, set[str]]:
    requested = (state.get("original_identifiers") or {}).get("orders") or []
    roles = state.get("anchored_roles") or {}
    return {n: set(primary_citation_accessions(n, roles)) for n in requested}


def prompt_chunks(state: dict, limit: int) -> list[dict]:
    chunks = state.get("retrieved_chunks") or []
    sources = order_sources(state)
    if len(sources) < 2:
        return chunks[:limit]
    # Retrieval concatenates ranked lists. Taking the first twelve can
    # discard every passage for the third order. Keep rank within each list.
    groups = [[c for c in chunks if c["accession_number"] in ids] for ids in sources.values()]
    chosen = {}
    for row in zip_longest(*groups):
        for chunk in row:
            if chunk is not None:
                chosen.setdefault(chunk["chunk_id"], chunk)
                if len(chosen) == limit:
                    return list(chosen.values())
    for chunk in chunks:
        chosen.setdefault(chunk["chunk_id"], chunk)
    return list(chosen.values())[:limit]


def missing_orders(state: dict, answer: str) -> list[str]:
    sources = order_sources(state)
    if len(sources) < 2:
        return []
    cited = set(re.findall(r"\[\[([^\]:]+):c\d+\]\]", answer))
    return [n for n, ids in sources.items() if not ids.intersection(cited)]
