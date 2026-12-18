from types import SimpleNamespace

from regrag_api.orchestration.coverage import missing_orders, prompt_chunks
from regrag_api.orchestration.nodes.verify import regenerate_or_finalize


def sample():
    return {
        "original_identifiers": {"orders": ["2222", "841", "745"]},
        "anchored_roles": {n: {"primary": [n], "rehearing": [n + "-A"]}
                           for n in ("2222", "841", "745")},
        "retrieved_chunks": [{"accession_number": n, "chunk_id": f"{n}:c{i:04d}"}
                             for n in ("2222", "841", "745") for i in range(10)],
    }


def test_third_order_is_not_starved_by_prompt_cap():
    s = sample()
    selected = prompt_chunks(s, 12)
    assert [c["accession_number"] for c in selected] == ["2222", "841", "745"] * 4
    assert len({c["chunk_id"] for c in selected}) == 12
    s["original_identifiers"]["orders"] = ["2222"]
    assert prompt_chunks(s, 12) == s["retrieved_chunks"][:12]


def test_final_citations_must_cover_requested_orders_directly():
    s = sample()
    assert missing_orders(s, "[[2222:c0001]] [[841-A:c0001]]") == ["841", "745"]
    assert not missing_orders(s, "[[2222:c0001]] [[841:c0001]] [[745:c0002]]")


def test_refusal_after_retry_stops_the_loop():
    state = {"refusal_emitted": True, "verification_result": SimpleNamespace(action="regenerate")}
    assert regenerate_or_finalize(state) == "finalize"


def test_uncited_refusal_explanation_stays_in_audit(monkeypatch):
    from importlib import import_module
    node = import_module("regrag_api.orchestration.nodes.synthesize")
    raw = '{"refused": true, "refusal_reason": "Unsupported claim about Order 872"}'
    response = SimpleNamespace(
        content=[SimpleNamespace(text=raw)],
        usage=SimpleNamespace(input_tokens=5, output_tokens=2),
    )
    messages = SimpleNamespace(create=lambda **kwargs: response)
    monkeypatch.setattr(node, "get_client", lambda: SimpleNamespace(messages=messages))
    result = node.synthesize({
        "query": "What about local permits?",
        "retrieved_chunks": [{"accession_number": "a", "chunk_id": "a:c0001",
                              "chunk_text": "Unrelated passage"}],
    })
    assert result["refusal_reason"] == "llm_refusal"
    assert result["draft_answer"] == raw
    assert "Order 872" not in result["final_answer"]
    assert "enough evidence" in result["final_answer"]
