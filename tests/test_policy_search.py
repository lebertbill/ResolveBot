from conftest import TODAY
from resolvebot.policy_search import PolicyIndex, parse_policies


def test_parse_splits_documents_and_sections(data):
    docs = parse_policies(open(data["policies"], encoding="utf-8").read())
    assert set(docs) == {"returns_policy", "returns_policy_old", "warranty_policy", "shipping_update", "faq_general"}
    assert [sec for sec, *_ in docs["returns_policy"]["sections"]] == ["§2", "§2.1"]


def test_superseded_and_future_docs_are_not_citable(data):
    ix = PolicyIndex(data["policies"], data["manifest"], TODAY)
    doc_ids = {c.doc_id for c in ix.chunks}
    assert "returns_policy_old" not in doc_ids          # superseded: never used
    assert "shipping_update" not in doc_ids             # starts 1 May 2026, after APP_TODAY
    assert ("returns_policy", "§2.1") in ix.citable


def test_policy_ranks_before_faq(data):
    ix = PolicyIndex(data["policies"], data["manifest"], TODAY)
    results = ix.search("how long do I have to return items")["results"]
    assert results[0]["doc_id"] == "returns_policy"
    assert all(r["doc_id"] != "returns_policy_old" for r in results)


def test_future_doc_is_mentioned_as_upcoming(data):
    ix = PolicyIndex(data["policies"], data["manifest"], TODAY)
    out = ix.search("new shipping fee")
    assert any(u["doc_id"] == "shipping_update" for u in out.get("upcoming_changes", []))
    assert all(r["doc_id"] != "shipping_update" for r in out["results"])
