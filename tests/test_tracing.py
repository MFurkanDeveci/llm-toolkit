"""İzleme testleri: sahte saat ve sahte modelle; izler geçici klasöre yazılır."""

import itertools
from datetime import datetime

import numpy as np
import pytest
from conftest import FakeLLM, make_response

from llm_toolkit.agent import run_agent
from llm_toolkit.chunking import Chunk
from llm_toolkit.datatypes import Message, ToolCall
from llm_toolkit.embeddings import EmbeddingResult
from llm_toolkit.tracing import Tracer, load_traces
from llm_toolkit.vector_store import VectorStore

NOW = datetime(2026, 12, 7, 10, 15, 30)


class KeywordEmbedder:
    model = "keyword-test"
    WORDS = ["iade", "kargo", "puan"]

    def embed(self, texts: list[str]) -> EmbeddingResult:
        vectors = np.array([[float(w in t.lower()) for w in self.WORDS] for t in texts])
        return EmbeddingResult(vectors=vectors, model=self.model, input_tokens=4, latency_s=0.01)


TEXTS = ["İade süresi 14 gündür.", "Kargo ücreti 39,90 TL'dir.", "Her alışverişte puan kazanılır."]
CHUNKS = [Chunk(source=f"d{i}.md", index=0, text=t) for i, t in enumerate(TEXTS)]
STORE = VectorStore(CHUNKS, KeywordEmbedder().embed(TEXTS).vectors, "keyword-test")


def tracer(tmp_path, name: str = "soru", **attributes) -> Tracer:
    """Her saat okumasında 1 saniye ilerleyen sahte saatli bir Tracer."""
    clock = itertools.count().__next__
    return Tracer(name, folder=tmp_path, clock=clock, now=lambda: NOW, **attributes)


def test_nested_spans_record_parent_and_timing(tmp_path):
    with tracer(tmp_path, soru="İade?") as t:  # Kök aralık: saat 0
        with t.span("dış", kind="araç") as outer:  # 1
            with t.span("iç", kind="llm"):  # 2 → 3
                pass
            outer.set(sonuç=3)  # dış: 1 → 4
    root, outer, inner = t.trace.spans
    assert (root.name, root.parent_id, root.attributes["soru"]) == ("soru", None, "İade?")
    assert outer.parent_id == root.span_id and inner.parent_id == outer.span_id
    assert (outer.start_s, outer.duration_s, outer.attributes["sonuç"]) == (1, 3, 3)
    assert (inner.start_s, inner.duration_s) == (2, 1)
    assert t.trace.duration_s == 5  # Kök: 0 → 5


def test_error_is_recorded_and_raised_and_trace_is_still_saved(tmp_path):
    with pytest.raises(ValueError):
        with tracer(tmp_path) as t:
            with t.span("bozuk", kind="araç"):
                raise ValueError("olmadı")
    root, broken = t.trace.spans
    assert broken.status == "hata" and broken.error == "ValueError: olmadı"
    assert root.status == "hata"  # Hata yukarı doğru tüm aralıklara yansır
    assert [tr.trace_id for tr in load_traces(tmp_path)] == [t.trace.trace_id]


def test_traced_client_records_tokens_cost_and_tool_calls(tmp_path):
    call = ToolCall(id="c1", name="belgelerde_ara", arguments={"query": "iade"})
    inner = FakeLLM([make_response("Arıyorum.", tool_calls=[call])])
    with tracer(tmp_path) as t:
        client = t.wrap_client(inner)
        response = client.complete([Message(role="user", content="İade?")])
    assert response.tool_calls == [call]  # Cevap olduğu gibi geçer
    assert client.model == inner.model  # İstemcinin geri kalanı aynı
    span = t.trace.spans[1]
    assert span.kind == "llm"
    assert span.attributes["input_tokens"] == response.usage.input_tokens
    assert span.attributes["cost_usd"] == response.cost_usd
    assert span.attributes["tool_calls"] == ["belgelerde_ara"]


def test_traced_embedder_records_the_query(tmp_path):
    with tracer(tmp_path) as t:
        t.wrap_embedder(KeywordEmbedder()).embed(["iade süresi"])
    span = t.trace.spans[1]
    assert span.kind == "embedding"
    assert span.attributes["text"] == "iade süresi"
    assert span.attributes["input_tokens"] == 4


def test_traces_are_appended_to_a_daily_file_and_bad_lines_skipped(tmp_path):
    for _ in range(2):
        with tracer(tmp_path):
            pass
    path = tmp_path / "2026-12-07.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write("{yarım\n")
    traces = load_traces(tmp_path)
    assert len(traces) == 2
    assert traces[0].trace_id != traces[1].trace_id


def test_agent_run_is_fully_traced(tmp_path):
    search = ToolCall(id="c1", name="belgelerde_ara", arguments={"query": "iade"})
    llm = FakeLLM([make_response(tool_calls=[search]), make_response("14 gün [d0.md #0].")])
    with tracer(tmp_path) as t:
        run = run_agent("İade?", STORE, t.wrap_embedder(KeywordEmbedder()), t.wrap_client(llm), k=1)
    kinds = [s.kind for s in t.trace.spans]
    assert kinds == ["istek", "llm", "embedding", "llm"]  # Sıra: düşün, ara, cevapla
    assert t.trace.cost_usd == pytest.approx(run.cost_usd)
    assert t.trace.llm_calls == 2
