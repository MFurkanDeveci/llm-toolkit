"""İzleme (Ders 6.1): bir isteğin hangi adımlardan geçtiğini, sürelerini ve maliyetini kaydeder.

İz (trace): tek bir isteğin tam dökümü. Aralık (span): o istekteki tek bir adım (bir model
çağrısı, bir embedding). Aralıklar iç içe olabilir; her biri ne zaman başladığını, ne kadar
sürdüğünü, başarılı olup olmadığını ve adıma özel bilgileri (token, maliyet, sorgu) tutar.

Agent kodunu değiştirmeden ölçüyoruz: istemci ve embedder'ı "sarmalayan" nesneler (wrap_client,
wrap_embedder) her çağrıyı bir aralık olarak kaydedip asıl nesneye iletir.

Kullanım:
    with Tracer("soru", question=question) as tracer:
        run = run_agent(question, store, tracer.wrap_embedder(embedder), tracer.wrap_client(client))
    print(tracer.trace.trace_id)  # İz, blok bitince data/traces/GÜN.jsonl dosyasına eklenir

Terminalde son izi gör: uv run python -m llm_toolkit.tracing
Not: izler kullanıcının sorusunu ve arama sorgularını içerir; kişisel veri maskelemesi Ders 6.6.
"""

import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ValidationError

from llm_toolkit.datatypes import LLMResponse, Message, Tool
from llm_toolkit.embeddings import EmbeddingResult
from llm_toolkit.providers.base import LLMClient
from llm_toolkit.vector_store import Embedder

TRACES_DIR = Path("data/traces")
SpanKind = Literal["istek", "llm", "embedding", "araç"]


class Span(BaseModel):
    span_id: int
    parent_id: int | None  # Kök aralıkta None
    name: str
    kind: SpanKind
    start_s: float  # İzin başından itibaren
    duration_s: float = 0.0
    status: Literal["ok", "hata"] = "ok"
    error: str | None = None
    attributes: dict[str, Any] = {}

    def set(self, **attributes: Any) -> None:
        """Aralığa bilgi ekler (örn. token sayısı, sonuç sayısı)."""
        self.attributes.update(attributes)


class Trace(BaseModel):
    trace_id: str
    name: str
    started_at: datetime
    spans: list[Span]  # İlk eleman kök aralık (tüm istek)

    @property
    def duration_s(self) -> float:
        return self.spans[0].duration_s

    @property
    def cost_usd(self) -> float:
        return sum(s.attributes.get("cost_usd", 0.0) for s in self.spans)

    @property
    def llm_calls(self) -> int:
        return sum(s.kind == "llm" for s in self.spans)

    @property
    def status(self) -> str:
        return self.spans[0].status


class Tracer:
    """Bir isteğin izini tutar. "with" bloğu tüm isteği kapsar; blok bitince iz kaydedilir."""

    def __init__(
        self,
        name: str,
        *,
        folder: Path = TRACES_DIR,
        clock: Callable[[], float] = time.perf_counter,
        now: Callable[[], datetime] = datetime.now,
        **attributes: Any,
    ):
        started_at = now()
        self.trace = Trace(
            trace_id=f"{started_at:%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}",
            name=name,
            started_at=started_at,
            spans=[],
        )
        self.folder = folder
        self._clock = clock
        self._start = clock()
        self._stack: list[Span] = []  # Şu an açık olan aralıklar (en içteki en sonda)
        self._root = self._open(name, "istek", attributes, start_s=0.0)  # İzle aynı anda

    def _open(
        self, name: str, kind: SpanKind, attributes: dict[str, Any], start_s: float | None = None
    ) -> Span:
        span = Span(
            span_id=len(self.trace.spans),
            parent_id=self._stack[-1].span_id if self._stack else None,
            name=name,
            kind=kind,
            start_s=self._clock() - self._start if start_s is None else start_s,
            attributes=dict(attributes),
        )
        self.trace.spans.append(span)
        self._stack.append(span)
        return span

    def _close(self, span: Span, error: BaseException | None) -> None:
        span.duration_s = self._clock() - self._start - span.start_s
        if error is not None:
            span.status = "hata"
            span.error = f"{type(error).__name__}: {error}"
        self._stack.pop()

    @contextmanager
    def span(self, name: str, *, kind: SpanKind, **attributes: Any) -> Iterator[Span]:
        """Bir adımı ölçer. Adımda hata olursa aralık "hata" olarak işaretlenir, hata sürer."""
        span = self._open(name, kind, attributes)
        try:
            yield span
        except BaseException as exc:
            self._close(span, exc)
            raise
        self._close(span, None)

    def set(self, **attributes: Any) -> None:
        """Kök aralığa (tüm isteğe) bilgi ekler, örn. stop_reason."""
        self._root.set(**attributes)

    def __enter__(self) -> "Tracer":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._close(self._root, exc)
        self.save()  # Hata olsa bile kaydet: en çok hatalı istekleri incelemek isteriz

    def save(self) -> Path:
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / f"{self.trace.started_at:%Y-%m-%d}.jsonl"
        with path.open("a", encoding="utf-8") as f:  # Her iz bir satır; dosya gün gün büyür
            f.write(self.trace.model_dump_json() + "\n")
        return path

    def wrap_client(self, client: LLMClient) -> "TracedClient":
        return TracedClient(client, self)

    def wrap_embedder(self, embedder: Embedder) -> "TracedEmbedder":
        return TracedEmbedder(embedder, self)


class TracedClient:
    """LLM istemcisini sarar: her complete çağrısını bir "llm" aralığı olarak kaydeder."""

    def __init__(self, client: LLMClient, tracer: Tracer):
        self._client = client
        self._tracer = tracer
        self.provider = client.provider
        self.model = client.model

    def _record(self, span: Span, response: LLMResponse) -> None:
        span.set(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cost_usd=response.cost_usd,
            tool_calls=[c.name for c in response.tool_calls],
            answer_chars=len(response.text),
        )

    def complete(
        self,
        messages: list[Message],
        *,
        system: str | None = None,
        tools: list[Tool] | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        with self._tracer.span(self.model, kind="llm", messages=len(messages)) as span:
            response = self._client.complete(
                messages, system=system, tools=tools, max_tokens=max_tokens
            )
            self._record(span, response)
        return response

    def complete_json(
        self,
        messages: list[Message],
        schema: type[BaseModel],
        *,
        system: str | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        with self._tracer.span(self.model, kind="llm", schema=schema.__name__) as span:
            response = self._client.complete_json(
                messages, schema, system=system, max_tokens=max_tokens
            )
            self._record(span, response)
        return response

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)  # stream gibi ölçmediğimiz her şey asıl istemciye


class TracedEmbedder:
    """Embedder'ı sarar: her embed çağrısını bir "embedding" aralığı olarak kaydeder."""

    def __init__(self, embedder: Embedder, tracer: Tracer):
        self._embedder = embedder
        self._tracer = tracer
        self.model = embedder.model

    def embed(self, texts: list[str]) -> EmbeddingResult:
        # Agent tek sorguyla arar; sorgunun kendisi izde en faydalı bilgi
        preview = texts[0][:200] if len(texts) == 1 else f"{len(texts)} metin"
        with self._tracer.span(self.model, kind="embedding", text=preview) as span:
            result = self._embedder.embed(texts)
            span.set(input_tokens=result.input_tokens, cost_usd=result.cost_usd)
        return result


def load_traces(folder: Path = TRACES_DIR) -> list[Trace]:
    """Tüm izleri eskiden yeniye okur. Okunamayan satırları atlar."""
    traces = []
    for path in sorted(folder.glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                traces.append(Trace.model_validate_json(line))
            except ValidationError:
                continue
    return sorted(traces, key=lambda t: t.started_at)


def format_trace(trace: Trace) -> str:
    """İzi, iç içe aralıkları girintili bir döküm olarak metne çevirir."""
    lines = [
        f"İz {trace.trace_id} · {trace.name} · {trace.status} · {trace.duration_s:.2f} sn · "
        f"{trace.llm_calls} model çağrısı · ${trace.cost_usd:.6f}"
    ]
    depth = {None: -1}
    for span in trace.spans:
        depth[span.span_id] = depth[span.parent_id] + 1
        end = span.start_s + span.duration_s
        info = " ".join(f"{k}={v}" for k, v in span.attributes.items() if v not in ([], ""))
        error = f"  ✗ {span.error}" if span.error else ""
        lines.append(
            f"{'  ' * depth[span.span_id]}[{span.start_s:6.2f} → {end:6.2f} sn] "
            f"{span.kind:<9} {span.name:<18} {info}{error}"
        )
    return "\n".join(lines)


def main() -> int:
    traces = load_traces()
    if not traces:
        print(f"{TRACES_DIR} klasöründe iz yok. Önce Sohbet sayfasında bir soru sor.")
        return 1
    print(f"{len(traces)} iz kayıtlı. Sonuncusu:\n")
    print(format_trace(traces[-1]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
