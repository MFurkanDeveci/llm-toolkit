# llm-toolkit

[![CI](https://github.com/MFurkanDeveci/llm-toolkit/actions/workflows/ci.yml/badge.svg)](https://github.com/MFurkanDeveci/llm-toolkit/actions/workflows/ci.yml)

Kurgusal bir kitapçının ("Kuzey Kitap") yardım belgeleri üzerinde çalışan bir müşteri destek asistanı. Proje, LLM uygulamasının parçalarını sıfırdan kurup **her kararı ölçerek** vermeyi amaçlıyor: RAG, değerlendirme, agent, insan onayı, MCP ve izleme.

Her adım, bir Streamlit laboratuvarında denenebiliyor; her çalıştırmada süre ve maliyet görünüyor.

## Öne çıkan sonuçlar

Aynı 20 soruluk altın set, aynı ifade kontrolü ve aynı LLM yargıçla ölçüldü (`data/eval/runs/`):

| Kurulum | Kalite (yargıç) | Soru başı cevap maliyeti | Ort. süre |
|---|---|---|---|
| Sabit RAG · Haiku · k=3 | %100 | $0.000096 | 1.08 sn |
| Sabit RAG · Sonnet · k=3 | %100 | $0.002109 (22x) | 1.62 sn |
| Sabit RAG · Haiku · k=1 | %90 | $0.000067 | 1.00 sn |
| Sabit RAG · llama3.2:3b (yerel) · k=3 | %80 | $0 | 0.50 sn |
| Agent · Haiku · k=3 | %100 | $0.000342 (3.6x) | 2.44 sn |

Bu tablodan çıkan kararlar:

- **Büyük model gerekmiyor.** Bu set için Sonnet, Haiku'dan 22 kat pahalı ama kaliteye bir şey katmıyor (tavan etkisi). Ölçüm yapılmasaydı "daha büyük model daha iyidir" varsayımıyla para harcanacaktı.
- **Agent bu set için gereksiz.** Agent arama kararlarını doğru veriyor: soru başına ortalama 1.35 arama, iki konulu sorularda ikişer arama. Ancak kaliteyi artırmıyor; 3.6 kat maliyet ve 2.3 kat süre getiriyor. Agent'ın değeri, tek aramanın yetmediği çok adımlı sorularda ortaya çıkar; bu sette öyle soru yok.
- **k=1 tehlikeli.** Model, kaynağa sadık ama yanlış bir cevap verdi: tek parça, soruyu cevaplamaya yetmiyordu.
- **Küçük yerel model uyduruyor.** llama3.2:3b, cevabı belgelerde olmayan sorularda tahmin yürüttü; kaynağa sadakat oranı %75.
- **Yalnızca ifade kontrolüne güvenilemez.** Agent'ın doğru bir cevabına eklediği dürüst "bu konuda belgede bilgi yok" notu, ifade kontrolünce başarısızlık sayıldı. Ölçümde LLM yargıç bu yüzden ikinci bir görüş olarak kullanılıyor.

Arama kalitesi CI'da da korunuyor: BM25 aramasında recall@3 ≥ 0.95 ve MRR ≥ 0.90 olmalı. 400/80 parçalamayla şu anki değerler 1.00 ve 0.97.

## Neler var

| Katman | Modüller | Ne yapıyor |
|---|---|---|
| Sağlayıcı | `providers/`, `retry.py`, `pricing.py`, `structured.py`, `tools.py` | Claude ve Ollama aynı arayüzün arkasında. Tekrar deneme, maliyet hesabı, yapılandırılmış çıktı ve araç kullanımı burada. |
| RAG | `chunking.py`, `embeddings.py`, `vector_store.py`, `rag.py`, `hybrid.py` | Cümle sınırına göre parçalama, bge-m3 embedding, kosinüs araması, Türkçeye uyarlanmış BM25 ve RRF ile hibrit arama. Cevaplarda `[iade.md #0]` biçiminde kaynak etiketi var; uydurma etiketler yakalanıyor. |
| Değerlendirme | `evalset.py`, `retrieval_eval.py`, `answer_eval.py`, `rerank.py`, `runs.py` | 20 soruluk altın set, recall@k ve MRR, ifade kontrolü ve LLM yargıç, LLM ile yeniden sıralama, deney kaydı, Pareto karşılaştırması. |
| Agent | `agent.py`, `actions.py` | Araç kullanan agent. Korumalar: adım, bütçe ve süre sınırı. Kayan pencereli konuşma hafızası. İnsan onayı olmadan çalışmayan bir iade aracı. |
| Entegrasyon | `mcp_server.py`, `mcp_check.py` | Arama aracı bir MCP sunucusu olarak yayınlanıyor. Yalnızca okuyan araç dışarı açılıyor; işlem yapan araç açılmıyor. |
| Gözlem | `tracing.py` | Her isteğin izi (trace) ve aralıkları (span): süre, token, maliyet ve hata. Kayıtlar `data/traces/` altında. |

## Kurulum

Gerekenler: Python 3.12, [uv](https://docs.astral.sh/uv/) ve [Ollama](https://ollama.com/).

```powershell
git clone https://github.com/MFurkanDeveci/llm-toolkit.git
cd llm-toolkit
uv sync
ollama pull bge-m3          # Embedding modeli (zorunlu)
ollama pull llama3.2:3b     # Yerel LLM (isteğe bağlı)
Copy-Item .env.example .env # Claude kullanmak için ANTHROPIC_API_KEY değerini doldur
```

## Kullanım

**Arayüz:**
```powershell
uv run streamlit run ui/app.py
```
İlk olarak **Arama** sayfasında **İndeksi oluştur**'a bas. Sayfalar:

| Bölüm | Sayfalar |
|---|---|
| RAG | Parçalama · Embedding · Arama · Cevap · Hibrit Arama |
| Değerlendirme | Değerlendirme · Cevap Ölçümü · Reranking · Karşılaştırma |
| Agent | Agent (tek sorunun adım adım izi) · Sohbet (hafıza, onay kartı, iz kimliği) |

**Komut satırı:**
```powershell
uv run llm ask "İade süresi ne kadar?"            # Tek soru
uv run python -m llm_toolkit.evalset              # Soru setini kontrol et
uv run python -m llm_toolkit.actions              # İnsan onaylı iade, terminalde
uv run python -m llm_toolkit.mcp_check "kargo"    # MCP sunucusunu stdio üzerinden dene
uv run python -m llm_toolkit.tracing              # Son isteğin izini göster
```

**MCP sunucusu (örnek: Claude Desktop):** `claude_desktop_config.json` dosyasında `mcpServers` altına şunu ekle:
```json
"kuzey-kitap": {
  "command": "C:\\dev\\llm-toolkit\\.venv\\Scripts\\python.exe",
  "args": ["-m", "llm_toolkit.mcp_server"]
}
```

## Testler ve CI

```powershell
uv run ruff format --check .
uv run ruff check .
uv run pytest -q
```

- **131 test** var. Testler ağa çıkmıyor: sahte LLM istemcisi, anahtar kelime tabanlı sahte embedder ve sahte saat kullanıyorlar.
- Her PR'da GitHub Actions aynı üç kontrolü çalıştırıyor. Arama kalitesi belirlenen eşiğin altına düşerse CI kırmızı oluyor.

## Proje yapısı

```
src/llm_toolkit/     Kütüphane (yukarıdaki tablo)
ui/app.py            Streamlit sayfa listesi
ui/views/            Sayfalar
tests/               Testler (conftest.py: sahte LLM)
data/docs/           Kurgusal yardım belgeleri (iade, kargo, üyelik)
data/eval/           Altın soru seti ve deney kayıtları
```

## Bilinen sınırlar

- Belgeler kurgusal ve küçük (3 belge, 16 parça). Soru seti de kolay; Haiku %100 aldığı için daha güçlü yöntemlerin farkı ölçülemiyor. Bir sonraki adım, çok adımlı ve daha zor sorular eklemek olurdu.
- İzler yerel JSONL dosyalarına yazılıyor ve kullanıcı sorularını maskelenmeden içeriyor. Prompt önbelleği, harcama sınırı, prompt injection savunması, kişisel veri maskeleme, API ve Docker ile yayın planlandı ama yapılmadı.
- İade aracı sahte bir sistemi çağırıyor; gerçek bir sipariş sistemine bağlı değil.