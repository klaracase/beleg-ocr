---
license: apache-2.0
language:
  - de
  - en
pipeline_tag: image-text-to-text
base_model: lightonai/LightOnOCR-3-0.8B
tags:
  - ocr
  - document-ocr
  - accounting
  - german
  - gguf
  - vision-language
  - llama-cpp
---

# klaracase Beleg OCR 0.8B

**[Browser Demo](https://demo.klaracase.de/ocr)** | **[Try It Out](#try-it-out)** | **[Model Files](#model-files)** | **[Benchmarks](#benchmarks)** | **[JSON Schema](schema.py)** | **[Commercial OEM SDK](#production-and-commercial-oem)** | **[License](LICENSE)**

A **711 MiB**, 100% offline, **Apache-2.0** vision-language model for German and international accounting documents. It turns smartphone photos and scans directly into schema-valid accounting JSON or clean Markdown on an **everyday laptop, modern smartphone, or GPU-free server** (~1.5 GB RAM, zero cloud calls).

- **German and EU accounting focus:** *Eingangsrechnungen*, *Kassenbons* and *Bewirtungsbelege* (including handwritten tips), *Kontoauszüge* with `S`/`H` debit-credit markers, *Lohnabrechnungen*, and automatic abstention (`doc_type: "other"`) on non-booking documents.
- **Strong offline OCR accuracy:** `86.7%` (`52/60`) booking-ready JSON on the held-out split (60 invoices, `de_02900` to `de_03022`, 0 overlapping documents) of [`keyvan-ai/belegbench`](https://huggingface.co/datasets/keyvan-ai/belegbench) (Apache-2.0, vs. `66.7%` steelmanned `PaddleOCR-VL-1.8` on L4 BF16 and `68.3%` Mistral OCR via OpenRouter API, Dec 2026; the cloud LLM Gemini 3.1 Flash Lite reaches `96.7%`) and `61.7%` JSON / `55.0%` Markdown on severely degraded simulated phone photos from our own synthetic test (`1.85x` JSON / `1.65x` MD vs. steelmanned `PaddleOCR-VL-1.8`, `2.1x` LightOnOCR-3, `4.1x` Mistral OCR).
- **Compact GGUF footprint:** `711 MiB` total on disk (`515 MiB` `Q4_K_M` weights + `196 MiB` vision projector), small enough for a regular notebook, phone, or Raspberry Pi with no GPU required.
- **Permissive open weights:** Standalone commercial use permitted under **Apache-2.0**. A commercial OEM runtime (`klaracase Beleg OCR SDK`) is described at the bottom for vendors embedding a native C-ABI / WASM engine with verified accounting checks.

<div align="center">
  <img src="assets/benchmark-overview.png" alt="klaracase Beleg OCR 0.8B benchmark overview on BelegBench-DE-60 and simulated phone photos" width="100%" />
</div>

## Try It Out

No GPU and no cloud API key required. Pick whichever local runtime fits your workflow:

### Option 0: Try It Directly in Your Browser (Zero Install, 100% Local)

Open **[demo.klaracase.de/ocr](https://demo.klaracase.de/ocr)** ([English](https://demo.klaracase.de/en/ocr)) to run `klaracase/beleg-ocr-0.8b` (`711 MiB` GGUF) completely offline inside your browser via WebAssembly and local OPFS storage (zero uploads, installable MIT-licensed PWA). Browser WebAssembly is a sandboxed preview (expect ~30 seconds to a few minutes per page depending on device); the native `llama.cpp` runtimes below are faster: in our benchmark runs on an AMD Ryzen 9 7940HS with integrated graphics, one invoice page took about 11 seconds on average. CPU-only test runs of one page took about 30 to 35 seconds.

### Option 1: Desktop App with No Terminal ([LM Studio](https://lmstudio.ai/))

1. Open **LM Studio** (macOS, Windows, or Linux) and search for `klaracase/beleg-ocr-0.8b`.
2. Download the **`Q4_K_M`** quant (LM Studio automatically downloads the matching `mmproj` vision projector alongside it).
3. Load the model, set **Temperature** to `0`, drag-and-drop any invoice or receipt photo into the chat, and paste [prompt.txt](prompt.txt) for structured JSON (or the Markdown prompt below).

### Option 2: One-Command Local Browser UI (`llama-server`)

If you have [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`brew install llama.cpp` on macOS, or prebuilt binaries from GitHub releases), one command downloads both the `Q4_K_M` weights and the `mmproj` vision projector automatically and starts a local drag-and-drop web UI at **`http://localhost:8080`** (plus an OpenAI-compatible `/v1/chat/completions` API):

```bash
llama-server -hf klaracase/beleg-ocr-0.8b:Q4_K_M --port 8080 --reasoning-budget 0
```

### Option 3: Ollama, CLI & Python SDK

<details>
<summary><strong>Ollama</strong> (via local <code>Modelfile</code>)</summary>

Download both GGUF files first (Ollama's `hf.co` shorthand does not auto-pull separate `mmproj` vision projectors yet):

```bash
hf download klaracase/beleg-ocr-0.8b \
  klaracase-beleg-ocr-0.8b-Q4_K_M.gguf \
  mmproj-klaracase-beleg-ocr-0.8b-F16.gguf \
  prompt.txt --local-dir .
```

Create a `Modelfile` in the same folder:

```dockerfile
FROM ./klaracase-beleg-ocr-0.8b-Q4_K_M.gguf
FROM ./mmproj-klaracase-beleg-ocr-0.8b-F16.gguf
PARAMETER temperature 0
```

Build and run:

```bash
ollama create beleg-ocr -f Modelfile
ollama run beleg-ocr "$(cat prompt.txt) ./invoice.png"
```

</details>

<details>
<summary><strong>CLI</strong> (<code>llama-mtmd-cli</code>) and <strong>Python</strong> (OpenAI SDK against local <code>llama-server</code>)</summary>

Download weights and prompt:

```bash
hf download klaracase/beleg-ocr-0.8b \
  klaracase-beleg-ocr-0.8b-Q4_K_M.gguf \
  mmproj-klaracase-beleg-ocr-0.8b-F16.gguf \
  prompt.txt SHA256SUMS.txt \
  --local-dir .
```

Run a single image from the command line:

```bash
llama-mtmd-cli \
  -m klaracase-beleg-ocr-0.8b-Q4_K_M.gguf \
  --mmproj mmproj-klaracase-beleg-ocr-0.8b-F16.gguf \
  --image invoice.png \
  --temp 0 \
  -p "$(cat prompt.txt)"
```

Or call your local `llama-server` from Python:

```python
import base64
from pathlib import Path
from openai import OpenAI

img_b64 = base64.b64encode(Path("invoice.png").read_bytes()).decode("utf-8")
prompt = Path("prompt.txt").read_text(encoding="utf-8")

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
resp = client.chat.completions.create(
    model="beleg-ocr-0.8b",
    temperature=0.0,
    extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    messages=[
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64}"}},
                {"type": "text", "text": prompt},
            ],
        }
    ],
)
print(resp.choices[0].message.content)
```

</details>

### Paperless-ngx Integration

Run `klaracase/beleg-ocr-0.8b` 100% offline inside your self-hosted **Paperless-ngx** stack (full data sovereignty, zero cloud uploads, CPU-only, `0.00 EUR/page`) using the dedicated MIT repository **[`klaracase/paperless-beleg-ocr`](https://github.com/klaracase/paperless-beleg-ocr)** and multi-arch GHCR container **`ghcr.io/klaracase/paperless-beleg-ocr`** (`linux/amd64`, `linux/arm64`):

- **Zero-clone install:** Drop [`docker-compose.override.yml`](https://github.com/klaracase/paperless-beleg-ocr/blob/main/docker-compose.override.yml) next to your Paperless-ngx Compose file, set `PAPERLESS_TOKEN`, and run `docker compose up -d`. The init container populates the stdlib-only hook volume automatically (zero `git clone`, zero `pip install` inside Paperless), and the same image doubles as a `--backfill` CLI.
- Auto-extracts German invoices, Sparkasse `S`/`H` bank statements, hospitality receipts (*Bewirtungsbelege*), and DATEV payroll slips into native Paperless dates, correspondents, document types, monetary/string custom fields (`Bruttobetrag`, `Nettobetrag`, `MwSt-Betrag`, `Rechnungsnummer`, `IBAN`, `USt-IdNr.`), tags (`beleg-ocr:verified` / `beleg-ocr:check`), and structured notes (idempotent, non-destructive by default, plus `--dry-run` backfill and a 2-minute `docker-compose.demo.yml` sandbox).

### Prompt Modes

- **Structured Accounting JSON:** Pass [prompt.txt](prompt.txt) to extract one strict JSON object matching [schema.py](schema.py) (`rechnung`, `kontoauszug`, `kassenbon`, `lohnabrechnung`, or `other`), with exact integer minor currency units (`*_cents`), normalized `DD.MM.YYYY` dates, and uppercase IBANs.
- **Clean Markdown OCR:** Pass the verbatim transcription prompt:
  ```text
  Transcribe this German document verbatim into clean Markdown. Preserve every number, German currency format (e.g. 1.234,56), debit/credit sign (-, +, S, H), date, IBAN, tax ID, and Markdown table row accurately. Output Markdown only with no extra explanation or code fences.
  ```

## Example Output (Hospitality Receipt to Accounting JSON)

```json
{
  "doc_type": "kassenbon",
  "merchant_name": "Gasthof Zum Goldenen Anker",
  "date": "14.11.2026",
  "receipt_number": "BON-2026-4418",
  "vat_breakdown": [
    { "rate_pct": 7, "net_cents": 4206, "vat_cents": 294, "gross_cents": 4500 },
    { "rate_pct": 19, "net_cents": 1597, "vat_cents": 303, "gross_cents": 1900 }
  ],
  "total_gross_cents": 6400,
  "is_bewirtungsbeleg": true,
  "tip_cents": 600,
  "total_with_tip_cents": 7000,
  "currency": "EUR"
}
```

<details>
<summary>Supported document schemas in <code>schema.py</code></summary>

- `rechnung`: invoice number, issue date, service period, vendor and customer fields, `vendor_ust_id`, `vendor_steuernummer`, `vendor_iban`, `reverse_charge`, `skonto_note`, `line_items`, `vat_breakdown`, `total_net_cents`, `total_vat_cents`, `total_gross_cents`, `currency`.
- `kontoauszug`: bank name, account holder, IBAN/BIC, statement number, period, opening/closing balance cents, signed `transactions` (negative for debits / `S`).
- `kassenbon`: merchant, tax ID, meal date/time, TSE serial, `items`, `vat_breakdown`, `total_gross_cents`, `is_bewirtungsbeleg`, `tip_cents`, `total_with_tip_cents`, occasion and attendees.
- `lohnabrechnung`: employer/employee fields, payroll month, tax class, `earnings`, tax and social deduction totals, `net_payout_cents`.
- `other`: `document_category`, `title`, `issuer_name`, `date`, `summary` (abstains instead of fabricating invoice totals).

</details>

## Model Files

Both a language model GGUF and `mmproj-klaracase-beleg-ocr-0.8b-F16.gguf` are required in the same folder. Both quantizations keep sensitive Gated DeltaNet recurrent layers in F16 to preserve digit and total-amount precision.

| File | Quant / Role | File Size | Total w/ mmproj | Recommended For |
| :--- | :--- | ---: | ---: | :--- |
| `klaracase-beleg-ocr-0.8b-Q4_K_M.gguf` | Q4_K_M (DeltaNet F16) | 515 MiB | **711 MiB** | **Default** for laptops, smartphones, and GPU-free servers (all benchmarks below) |
| `klaracase-beleg-ocr-0.8b-Q8_0.gguf` | Q8_0 (DeltaNet F16) | 781 MiB | 977 MiB | Maximum weight precision when RAM is abundant |
| `mmproj-klaracase-beleg-ocr-0.8b-F16.gguf` | Vision projector (F16) | 196 MiB | Required | Required alongside either `Q4_K_M` or `Q8_0` |

<details>
<summary>Verify SHA-256 checksums</summary>

```bash
sha256sum --ignore-missing -c SHA256SUMS.txt
```

</details>

## Benchmarks

Every `klaracase` result below was measured locally on an AMD Ryzen 9 7940HS, using its integrated graphics (llama.cpp with Vulkan), with the **711 MiB total `Q4_K_M` bundle** (`515 MiB` weights + `196 MiB` vision projector, ~1.5 GB RAM) at `temperature=0.0` (`0.00 EUR/page`, zero cloud calls) with the same deterministic accounting scorer used for cloud baselines. The model also runs on a CPU without any GPU; that is slower, and single characters can differ from the results below.

- **External public benchmark + open German accounting stress suites:** Table 1 uses the held-out test split (60 invoices, `de_02900` to `de_03022`, 0 overlapping documents with training) of [`keyvan-ai/belegbench`](https://huggingface.co/datasets/keyvan-ai/belegbench) (Apache-2.0; training used disjoint `DE rows 0–549` and `AT rows 0–99`). Tables 2 and 3 use our own synthetic test documents and evaluate German accounting edge cases absent from general invoice benchmarks (Sparkasse `S`/`H` debit-credit bank statements, handwritten hospitality tips, DATEV payroll slips).
- **Reproduce these numbers:** Deterministic scorers and the exact `BelegBench-DE-60` row-index manifest are included under Apache-2.0 in **[`benchmarks/`](benchmarks/README.md)**.
- **Baseline version note:** `Mistral OCR` is a general-purpose cloud OCR baseline recorded on Dec 2026 via OpenRouter's hosted `file-parser` plugin (`engine: "mistral-ocr"`, `$2.00 / 1,000 pages`; OpenRouter routes to Mistral's live OCR engine without returning a pinned checkpoint ID in responses). `Gemini 3.1 Flash Lite` is a general-purpose cloud model (`google/gemini-3.1-flash-lite`), recorded in Dec 2026 via the OpenRouter API on the same documents with the same scorer. `PaddleOCR-VL-1.8` (`PaddlePaddle/PaddleOCR-VL-1.8` `0.9B` @ `7ce6ff8e4a` + `PP-DocLayoutV4` @ `d77d298618`, Apache-2.0, `1.97 GiB` BF16) was evaluated on an NVIDIA L4 GPU (`vllm 0.19.0` + `paddleocr 3.8.0`). Because `paddlex 3.8.0` defaults to `markdown_ignore_labels: [header, header_image, footer, footer_image]` (silently stripping German § 14 UStG invoice footers such as IBAN and USt-IdNr., dropping out-of-the-box scores to `26.7%` / `11.7%` / `21.7%`), all headline rows below report the **steelmanned** 2-stage setup (`markdown_ignore_labels=[]`, `use_layout_deform=True`, seal + image-block OCR enabled).

### 1. Held-Out `BelegBench-DE-60` (`keyvan-ai/belegbench`, Apache-2.0)

Disjoint held-out test split (`de_02900` to `de_03022`, 0 overlapping documents with training: 30 clean + 30 degraded German invoices):

| Model | Runtime | Booking-Ready | Clean / Degraded | Exact Total |
| :--- | :--- | ---: | ---: | ---: |
| **`klaracase/beleg-ocr-0.8b` (JSON)** | **Local · 711 MiB** | 86.7% | 93.3% / 80.0% | 96.7% |
| `Gemini 3.1 Flash Lite` *(OpenRouter API, 12/2026, JSON)* | Cloud LLM API | **96.7%** | **100.0% / 93.3%** | **98.3%** |
| **`klaracase/beleg-ocr-0.8b` (MD)** | **Local · 711 MiB** | 70.0% | 76.7% / 63.3% | **100.0%** |
| `Gemini 3.1 Flash Lite` *(OpenRouter API, 12/2026, MD)* | Cloud LLM API | **81.7%** | **83.3% / 80.0%** | **100.0%** |
| `LightOnOCR-3-0.8B` (base, MD) | Local / GPU | 75.0% | 80.0% / 70.0% | **100.0%** |
| `Mistral OCR` *(OpenRouter API, 12/2026, MD)* | Cloud OCR API | 68.3% | 76.7% / 60.0% | **100.0%** |
| `PaddleOCR-VL-1.8` *(steelmanned 2-stage, MD)* | L4 GPU · BF16 `1.97 GiB` | 66.7% | 80.0% / 53.3% | 88.3% |
| `PaddleOCR PP-OCRv4` (MD) | CPU · ONNX | 33.3% | 36.7% / 30.0% | 95.0% |

Bold marks the best result per output mode. On these invoices, Gemini 3.1 Flash Lite in the cloud is more accurate than this model, and the base model transcribes plain Markdown slightly better than our fine-tune (`75.0%` vs. `70.0%`). What the fine-tuning adds is finished accounting fields as strict JSON (`86.7%` vs. `0.0%` JSON for `PaddleOCR-VL-1.8` on BelegBench-DE-60, and `p = 0.0018` exact McNemar vs. steelmanned `PaddleOCR-VL-1.8` MD; see Table 2 where `LightOnOCR-3-0.8B` base also scores `0.0%` in JSON mode on `v1-hard`. On BelegBench-DE-60, 1-stage `PaddleOCR-VL-1.8` `"OCR:"` scores `68.3%` with `88.3%` exact total, while out-of-the-box 2-stage with default header/footer stripping scores `26.7%`).

### 2. Simulated Phone Photos (60 Severely Degraded Documents, Our Own Synthetic Test)

Glare, shadows, coffee stains, folds, stamps, and handwritten hospitality tips across invoices, receipts, bank statements, and payroll slips:

| Model | Runtime | JSON Ready | MD Ready | Critical Facts |
| :--- | :--- | ---: | ---: | ---: |
| **`klaracase/beleg-ocr-0.8b` (Q4)** | **Local · 711 MiB** | **61.7%** | 55.0% | **93.9%** |
| `Gemini 3.1 Flash Lite` *(OpenRouter API, 12/2026)* | Cloud LLM API | 45.0% | **60.0%** | 93.5% |
| `PaddleOCR-VL-1.8` *(steelmanned 2-stage)* | L4 GPU · BF16 `1.97 GiB` | 0.0% | 33.3% | 88.6% |
| `LightOnOCR-3-0.8B` (base) | GPU · BF16 | 0.0% | 26.7% | 86.6% |
| `Qwen3.5-2B` (base) | GPU · BF16 | 1.7% | 23.3% | 84.1% |
| `Mistral OCR` *(OpenRouter API, 12/2026)* | Cloud OCR API | N/A | 13.3% | 66.5% |
| `PaddleOCR PP-OCRv4` | CPU · ONNX | N/A | 0.0% | 71.2% |

With 60 documents, the JSON lead over Gemini 3.1 Flash Lite (37 vs. 27 booking-ready) is not statistically significant (exact McNemar `p = 0.064`). Against steelmanned `PaddleOCR-VL-1.8` on L4 BF16, `klaracase/beleg-ocr-0.8b` wins significantly in both JSON (`61.7%` vs. `33.3%`, exact McNemar `p = 0.0015`) and Markdown (`55.0%` vs. `33.3%`, `p = 0.0146`); out-of-the-box `PaddleOCR-VL-1.8` scores `11.7%` with `use_layout_deform=True` (`8.3%` without) and `1.7%` in 1-stage `"OCR:"` mode.

<details>
<summary>Full metric breakdown: Simulated Phone Photos (strict JSON &amp; Markdown) + Standard Scans (60 docs)</summary>

**Simulated Phone Photos, Strict Accounting JSON (60 documents):**

| Model | Ready | Schema | Reconciled | Exact Total | Bank `S`/`H` | Payroll |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`klaracase/beleg-ocr-0.8b` (Q4)** | **61.7%** | **100.0%** | **76.7%** | **91.7%** | **60.0%** | **66.7%** |
| `Gemini 3.1 Flash Lite` *(OpenRouter API, 12/2026)* | 45.0% | **100.0%** | 61.7% | 86.7% | 13.3% | 6.7% |
| `Qwen3.5-2B` (base) | 1.7% | 31.7% | 1.7% | 11.7% | 0.0% | 0.0% |
| `LightOnOCR-3-0.8B` (base) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| `PaddleOCR-VL-1.8` *(1-stage `prompt.txt`, L4 BF16)* | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

**Simulated Phone Photos, Clean Markdown (60 documents):**

| Model | Ready | Critical Facts | Bank `S`/`H` Signs | Table Rows |
| :--- | ---: | ---: | ---: | ---: |
| **`klaracase/beleg-ocr-0.8b` (Q4)** | 55.0% | **93.9%** | 95.5% | 95.2% |
| `Gemini 3.1 Flash Lite` *(OpenRouter API, 12/2026)* | **60.0%** | 93.5% | **96.6%** | **97.5%** |
| `PaddleOCR-VL-1.8` *(steelmanned 2-stage, L4 BF16)* | 33.3% | 88.6% | 86.3% | 87.6% |
| `LightOnOCR-3-0.8B` (base) | 26.7% | 86.6% | 95.4% | 90.0% |
| `Qwen3.5-2B` (base) | 23.3% | 84.1% | 92.4% | 86.9% |
| `Mistral OCR` *(OpenRouter API, 12/2026)* | 13.3% | 66.5% | 57.0% | 72.1% |
| `PaddleOCR PP-OCRv4` | 0.0% | 71.2% | 68.4% | 27.8% |

**Standard Scans and Simulated Phone Photos (60 documents):**

| Model | Mode | Booking-Ready | Critical Facts | Exact Totals / `S`/`H` |
| :--- | :--- | ---: | ---: | ---: |
| **`klaracase/beleg-ocr-0.8b` (Q4)** | **MD · Local** | **100.0% (60/60)** | **100.0%** | **100.0%** |
| **`klaracase/beleg-ocr-0.8b` (Q4)** | **JSON · Local** | **98.3% (59/60)** | **100.0%** | **100.0%** |
| `LightOnOCR-3-0.8B` (base) | MD · GPU BF16 | 98.3% (59/60) | 99.8% | 100.0% |
| `LightOnOCR-3-4B` (base) | MD · GPU BF16 | 91.7% (55/60) | 98.4% | 99.3% |
| `Qwen3.5-2B` (base) | MD · GPU BF16 | 85.0% (51/60) | 96.5% | 98.7% |
| `Infinity-Parser2-Flash` | MD · GPU BF16 | 80.0% (48/60) | 98.3% | 97.5% |
| `PaddleOCR-VL-1.8` *(steelmanned 2-stage)* | MD · L4 BF16 | 78.3% (47/60) | 96.8% | 88.8% |
| `Mistral OCR` *(OpenRouter API, 12/2026)* | MD · Cloud API | 75.0% (45/60) | 96.7% | 95.1% |
| `PaddleOCR PP-OCRv4` | MD · CPU | 23.3% (14/60) | 94.6% | 92.1% |

On standard scans, `klaracase/beleg-ocr-0.8b` (MD `100.0%`) beats steelmanned `PaddleOCR-VL-1.8` (`78.3%`, exact McNemar `p = 0.00024`; default out-of-the-box `PaddleOCR-VL-1.8` scores `21.7%` and 1-stage `"OCR:"` scores `16.7%`).

</details>

## Production and Commercial OEM

The Apache-2.0 weights above run standalone for commercial use via LM Studio, `llama.cpp`, or Ollama. For ERP, DMS, scanner, and pre-accounting vendors that embed a zero-server engine directly inside desktop, mobile, server, or browser software, klaracase offers an annual commercial OEM license for **`klaracase Beleg OCR SDK`** (wrapping `klaracase/beleg-ocr-0.8b`):

| Capability | `klaracase/beleg-ocr-0.8b` (Apache-2.0) | `klaracase/beleg-ocr-0.8b` + OEM SDK |
| :--- | :--- | :--- |
| **Execution** | 100% offline on laptop, phone, or server (GGUF) | 100% offline on desktop, mobile, server, or browser (native C-ABI, Rust, WASM) |
| **Output** | Strict accounting JSON and clean Markdown | Verified booking-ready JSON with 3-state confidence flags |
| **Degraded & complex scans** | Strong standalone baseline (`52/60` = `86.7%` BelegBench-DE-60) | Higher verified rate (`56/60` = `93.3%` BelegBench-DE-60, `0` errors across `41` green-routed docs / `68.3%` green share; `50/60` = `83.3%` hard photos) |
| **E-Rechnung & PDFs** | Image OCR only | Sub-2 ms ZUGFeRD / XRechnung screening (8 core EN 16931 rules + XML-vs-PDF consistency check) + born-digital PDF text grounding |
| **Accounting validation** | Bring your own post-processing | Deterministic VAT arithmetic, Mod-97 IBAN, tip, and GoBD / DATEV checks |
| **Packaging & support** | Self-managed weights, community support | Embeddable library without daemons, white-label OEM rights, updates, SLA |

For OEM evaluation libraries (Linux, macOS, Windows C-ABI, Rust, WASM), benchmarks, and licensing details, see the klaracase Beleg OCR OEM page: [https://klaracase.de/en/modelle/beleg-ocr](https://klaracase.de/en/modelle/beleg-ocr) ([Deutsch](https://klaracase.de/modelle/beleg-ocr)).

## Limitations

- **Domain focus:** Tuned primarily for German and EU/DACH accounting layouts (`EUR`, `CHF`, `USD`, `GBP`). Non-Latin scripts and general-purpose natural scene OCR are out of scope.
- **Per-page image input (multi-page PDFs via pipeline):** Like all VLM OCR models, the model processes one rendered page image per call (`>= 150 DPI` recommended via `pypdfium2` or `pdftoppm`). For Markdown OCR, concatenate page outputs; for multi-page accounting JSON (line-item or bank-statement merging and cross-page total reconciliation), merge pages in your pipeline or use the OEM SDK.
- **Not tax or legal advice:** Always reconcile extracted totals against your accounting rules before booking.

## License, Training Data Provenance, and Attribution

- **License:** Model weights, prompt specification, JSON schema, and benchmark scripts in this repository are licensed under **Apache-2.0** ([LICENSE](LICENSE)).
- **Base model:** Fine-tuned from [`lightonai/LightOnOCR-3-0.8B`](https://huggingface.co/lightonai/LightOnOCR-3-0.8B) (Apache-2.0).
- **Training data provenance (100% open-licensed or synthetic; zero customer/private documents; zero third-party frontier-LLM distillation):**
  - klaracase synthetic German accounting generator (invoices, Sparkasse/Volksbank `S`/`H` bank statements, hospitality receipts, DATEV payroll slips, and abstention negatives; owned 100% by SPARQ VENTURES UG).
  - [`keyvan-ai/belegbench`](https://huggingface.co/datasets/keyvan-ai/belegbench) (Apache-2.0; disjoint train slice `DE rows 0–549` and `AT rows 0–99`; held-out evaluation starts at `DE row 2900`).
  - [`sinabis-group/sinabis-1k-synthetic-zugferd-xrechnung`](https://huggingface.co/datasets/sinabis-group/sinabis-1k-synthetic-zugferd-xrechnung) (CC-BY-4.0; synthetic ZUGFeRD/XRechnung PDF/A-3b invoices).
  - [`naver-clova-ix/cord-v2`](https://huggingface.co/datasets/naver-clova-ix/cord-v2) (CC-BY-4.0; train split receipts for real-world camera sensor / paper crumple generalization).
  - Markdown replay rows were generated solely via base-model self-distillation from `lightonai/LightOnOCR-3-0.8B` (Apache-2.0).

## Citation

```bibtex
@misc{klaracase_beleg_ocr_2026,
  title  = {klaracase Beleg OCR 0.8B: Offline Vision-Language OCR for German Accounting Documents},
  author = {klaracase},
  year   = {2026},
  url    = {https://huggingface.co/klaracase/beleg-ocr-0.8b}
}
```
