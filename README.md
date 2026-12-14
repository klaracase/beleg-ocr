# klaracase Beleg OCR 0.8B

**[Quickstart](#quickstart)** | **[Model Files](#model-files)** | **[Benchmarks](#benchmarks)** | **[JSON Schema](schema.py)** | **[Commercial OEM SDK](#production-and-commercial-oem)** | **[License](LICENSE)**

A **711 MiB**, 100% offline, **Apache-2.0** vision-language model for German and international accounting documents. Built on `lightonai/LightOnOCR-3-0.8B` (0.85B hybrid Gated DeltaNet + ViT), it turns smartphone photos and scans directly into schema-valid accounting JSON or clean Markdown on standard CPU with zero cloud calls.

- **German and EU accounting focus:** *Eingangsrechnungen*, *Kassenbons* and *Bewirtungsbelege* (including handwritten tips), *Kontoauszüge* with `S`/`H` debit-credit markers, *Lohnabrechnungen*, and automatic abstention (`doc_type: "other"`) on non-booking documents.
- **Strong offline CPU accuracy:** `86.7%` booking-ready JSON on unseen third-party `BelegBench-DE-60` (zero shared templates) and `61.7%` on severely degraded smartphone photos (`+16.7` points over `Gemini 3.1 Flash Lite` Cloud API).
- **Compact GGUF footprint:** `515 MiB` (`Q4_K_M`) + `196 MiB` (`mmproj-F16`) = `711 MiB` total on disk, with Gated DeltaNet layers preserved in F16 so 4-bit quantization keeps exact digit and amount fidelity.
- **Permissive open weights:** Standalone commercial use permitted under **Apache-2.0**. Commercial OEM runtime (`klaracase Beleg OCR SDK`) is available below for vendors embedding a native C-ABI / WASM engine with verified accounting checks.

<div align="center">
  <img src="assets/benchmark-overview.svg" alt="klaracase Beleg OCR 0.8B benchmark overview on BelegBench-DE-60 and hard smartphone photos" width="100%" />
</div>

## Quickstart

Requires [`llama.cpp`](https://github.com/ggml-org/llama.cpp) (`brew install llama.cpp` on macOS, or prebuilt binaries from GitHub releases).

### 1. Download Weights and Prompt

```bash
hf download klaracase/beleg-ocr-0.8b \
  klaracase-beleg-ocr-0.8b-Q4_K_M.gguf \
  mmproj-klaracase-beleg-ocr-0.8b-F16.gguf \
  prompt.txt SHA256SUMS.txt \
  --local-dir .
```

### 2. Run Locally via CLI (`llama-mtmd-cli`)

```bash
llama-mtmd-cli \
  -m klaracase-beleg-ocr-0.8b-Q4_K_M.gguf \
  --mmproj mmproj-klaracase-beleg-ocr-0.8b-F16.gguf \
  --image invoice.png \
  --temp 0 \
  -p "$(cat prompt.txt)"
```

### 3. Local OpenAI-Compatible Server (`llama-server`)

```bash
llama-server \
  -m klaracase-beleg-ocr-0.8b-Q4_K_M.gguf \
  --mmproj mmproj-klaracase-beleg-ocr-0.8b-F16.gguf \
  --port 8080
```

<details>
<summary>Python client snippet (OpenAI SDK against local <code>llama-server</code>)</summary>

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
| `klaracase-beleg-ocr-0.8b-Q4_K_M.gguf` | Q4_K_M (DeltaNet F16) | 515 MiB | **711 MiB** | **Default** for CPU and edge hosts (all benchmarks below) |
| `klaracase-beleg-ocr-0.8b-Q8_0.gguf` | Q8_0 (DeltaNet F16) | 781 MiB | 977 MiB | Maximum weight precision when RAM is abundant |
| `mmproj-klaracase-beleg-ocr-0.8b-F16.gguf` | Vision projector (F16) | 196 MiB | Required | Required alongside either `Q4_K_M` or `Q8_0` |

<details>
<summary>Verify SHA-256 checksums</summary>

```bash
sha256sum --ignore-missing -c SHA256SUMS.txt
```

</details>

## Benchmarks

Every `klaracase` result below was measured locally on standard CPU using the **515 MiB `Q4_K_M` GGUF** at `temperature=0.0` (`0.00 EUR/page`, zero cloud calls) with the same deterministic accounting scorer used for cloud baselines.

### 1. Unseen Third-Party `BelegBench-DE-60` (`keyvan-ai/belegbench`)

Zero shared templates or renderers with our training corpus (30 clean + 30 degraded German invoices):

| Model | Runtime | Booking-Ready | Clean / Degraded | Exact Total |
| :--- | :--- | ---: | ---: | ---: |
| **Open-Weight Models (Standalone)** | | | | |
| **`klaracase/beleg-ocr-0.8b` (JSON)** | **CPU · 515 MiB** | **86.7%** | **93.3% / 80.0%** | **96.7%** |
| **`klaracase/beleg-ocr-0.8b` (MD)** | **CPU · 515 MiB** | **70.0%** | 76.7% / **63.3%** | **100.0%** |
| `PaddleOCR PP-OCRv4` (MD) | CPU · ONNX | 33.3% | 36.7% / 30.0% | 95.0% |
| **Commercial Systems & Cloud APIs** | | | | |
| **`klaracase/beleg-ocr-0.8b` + OEM SDK** | **OEM CPU · 515 MiB** | **93.3%** | **100.0% / 86.7%** | **98.3%** |
| `Mistral OCR` (MD) | Cloud OCR API | 68.3% | 76.7% / 60.0% | **100.0%** |
| `Gemini 3.1 Flash Lite`* (JSON) | Cloud LLM API | 96.7% | 100.0% / 93.3% | 98.3% |

### 2. Hard Smartphone Photos (60 Severely Degraded Documents)

Glare, shadows, coffee stains, folds, stamps, and handwritten hospitality tips across invoices, receipts, bank statements, and payroll slips:

| Model | Runtime | JSON Ready | MD Ready | Critical Facts |
| :--- | :--- | ---: | ---: | ---: |
| **Open-Weight Models (Standalone)** | | | | |
| **`klaracase/beleg-ocr-0.8b` (Q4)** | **CPU · 515 MiB** | **61.7%** | **55.0%** | **93.9%** |
| `LightOnOCR-3-0.8B` (base) | Local | 0.0% | 26.7% | 86.6% |
| `Qwen3.5-2B` (base) | Local | 1.7% | 23.3% | 84.1% |
| `PaddleOCR PP-OCRv4` | CPU · ONNX | N/A | 0.0% | 71.2% |
| **Commercial Systems & Cloud APIs** | | | | |
| **`klaracase/beleg-ocr-0.8b` + OEM SDK** | **OEM CPU · 515 MiB** | **83.3%** | N/A | **96.0%** |
| `Mistral OCR` | Cloud OCR API | N/A | 13.3% | 66.5% |
| `Gemini 3.1 Flash Lite`* | Cloud LLM API | 45.0% | 60.0% | 93.5% |

<details>
<summary>Full metric breakdown: Hard Smartphone Photos (strict JSON &amp; Markdown) + Standard Scans (60 docs)</summary>

**Hard Smartphone Photos, Strict Accounting JSON (60 documents):**

| Model | Ready | Schema | Reconciled | Exact Total | Bank `S`/`H` | Payroll |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`klaracase/beleg-ocr-0.8b` + OEM SDK** | **83.3%** | **100.0%** | **91.7%** | **95.0%** | **86.7%** | **86.7%** |
| **`klaracase/beleg-ocr-0.8b` (Q4)** | **61.7%** | **100.0%** | **76.7%** | **91.7%** | **60.0%** | **66.7%** |
| `Gemini 3.1 Flash Lite`* | 45.0% | 100.0% | 61.7% | 86.7% | 13.3% | 6.7% |
| `Qwen3.5-2B` (base) | 1.7% | 31.7% | 1.7% | 11.7% | 0.0% | 0.0% |
| `LightOnOCR-3-0.8B` (base) | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

**Hard Smartphone Photos, Clean Markdown (60 documents):**

| Model | Ready | Critical Facts | Bank `S`/`H` Signs | Table Rows |
| :--- | ---: | ---: | ---: | ---: |
| **`klaracase/beleg-ocr-0.8b` (Q4)** | **55.0%** | **93.9%** | **95.5%** | **95.2%** |
| `LightOnOCR-3-0.8B` (base) | 26.7% | 86.6% | 95.4% | 90.0% |
| `Qwen3.5-2B` (base) | 23.3% | 84.1% | 92.4% | 86.9% |
| `Mistral OCR` (Cloud API) | 13.3% | 66.5% | 57.0% | 72.1% |
| `PaddleOCR PP-OCRv4` | 0.0% | 71.2% | 68.4% | 27.8% |
| `Gemini 3.1 Flash Lite`* (Cloud API) | 60.0% | 93.5% | 96.6% | 97.5% |

**Standard Scans and Phone Photos (60 documents):**

| Model | Mode | Booking-Ready | Critical Facts | Exact Totals / `S`/`H` |
| :--- | :--- | ---: | ---: | ---: |
| **`klaracase/beleg-ocr-0.8b` (Q4)** | **MD · CPU** | **100.0% (60/60)** | **100.0%** | **100.0%** |
| **`klaracase/beleg-ocr-0.8b` (Q4)** | **JSON · CPU** | **98.3% (59/60)** | **100.0%** | **100.0%** |
| `LightOnOCR-3-0.8B` (base) | MD · Local | 98.3% (59/60) | 99.8% | 100.0% |
| `LightOnOCR-3-4B` (base) | MD · Local | 91.7% (55/60) | 98.4% | 99.3% |
| `Qwen3.5-2B` (base) | MD · Local | 85.0% (51/60) | 96.5% | 98.7% |
| `Infinity-Parser2-Flash` | MD · Local | 80.0% (48/60) | 98.3% | 97.5% |
| `Mistral OCR` | MD · Cloud API | 75.0% (45/60) | 96.7% | 95.1% |
| `PaddleOCR PP-OCRv4` | MD · CPU | 23.3% (14/60) | 94.6% | 92.1% |
| `Gemini 3.1 Flash Lite`* | MD · Cloud API | 100.0% (60/60) | 100.0% | 100.0% |

</details>

*\*Cloud frontier LLM reference (`Gemini 3.1 Flash Lite`, paid cloud inference). `klaracase/beleg-ocr-0.8b` + OEM SDK (`klaracase Beleg OCR SDK`) runs the same 515 MiB open-weight model inside our commercially licensed offline runtime (C-ABI, Rust, WASM) with verified extraction, field-level confidence flags, and deterministic GoBD / DATEV / EN 16931 accounting validation.*

## Production and Commercial OEM

The Apache-2.0 weights above run standalone for commercial use via `llama.cpp`. For ERP, DMS, scanner, and pre-accounting vendors that embed a zero-server engine directly inside desktop, mobile, server, or browser software, klaracase offers an annual commercial OEM license for **`klaracase Beleg OCR SDK`** (wrapping `klaracase/beleg-ocr-0.8b`):

| Capability | `klaracase/beleg-ocr-0.8b` (Apache-2.0) | `klaracase/beleg-ocr-0.8b` + OEM SDK |
| :--- | :--- | :--- |
| **Execution** | 100% offline CPU (GGUF / `llama.cpp`) | 100% offline CPU or browser (native C-ABI, Rust, WASM) |
| **Output** | Strict accounting JSON and clean Markdown | Verified booking-ready JSON with 3-state confidence flags |
| **Degraded & complex scans** | Strong standalone baseline (`86.7%` BelegBench-DE) | Higher verified booking-ready rate (`93.3%` BelegBench-DE, `83.3%` hard photos) |
| **E-Rechnung & PDFs** | Image OCR only | Sub-2 ms ZUGFeRD / XRechnung EN 16931 engine + born-digital PDF text grounding |
| **Accounting validation** | Bring your own post-processing | Deterministic VAT arithmetic, Mod-97 IBAN, tip, and GoBD / DATEV checks |
| **Packaging & support** | Self-managed weights, community support | Embeddable library without daemons, white-label OEM rights, updates, SLA |

For OEM evaluation libraries (Linux, macOS, Windows C-ABI, Rust, WASM), benchmarks, and licensing details, see the klaracase Beleg OCR OEM page: [https://klaracase.de/en/modelle/beleg-ocr](https://klaracase.de/en/modelle/beleg-ocr) ([Deutsch](https://klaracase.de/modelle/beleg-ocr)).

## Limitations

- **Domain focus:** Tuned primarily for German and EU/DACH accounting layouts (`EUR`, `CHF`, `USD`, `GBP`). Non-Latin scripts and general-purpose natural scene OCR are out of scope.
- **Single-page image input:** Feed one rendered page image per call (`>= 150 DPI` recommended for small thermal receipts and dense bank statements).
- **Not tax or legal advice:** Always reconcile extracted totals against your accounting rules before booking.

## License and Attribution

- **License:** Model weights, prompt specification, and schema files in this repository are licensed under **Apache-2.0** ([LICENSE](LICENSE)).
- **Base model:** Fine-tuned from [`lightonai/LightOnOCR-3-0.8B`](https://huggingface.co/lightonai/LightOnOCR-3-0.8B) (Apache-2.0).

## Citation

```bibtex
@misc{klaracase_beleg_ocr_2026,
  title  = {klaracase Beleg OCR 0.8B: Offline Vision-Language OCR for German Accounting Documents},
  author = {klaracase},
  year   = {2026},
  url    = {https://huggingface.co/klaracase/beleg-ocr-0.8b}
}
```
