# klaracase Beleg OCR (`klaracase-beleg-ocr-0.8b-v10`)

A sub-750 MB, 100% offline, **Apache-2.0** vision-language model for German and international accounting documents (*Eingangsrechnungen*, *Kassenbons* and *Bewirtungsbelege* with handwritten tips, *Kontoauszüge* with `S`/`H` debit-credit markers, *Lohnabrechnungen*, and non-booking document abstention).

The model builds on `lightonai/LightOnOCR-3-0.8B` (0.85B hybrid Gated DeltaNet + ViT, Apache-2.0). It is available in two quantized GGUF formats with DeltaNet F16 sensitivity preservation: `Q4_K_M-deltanetF16` at 515 MB and `Q8_0-deltanetF16` at 781 MB, each paired with `mmproj-f16` at 196 MB.

## Quickstart (`llama.cpp`)

Verify downloaded model files against [SHA256SUMS.txt](SHA256SUMS.txt), then run locally with `llama-mtmd-cli`:

```bash
sha256sum -c SHA256SUMS.txt

llama-mtmd-cli \
  -m klaracase-beleg-ocr-0.8b-v10-Q4_K_M-deltanetF16.gguf \
  --mmproj klaracase-beleg-ocr-0.8b-v10-mmproj-f16.gguf \
  --image invoice.png \
  --temp 0 \
  -p "$(cat prompt.txt)"
```

See [prompt.txt](prompt.txt) for the structured JSON prompt. See [schema.py](schema.py) for the full schema definition (`doc_type`, `total_gross_cents`, `total_net_cents`, `total_vat_cents`, `vat_breakdown`, `tip_cents`, `total_with_tip_cents`, `vendor_iban`, `currency`, `issue_date`, `line_items`).

## Public Benchmarks (`v10-Q4_K_M-deltanetF16`, Local CPU)

Local CPU tests used the **515 MB `Q4_K_M-deltanetF16` GGUF** at `temperature=0.0`. Tests required zero cloud calls and cost `$0.00` for inference. Output was scored with the same deterministic accounting scorer used for cloud baselines (`Mistral OCR` and `Gemini 3.1 Flash Lite`).

### 1. Frozen `v1-hard`: 60 Brutal Smartphone Photos (Glare, Shadows, Coffee Stains, Stamps)

#### Clean Markdown (Dedicated SOTA OCR Peers vs. Cloud LLM Reference)

| Model | Deployment | Booking-Ready | Critical Facts | Bank `S`/`H` Signs | Table Rows |
|---|---|---:|---:|---:|---:|
| **`klaracase-beleg-ocr-0.8b-v10` (Q4)** | **515 MB Local CPU** | **55.0%** | **93.9%** | **95.5%** | **95.2%** |
| `lightonai/LightOnOCR-3-0.8B` (base) | Local | 26.7% | 86.6% | 95.4% | 90.0% |
| `Qwen/Qwen3.5-2B` (base) | Local | 23.3% | 84.1% | 92.4% | 86.9% |
| `openrouter:mistral-ocr` | Cloud OCR API | 13.3% | 66.5% | 57.0% | 72.1% |
| `PaddleOCR PP-OCRv4` (`RapidOCR`) | Local CPU | 0.0% | 71.2% | 68.4% | 27.8% |
| *Cloud LLM Ref:* `google/gemini-3.1-flash-lite` | Cloud API | 60.0% | 93.5% | 96.6% | 97.5% |

#### Strict Accounting JSON (`v1-hard`)

| Model / Stack | Deployment | Booking-Ready | Schema Valid | Reconciled | Exact Totals | Key Fields | Kontoauszug | Lohn |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`klaracase v10` + Commercial OEM 4-Seat Council** | **515 MB Local CPU (OEM SDK)** | **83.3%** | **100.0%** | **91.7%** | **95.0%** | **96.0%** | **86.7%** | **86.7%** |
| **`klaracase-beleg-ocr-0.8b-v10` (Apache-2.0, 1x Q4)** | **515 MB Local CPU** | **61.7%** | **100.0%** | **76.7%** | **91.7%** | **92.6%** | **60.0%** | **66.7%** |
| *Cloud LLM Ref:* `google/gemini-3.1-flash-lite` | Cloud API | 45.0% | 100.0% | 61.7% | 86.7% | 86.8% | 13.3% | 6.7% |
| `Qwen/Qwen3.5-2B` (base) | Local | 1.7% | 31.7% | 1.7% | 11.7% | 41.2% | 0.0% | 0.0% |
| `lightonai/LightOnOCR-3-0.8B` (base) | Local | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

### 2. Unseen Third-Party `BelegBench-DE-60` (`keyvan-ai/belegbench`, 30 Clean + 30 Degraded)

Zero shared templates or renderers with our synthetic corpus:

| Model / Stack | Mode | Booking-Ready | Clean | Degraded | Critical Facts | Exact Total |
|---|---|---:|---:|---:|---:|---:|
| **`klaracase v10` + Commercial OEM Adaptive Council (2.05x)** | **JSON (515 MB CPU)** | **93.3%** | **100.0%** | **86.7%** | **97.7%** | **98.3%** |
| **`klaracase-beleg-ocr-0.8b-v10` (Apache-2.0, 1x Q4)** | **JSON (515 MB CPU)** | **86.7%** | **93.3%** | **80.0%** | **97.1%** | **96.7%** |
| **`klaracase-beleg-ocr-0.8b-v10` (Apache-2.0, 1x Q4)** | **Markdown (515 MB CPU)** | **70.0%** | 76.7% | **63.3%** | 94.0% | **100.0%** |
| `openrouter:mistral-ocr` | Markdown (Cloud OCR API) | 68.3% | 76.7% | 60.0% | 94.5% | **100.0%** |
| `PaddleOCR PP-OCRv4` (`RapidOCR`) | Markdown (Local CPU) | 33.3% | 36.7% | 30.0% | 85.0% | 95.0% |
| *Cloud LLM Ref:* `google/gemini-3.1-flash-lite` | JSON (Cloud API) | 96.7% | 100.0% | 93.3% | 98.3% | 98.3% |

### 3. Frozen `v1`: 60 Standard Scans and Phone Photos

| Model | Mode | Booking-Ready | Critical Facts / Key Fields | Exact Totals / S-H Signs |
|---|---|---:|---:|---:|
| **`klaracase-beleg-ocr-0.8b-v10` (Q4)** | **Markdown (515 MB CPU)** | **100.0% (60/60)** | **100.0%** | **100.0%** |
| **`klaracase-beleg-ocr-0.8b-v10` (Q4)** | **JSON (515 MB CPU)** | **98.3% (59/60)** | **100.0%** | **100.0%** |
| `lightonai/LightOnOCR-3-0.8B` (base) | Markdown (Local) | 98.3% (59/60) | 99.8% | 100.0% |
| `lightonai/LightOnOCR-3-4B` (base) | Markdown (Local) | 91.7% (55/60) | 98.4% | 99.3% |
| `Qwen/Qwen3.5-2B` (base) | Markdown (Local) | 85.0% (51/60) | 96.5% | 98.7% |
| `infly/Infinity-Parser2-Flash` | Markdown (Local) | 80.0% (48/60) | 98.3% | 97.5% |
| `openrouter:mistral-ocr` | Markdown (Cloud OCR API) | 75.0% (45/60) | 96.7% | 95.1% |
| `PaddleOCR PP-OCRv4` (`RapidOCR`) | Markdown (Local CPU) | 23.3% (14/60) | 94.6% | 92.1% |
| *Cloud LLM Ref:* `google/gemini-3.1-flash-lite` | Markdown (Cloud API) | 100.0% (60/60) | 100.0% | 100.0% |

## Commercial OEM SDK (ERP, DMS, Scanner, and Pre-Accounting Vendors)

The Apache-2.0 weights provide the core 0.85B vision-language extraction model.

For production DACH accounting software that embeds an engine directly without external model servers, klaracase offers an **Annual Commercial OEM License** for `klaracase-beleg-sdk`:

- **Native C-ABI and WASM SDK:** Embeds directly into .NET, Java, C++, Go, Swift, Rust, Python, or browser clients without background daemons.
- **Tier-0 E-Rechnung engine:** Sub-2 ms deterministic parsing and EN 16931 validation for ZUGFeRD / Factur-X CII and XRechnung / PEPPOL UBL 2.1, including hybrid PDF XML-vs-visual cross-checking.
- **Adaptive Multi-Pass Verification Council:** Commercial multi-pass orchestration harness that runs clean documents in 1 pass and escalates uncertain or unreconciled scans locally across 4 passes with accounting-invariant arbitration (`83.3%` booking-ready on `v1-hard`, `93.3%` on `BelegBench-DE-60` with `100.0%` clean and `100.0%` Green-Ampel precision).
- **Deterministic accounting verification and 3-state Ampel:** Born-digital PDF text-layer grounding, Mod-97 IBAN verification, multi-currency handling, and hospitality tip reconciliation.
- **100% local execution with zero cloud inference calls:** Removes per-page cloud OCR API fees and retains accounting documents on the customer's device or server.
- **Ongoing model updates and commercial indemnification.**

Contact klaracase for commercial OEM licensing.

## License

Model weights, prompt specifications, and schema files in this repository are licensed under **Apache-2.0** ([LICENSE](LICENSE)).
