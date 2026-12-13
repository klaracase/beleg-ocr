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

#### Strict Accounting JSON (`v1-hard`)

| Model | Deployment | Booking-Ready | Schema Valid | Reconciled | Exact Totals | Key Fields | Kontoauszug | Lohn |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`klaracase-beleg-ocr-0.8b-v10` (Q4)** | **515 MB Local CPU** | **61.7%** | **100.0%** | **76.7%** | **91.7%** | **92.6%** | **60.0%** | **66.7%** |
| `google/gemini-3.1-flash-lite` | Cloud API | 45.0% | 100.0% | 61.7% | 86.7% | 86.8% | 13.3% | 6.7% |
| `Qwen/Qwen3.5-2B` (base) | Local | 1.7% | 31.7% | 1.7% | 5.0% | 20.4% | 0.0% | 0.0% |
| `lightonai/LightOnOCR-3-0.8B` (base) | Local | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

#### Clean Markdown (`v1-hard`)

| Model | Deployment | Booking-Ready | Critical Facts | Bank `S`/`H` Signs | Table Rows |
|---|---|---:|---:|---:|---:|
| `google/gemini-3.1-flash-lite` | Cloud API | **60.0%** | 93.5% | **96.6%** | **97.5%** |
| **`klaracase-beleg-ocr-0.8b-v10` (Q4)** | **515 MB Local CPU** | **55.0%** | **93.9%** | 95.5% | 95.2% |
| `openrouter:mistral-ocr` | Cloud API | 13.3% | 66.5% | 57.0% | 72.1% |

### 2. Unseen Third-Party `BelegBench-DE-60` (`keyvan-ai/belegbench`, 30 Clean + 30 Degraded)

Zero shared templates or renderers with our synthetic corpus:

| Model | Mode | Booking-Ready | Clean | Degraded | Critical Facts | Exact Total |
|---|---|---:|---:|---:|---:|---:|
| `google/gemini-3.1-flash-lite` | JSON | **96.7%** | **100.0%** | **93.3%** | **98.3%** | **98.3%** |
| **`klaracase-beleg-ocr-0.8b-v10` (Q4)** | **JSON** | **86.7%** | **93.3%** | **80.0%** | **97.1%** | **96.7%** |
| `google/gemini-3.1-flash-lite` | Markdown | **81.7%** | **83.3%** | **80.0%** | **96.9%** | **100.0%** |
| **`klaracase-beleg-ocr-0.8b-v10` (Q4)** | **Markdown** | **70.0%** | 76.7% | **63.3%** | 94.0% | **100.0%** |
| `openrouter:mistral-ocr` | Markdown | 68.3% | 76.7% | 60.0% | 94.5% | **100.0%** |

### 3. Frozen `v1`: 60 Standard Scans and Phone Photos

| Model | Mode | Booking-Ready | Critical Facts / Key Fields | Exact Totals |
|---|---|---:|---:|---:|
| **`klaracase-beleg-ocr-0.8b-v10` (Q4)** | **Markdown** | **100.0% (60/60)** | **100.0%** | **100.0%** |
| **`klaracase-beleg-ocr-0.8b-v10` (Q4)** | **JSON** | **98.3% (59/60)** | **100.0%** | **100.0%** |
| `google/gemini-3.1-flash-lite` | Markdown | 100.0% (60/60) | 100.0% | 100.0% |
| `openrouter:mistral-ocr` | Markdown | 75.0% (45/60) | 96.7% | 95.1% (signs) |

## Commercial OEM SDK (ERP, DMS, Scanner, and Pre-Accounting Vendors)

The Apache-2.0 weights provide the core 0.85B vision-language extraction model.

For production DACH accounting software that embeds an engine directly without external model servers, klaracase offers an **Annual Commercial OEM License** for `klaracase-beleg-sdk`:

- **Native C-ABI and WASM SDK:** Embeds directly into .NET, Java, C++, Go, Swift, Rust, Python, or browser clients without background daemons.
- **Tier-0 E-Rechnung engine:** Sub-2 ms deterministic parsing and EN 16931 validation for ZUGFeRD / Factur-X CII and XRechnung / PEPPOL UBL 2.1, including hybrid PDF XML-vs-visual cross-checking.
- **Deterministic accounting verification and 3-state Ampel:** Born-digital PDF text-layer grounding, Mod-97 IBAN verification, multi-currency handling, and hospitality tip reconciliation.
- **100% local execution with zero cloud inference calls:** Removes per-page cloud OCR API fees and retains accounting documents on the customer's device or server.
- **Ongoing model updates and commercial indemnification.**

Contact klaracase for commercial OEM licensing.

## License

Model weights, prompt specifications, and schema files in this repository are licensed under **Apache-2.0** ([LICENSE](LICENSE)).
