# Reproducible Accounting OCR Benchmarks (Apache-2.0)

This directory contains the deterministic accounting scorers and exact row-index manifest used to evaluate `klaracase/beleg-ocr-0.8b` with zero subjective LLM judging.

## Contents

- [`belegbench_de60_ids.json`](belegbench_de60_ids.json): Exact 60-document slice definition from third-party [`keyvan-ai/belegbench`](https://huggingface.co/datasets/keyvan-ai/belegbench) (`config="de"`, `split="test"`, offset `2900+`, 30 clean + 30 degraded German invoices, Apache-2.0).
- [`eval_belegbench.py`](eval_belegbench.py): Downloads the exact 60-invoice slice from Hugging Face, runs any local or remote OpenAI-compatible Vision server (such as `llama-server`), and computes exact deterministic booking-ready metrics in both `json` and `markdown` modes.
- [`scorer.py`](scorer.py): Deterministic scorer for multi-class German accounting datasets (`rechnung`, `kontoauszug`, `kassenbon`, `lohnabrechnung`, `other`) checking exact integer cent totals, signed bank-statement polarity (`S`/`H` and trailing `-`), ISO 13616 Mod-97 IBAN checksums, table row alignment, and accounting invariants from [`../schema.py`](../schema.py).

## Reproduce `BelegBench-DE-60` in 3 Steps

### 1. Install minimal Python dependencies

```bash
pip install pydantic pillow datasets
```

### 2. Start `llama-server` locally (CPU, no GPU required)

```bash
llama-server -hf klaracase/beleg-ocr-0.8b:Q4_K_M --port 8080
```

### 3. Materialize the 60-invoice slice and run evaluation

The reference values below were measured with integrated graphics (llama.cpp with Vulkan). A CPU-only run can differ in single characters.

```bash
# Materialize the exact 30 clean + 30 degraded invoices from keyvan-ai/belegbench
python3 benchmarks/eval_belegbench.py \
  --prepare-hf \
  --dataset ./belegbench-de-60

# Strict Accounting JSON mode (reference: 86.7% booking-ready | 93.3% clean / 80.0% degraded)
python3 benchmarks/eval_belegbench.py \
  --dataset ./belegbench-de-60 \
  --run-openai http://127.0.0.1:8080/v1 \
  --model beleg-ocr-0.8b \
  --mode json \
  --out ./results-json

# Clean Markdown mode (reference: 70.0% booking-ready | 76.7% clean / 63.3% degraded)
python3 benchmarks/eval_belegbench.py \
  --dataset ./belegbench-de-60 \
  --run-openai http://127.0.0.1:8080/v1 \
  --model beleg-ocr-0.8b \
  --mode markdown \
  --out ./results-md
```

## Scoring Criteria

A document counts as **`booking_ready`** only when every applicable check passes simultaneously:

- **Strict JSON mode (`--mode json`):**
  - Valid JSON object matching [`../schema.py`](../schema.py)
  - Exact integer cent match on `total_gross_cents`
  - Exact alphanumeric match on `invoice_number`
  - Exact normalized date match (`DD.MM.YYYY` / ISO) on `issue_date`
  - Exact match on `vendor_iban` (when present) and ISO 13616 Mod-97 checksum pass
  - Exact match on `vendor_ust_id` (when present)
  - Exact arithmetic reconciliation (`total_net_cents + total_vat_cents == total_gross_cents`)
- **Markdown mode (`--mode markdown`):**
  - Every critical ground-truth field (`invoice_number`, `invoice_date`, `total`, `subtotal`, `vat_total`, `creditor_iban`, `supplier_vat_uid`, `creditor.name`) appears accurately in the transcribed text.

## License

All files in `benchmarks/` are licensed under **Apache-2.0** ([`../LICENSE`](../LICENSE)).
