# KlaraCase Beleg OCR (`klaracase-beleg-ocr-0.8b`)

> **Status: Staged (Private) — awaiting final `v9` release & public benchmark refresh before public Apache-2.0 launch.**

A `<750 MB`, 100% offline, **Apache-2.0** vision-language model specialized for German and international accounting documents (*Eingangsrechnungen*, *Kassenbons / Bewirtungsbelege* with handwritten tips, *Kontoauszüge*, *Lohnabrechnungen*, and non-booking document abstention).

Built on `lightonai/LightOnOCR-3-0.8B` (0.85B hybrid Gated DeltaNet + ViT, Apache-2.0) and quantized with DeltaNet F16 sensitivity preservation (`Q4_K_M-deltanetF16` + `mmproj-f16`).

---

## Quickstart (`llama.cpp`)

```bash
llama-mtmd-cli \
  -m klaracase-beleg-ocr-0.8b-Q4_K_M-deltanetF16.gguf \
  --mmproj klaracase-beleg-ocr-0.8b-mmproj-f16.gguf \
  --image invoice.png \
  --temp 0 \
  -p "$(cat prompt.txt)"
```

See [schema.py](schema.py) for the exact structured accounting JSON schema (`total_gross_cents`, `total_net_cents`, `total_vat_cents`, `vat_breakdown`, `tip_cents`, `total_with_tip_cents`, `vendor_iban`, `currency`, `doc_type`).

---

## Public Benchmarks

*Final release-candidate benchmark tables (`v1`, `v1-hard` brutal smartphone photos, and unseen third-party `BelegBench-DE` vs. Mistral OCR and Gemini Flash Lite) will be published here upon `v9` release.*

---

## Commercial OEM SDK (Enterprise / ERP / DMS / Scanner Vendors)

The Apache-2.0 weights above give you the core 0.85B extraction model.

For **production DACH accounting software** (ERP, DMS, document scanners, pre-accounting) that needs:
- **Drop-in, server-free in-process C-ABI SDK** (zero `llama-server` daemon, embeds directly into .NET, Java, C++, Go, Swift, or Python clients)
- **Hardened Deterministic Accounting Ampel Engine** (**99.7% green gross precision**, Tier-0 ZUGFeRD / Factur-X XML fast-path, born-digital PDFium text-layer grounding, Mod-97 IBAN logprob repair, Bewirtungsbeleg & multi-currency rules, 300-DPI conditional foveation)
- **100% offline DSGVO / § 203 StGB compliance (kein AVV, €0 marginal per-page cloud COGS)**
- **Ongoing quarterly model & German tax-law updates + commercial legal indemnification**

Contact KlaraCase for an **Annual Commercial OEM License**.

---

## License
Model weights, prompt specification, and public evaluation code in this repository are licensed under **Apache-2.0** ([LICENSE](LICENSE)).
