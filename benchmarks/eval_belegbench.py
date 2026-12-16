#!/usr/bin/env python3
"""Reproducible evaluator for third-party BelegBench-DE-60 (keyvan-ai/belegbench, Apache-2.0).

Supports:
  1. Preparing the exact 60-document BelegBench-DE-60 slice (30 clean + 30 degraded
     German invoices starting at test offset 2900) from Hugging Face `keyvan-ai/belegbench`.
  2. Running any local or remote OpenAI-compatible Vision API (such as `llama-server`
     hosting `klaracase/beleg-ocr-0.8b`) in strict JSON or clean Markdown mode.
  3. Deterministically scoring saved predictions against exact cent totals, invoice numbers,
     dates, IBANs (with ISO 13616 Mod-97 verification), VAT IDs, and net + VAT == gross math.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from schema import JSON_EXTRACTION_PROMPT, validate_iban as is_valid_iban  # noqa: E402

VISION_OCR_PROMPT = (
    "Transcribe this German document verbatim into clean Markdown. "
    "Preserve every number, German currency format (e.g. 1.234,56), debit/credit sign "
    "(-, +, S, H), date, IBAN, tax ID, and Markdown table row accurately. "
    "Output Markdown only with no extra explanation or code fences."
)

DEFAULT_IDS_FILE = HERE / "belegbench_de60_ids.json"


def _norm_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip()).lower()


def _norm_alnum(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


_DE_MONTHS = (
    "",
    "januar",
    "februar",
    "märz",
    "april",
    "mai",
    "juni",
    "juli",
    "august",
    "september",
    "oktober",
    "november",
    "dezember",
)


def _date_variants(iso: str) -> list[str]:
    s = iso.strip()
    m = re.match(r"^(\d{4})-(\d{2})-(\d{2})$", s)
    if not m:
        return [s]
    y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
    out = [
        s,
        f"{d:02d}.{mo:02d}.{y}",
        f"{d}.{mo}.{y}",
        f"{d:02d}.{mo}.{y}",
        f"{d}.{mo:02d}.{y}",
    ]
    if 1 <= mo <= 12:
        mname = _DE_MONTHS[mo]
        out.extend([f"{d}. {mname} {y}", f"{d:02d}. {mname} {y}", f"{d}. {mname[:3]}. {y}"])
    return out


def _de_or_iso_date_norm(s: str | None) -> str:
    if not s:
        return ""
    s = s.strip()
    m = re.match(r"^(\d{1,2})\.(\d{1,2})\.(\d{4})$", s)
    if m:
        return f"{int(m.group(3)):04d}-{int(m.group(2)):02d}-{int(m.group(1)):02d}"
    m2 = re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})$", s)
    if m2:
        return f"{int(m2.group(1)):04d}-{int(m2.group(2)):02d}-{int(m2.group(3)):02d}"
    return s


def _cents_from_float(val: Any) -> int | None:
    if val is None:
        return None
    try:
        return int(round(float(val) * 100))
    except (TypeError, ValueError):
        return None


def _amount_variants(cents: int) -> list[str]:
    neg = cents < 0
    a = abs(cents)
    euros, ct = divmod(a, 100)
    eu_dot = f"{euros:,}".replace(",", ".")
    eu_plain = str(euros)
    out = [
        f"{eu_dot},{ct:02d}",
        f"{eu_plain},{ct:02d}",
        f"{eu_dot}.{ct:02d}",
        f"{eu_plain}.{ct:02d}",
        f"{euros:,}.{ct:02d}",
    ]
    if neg:
        out = [f"-{x}" for x in out] + [f"{x}-" for x in out]
    return out


def _md_contains_amount(text: str, cents: int) -> bool:
    for v in _amount_variants(cents):
        if v in text:
            return True
    return False


def score_markdown_doc(pred_text: str, gt: dict[str, Any]) -> dict[str, Any]:
    text = pred_text or ""
    text_nospace = re.sub(r"\s+", "", text).upper()
    text_lower = _norm_ws(text)

    checks: dict[str, bool] = {}
    missing: list[str] = []

    inv_no = gt.get("invoice_number")
    if inv_no:
        ok = _norm_alnum(str(inv_no)) in _norm_alnum(text)
        checks["invoice_number"] = ok
        if not ok:
            missing.append(f"invoice_number:{inv_no}")

    inv_date = gt.get("invoice_date")
    if inv_date:
        variants = _date_variants(str(inv_date))
        ok = any(v in text_lower for v in variants)
        checks["invoice_date"] = ok
        if not ok:
            missing.append(f"invoice_date:{inv_date}")

    total_c = _cents_from_float(gt.get("total"))
    if total_c is not None:
        ok = _md_contains_amount(text, total_c)
        checks["total"] = ok
        if not ok:
            missing.append(f"total:{total_c}")

    sub_c = _cents_from_float(gt.get("subtotal"))
    if sub_c is not None:
        ok = _md_contains_amount(text, sub_c)
        checks["subtotal"] = ok
        if not ok:
            missing.append(f"subtotal:{sub_c}")

    vat_c = _cents_from_float(gt.get("vat_total"))
    if vat_c is not None and vat_c != 0:
        ok = _md_contains_amount(text, vat_c)
        checks["vat_total"] = ok
        if not ok:
            missing.append(f"vat_total:{vat_c}")

    iban = gt.get("creditor_iban")
    if iban:
        clean_iban = re.sub(r"\s+", "", str(iban)).upper()
        ok = clean_iban in text_nospace
        checks["creditor_iban"] = ok
        if not ok:
            missing.append(f"creditor_iban:{clean_iban}")

    vat_uid = gt.get("supplier_vat_uid")
    if vat_uid:
        clean_uid = re.sub(r"\s+", "", str(vat_uid)).upper()
        ok = clean_uid in text_nospace
        checks["supplier_vat_uid"] = ok
        if not ok:
            missing.append(f"supplier_vat_uid:{clean_uid}")

    cred_name = (gt.get("creditor") or {}).get("name")
    if cred_name:
        ok = _norm_ws(str(cred_name)) in text_lower or _norm_alnum(str(cred_name))[:12] in _norm_alnum(text)
        checks["creditor_name"] = ok
        if not ok:
            missing.append(f"creditor_name:{cred_name}")

    total_checks = len(checks)
    hits = sum(1 for v in checks.values() if v)
    return {
        "facts_hit": hits,
        "facts_total": total_checks,
        "fact_recall": round(hits / total_checks, 4) if total_checks else 1.0,
        "booking_ready": hits == total_checks and total_checks > 0,
        "total_exact": checks.get("total", True),
        "iban_exact": checks.get("creditor_iban", None),
        "missing": missing,
    }


def _extract_json_obj(raw: str) -> dict[str, Any] | None:
    s = raw.strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", s)
        s = re.sub(r"\n?```$", "", s).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if m:
            try:
                obj = json.loads(m.group(0))
                return obj if isinstance(obj, dict) else None
            except Exception:
                return None
    return None


def score_json_doc(pred_text: str, gt: dict[str, Any]) -> dict[str, Any]:
    obj = _extract_json_obj(pred_text or "")
    if obj is None:
        return {
            "json_valid": False,
            "reconciled": False,
            "total_exact": False,
            "facts_hit": 0,
            "facts_total": 1,
            "fact_recall": 0.0,
            "booking_ready": False,
            "errors": ["invalid_json"],
        }

    errors: list[str] = []
    checks: dict[str, bool] = {}

    pred_total = obj.get("total_gross_cents")
    if pred_total is None:
        pred_total = obj.get("total_with_tip_cents")
    gt_total = _cents_from_float(gt.get("total"))
    if gt_total is not None:
        ok = isinstance(pred_total, int) and (abs(pred_total) == abs(gt_total))
        checks["total_gross_cents"] = ok
        if not ok:
            errors.append(f"total: exp {gt_total}, got {pred_total}")

    gt_inv = gt.get("invoice_number")
    if gt_inv:
        pred_inv = obj.get("invoice_number") or obj.get("receipt_number") or ""
        ok = _norm_alnum(str(pred_inv)) == _norm_alnum(str(gt_inv))
        checks["invoice_number"] = ok
        if not ok:
            errors.append(f"inv_no: exp {gt_inv}, got {pred_inv}")

    gt_date = gt.get("invoice_date")
    if gt_date:
        pred_date = obj.get("issue_date") or obj.get("date") or ""
        ok = _de_or_iso_date_norm(str(pred_date)) == _de_or_iso_date_norm(str(gt_date))
        checks["invoice_date"] = ok
        if not ok:
            errors.append(f"date: exp {gt_date}, got {pred_date}")

    gt_iban = gt.get("creditor_iban")
    if gt_iban:
        pred_iban = re.sub(r"\s+", "", str(obj.get("vendor_iban") or obj.get("iban") or "")).upper()
        exp_iban = re.sub(r"\s+", "", str(gt_iban)).upper()
        ok = pred_iban == exp_iban
        checks["creditor_iban"] = ok
        if not ok:
            errors.append(f"iban: exp {exp_iban}, got {pred_iban}")

    gt_uid = gt.get("supplier_vat_uid")
    if gt_uid:
        pred_uid = re.sub(r"\s+", "", str(obj.get("vendor_ust_id") or obj.get("tax_id") or "")).upper()
        exp_uid = re.sub(r"\s+", "", str(gt_uid)).upper()
        ok = pred_uid == exp_uid
        checks["supplier_vat_uid"] = ok
        if not ok:
            errors.append(f"vat_uid: exp {exp_uid}, got {pred_uid}")

    recon_ok = True
    net_c = obj.get("total_net_cents")
    vat_c = obj.get("total_vat_cents")
    gross_c = obj.get("total_gross_cents")
    if isinstance(net_c, int) and isinstance(vat_c, int) and isinstance(gross_c, int):
        if net_c + vat_c != gross_c:
            recon_ok = False
            errors.append(f"math: {net_c}+{vat_c}!={gross_c}")
    p_iban = obj.get("vendor_iban")
    if isinstance(p_iban, str) and p_iban.strip():
        if not is_valid_iban(p_iban):
            recon_ok = False
            errors.append(f"bad_iban_mod97:{p_iban}")

    hits = sum(1 for v in checks.values() if v)
    tot = len(checks)
    return {
        "json_valid": True,
        "reconciled": recon_ok,
        "total_exact": checks.get("total_gross_cents", False),
        "facts_hit": hits,
        "facts_total": tot,
        "fact_recall": round(hits / tot, 4) if tot else 1.0,
        "booking_ready": (hits == tot and tot > 0 and recon_ok),
        "errors": errors,
    }


def prepare_belegbench_de60(dataset_dir: Path, ids_file: Path = DEFAULT_IDS_FILE) -> Path:
    """Download and materialize the exact 60-invoice BelegBench-DE-60 slice from Hugging Face."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            "Install `datasets` and `pillow` first: pip install datasets pillow"
        ) from exc

    spec = json.loads(ids_file.read_text(encoding="utf-8"))
    row_indices = [int(r["row_index"]) for r in spec["records"]]
    start_idx = min(row_indices)
    end_idx = max(row_indices) + 1

    print(
        f"Loading {spec['source']} ({spec['config']}/{spec['split']}[{start_idx}:{end_idx}])...",
        flush=True,
    )
    ds = load_dataset(spec["source"], spec["config"], split=f"{spec['split']}[{start_idx}:{end_idx}]")

    dataset_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []

    for rec in spec["records"]:
        local_pos = int(rec["row_index"]) - start_idx
        row = ds[local_pos]
        doc_id = rec["doc_id"]
        img = row["image"].convert("RGB")
        img_name = f"{doc_id}.jpg"
        json_name = f"{doc_id}.json"

        img.save(dataset_dir / img_name, format="JPEG", quality=92)
        gt_raw = row["ground_truth"]
        gt_obj = json.loads(gt_raw) if isinstance(gt_raw, str) else gt_raw
        (dataset_dir / json_name).write_text(
            json.dumps(gt_obj, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

        records.append(
            {
                "doc_id": doc_id,
                "doc_type": rec["document_type"],
                "document_type": rec["document_type"],
                "layout": rec["layout"],
                "degraded": bool(rec["degraded"]),
                "degraded_image": img_name,
                "clean_image": img_name,
                "json": json_name,
            }
        )

    manifest = {
        "source": spec["source"],
        "config": spec["config"],
        "split": spec["split"],
        "offset_start": spec["offset_start"],
        "total_docs": len(records),
        "records": records,
    }
    (dataset_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"Prepared {len(records)} documents in {dataset_dir}", flush=True)
    return dataset_dir


def run_openai_compat(
    dataset_dir: Path,
    base_url: str,
    model_name: str,
    mode: str,
    out_dir: Path,
    *,
    api_key: str = "local",
    max_tokens: int = 1600,
    timeout_s: int = 180,
) -> Path:
    """Run an OpenAI-compatible Vision endpoint (e.g. local llama-server) on BelegBench-DE-60."""
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    prompt_file = REPO_ROOT / "prompt.txt"
    json_prompt = prompt_file.read_text(encoding="utf-8").strip() if prompt_file.exists() else JSON_EXTRACTION_PROMPT
    prompt = json_prompt if mode == "json" else VISION_OCR_PROMPT

    endpoint = base_url.rstrip("/")
    if not endpoint.endswith("/chat/completions"):
        endpoint = f"{endpoint}/chat/completions"

    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", model_name).strip("_").lower() + f"__{mode}"
    pred_dir = out_dir / slug
    pred_dir.mkdir(parents=True, exist_ok=True)

    total_docs = len(manifest["records"])
    for idx, rec in enumerate(manifest["records"], start=1):
        doc_id = rec["doc_id"]
        pred_path = pred_dir / f"{doc_id}.md"
        meta_path = pred_dir / f"{doc_id}.meta.json"
        if pred_path.exists() and meta_path.exists():
            continue

        img_path = dataset_dir / rec["degraded_image"]
        mime = "image/jpeg" if img_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        payload = {
            "model": model_name,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
        }

        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        t0 = time.perf_counter()
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
        )
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        elapsed = time.perf_counter() - t0

        text = (body["choices"][0]["message"].get("content") or "").strip() + "\n"
        pred_path.write_text(text, encoding="utf-8")
        meta_path.write_text(
            json.dumps({"model": model_name, "mode": mode, "latency_s": round(elapsed, 3)}, indent=2) + "\n",
            encoding="utf-8",
        )
        if idx % 10 == 0 or idx == total_docs:
            print(f"[{idx:02d}/{total_docs:02d}] {model_name} ({mode}) {doc_id} ({elapsed:.2f}s)", flush=True)

    return pred_dir


def score_arm(dataset_dir: Path, pred_dir: Path, mode: str, label: str) -> dict[str, Any]:
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    per_doc: list[dict[str, Any]] = []
    by_deg: dict[str, list[dict[str, Any]]] = {"clean": [], "degraded": []}
    latencies: list[float] = []

    for rec in manifest["records"]:
        doc_id = rec["doc_id"]
        gt = json.loads((dataset_dir / rec["json"]).read_text(encoding="utf-8"))
        pred_text = (pred_dir / f"{doc_id}.md").read_text(encoding="utf-8")
        meta_path = pred_dir / f"{doc_id}.meta.json"
        if meta_path.exists():
            m = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(m.get("latency_s"), (int, float)):
                latencies.append(float(m["latency_s"]))

        res = score_json_doc(pred_text, gt) if mode == "json" else score_markdown_doc(pred_text, gt)
        res["doc_id"] = doc_id
        res["degraded"] = bool(rec.get("degraded"))
        res["document_type"] = rec.get("document_type")
        res["layout"] = rec.get("layout")
        per_doc.append(res)
        by_deg["degraded" if rec.get("degraded") else "clean"].append(res)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows) or 1
        out: dict[str, Any] = {
            "docs": len(rows),
            "booking_ready": round(sum(1 for r in rows if r["booking_ready"]) / n, 4),
            "fact_recall": round(sum(r["fact_recall"] for r in rows) / n, 4),
            "total_exact": round(sum(1 for r in rows if r["total_exact"]) / n, 4),
        }
        if mode == "json":
            out["json_valid"] = round(sum(1 for r in rows if r["json_valid"]) / n, 4)
            out["reconciled"] = round(sum(1 for r in rows if r["reconciled"]) / n, 4)
        return out

    summary = {
        "label": label,
        "mode": mode,
        "overall": _agg(per_doc),
        "clean": _agg(by_deg["clean"]),
        "degraded": _agg(by_deg["degraded"]),
        "avg_latency_s": round(sum(latencies) / len(latencies), 3) if latencies else None,
        "per_doc": per_doc,
    }
    print(
        f"[{label:36s} | {mode:8s}] overall={summary['overall']} | "
        f"clean_br={summary['clean']['booking_ready']*100:.1f}% | "
        f"deg_br={summary['degraded']['booking_ready']*100:.1f}% | "
        f"lat={summary['avg_latency_s']}s"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Reproducible BelegBench-DE-60 (keyvan-ai/belegbench) evaluator."
    )
    parser.add_argument("--dataset", required=True, help="Directory for materialized BelegBench-DE-60 slice")
    parser.add_argument(
        "--prepare-hf",
        action="store_true",
        help="Download and materialize the exact 60-invoice slice from keyvan-ai/belegbench on Hugging Face",
    )
    parser.add_argument(
        "--run-openai",
        default="",
        help="OpenAI-compatible base URL (e.g. http://127.0.0.1:8080/v1 from llama-server)",
    )
    parser.add_argument("--model", default="beleg-ocr-0.8b", help="Model ID sent to --run-openai")
    parser.add_argument("--mode", choices=("json", "markdown"), default="json", help="Prompt & scoring mode")
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "local"),
        help="Bearer token for --run-openai (default: OPENAI_API_KEY or 'local')",
    )
    parser.add_argument(
        "--score-dir",
        action="append",
        default=[],
        help="Score an existing prediction folder formatted as label:mode:path",
    )
    parser.add_argument("--out", default="", help="Output directory for predictions and summary JSON")
    args = parser.parse_args(argv)

    ds_dir = Path(args.dataset)
    if args.prepare_hf:
        prepare_belegbench_de60(ds_dir)
        if not args.run_openai and not args.score_dir:
            return 0

    if not args.out:
        parser.error("--out is required when running inference or scoring")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []

    if args.run_openai:
        pred_dir = run_openai_compat(
            ds_dir,
            args.run_openai,
            args.model,
            args.mode,
            out_dir,
            api_key=args.api_key,
        )
        summaries.append(score_arm(ds_dir, pred_dir, args.mode, f"{args.model} ({args.mode})"))

    for spec in args.score_dir:
        label, mode, pstr = spec.split(":", 2)
        summaries.append(score_arm(ds_dir, Path(pstr), mode, label))

    summary_path = out_dir / "belegbench_summary.json"
    summary_path.write_text(json.dumps(summaries, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
