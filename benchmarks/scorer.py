"""Deterministic German accounting OCR benchmark scorer (Apache-2.0).

Scores OCR predictions in two modes:
  1. Markdown / raw OCR text mode (`score_markdown`):
     - Critical accounting fact recall (IBAN, dates, invoice/receipt numbers,
       exact cent amounts, signed bank-statement polarity S/H or trailing minus)
     - Table row integrity (whether each line item or bank transaction's key
       tokens stay aligned on the same row)
     - Normalized text similarity
  2. Structured JSON mode (`score_structured`):
     - Exact field accuracy on identifiers and cent totals
     - Transaction / line-item exact cent and sign accuracy
     - Hard accounting reconciliation (`validate_accounting_invariants` == [])
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from schema import (  # noqa: E402
    AccountingDoc,
    KassenbonDoc,
    KontoauszugDoc,
    LohnabrechnungDoc,
    OtherDoc,
    RechnungDoc,
    format_eur_de,
    normalize_iban,
    parse_eur_de,
    validate_accounting_invariants,
)


def load_gold_doc(path: Path) -> AccountingDoc:
    raw = json.loads(path.read_text(encoding="utf-8"))
    doc_type = raw.get("doc_type")
    if doc_type == "rechnung":
        return RechnungDoc.model_validate(raw)
    if doc_type == "kontoauszug":
        return KontoauszugDoc.model_validate(raw)
    if doc_type == "kassenbon":
        return KassenbonDoc.model_validate(raw)
    if doc_type == "lohnabrechnung":
        return LohnabrechnungDoc.model_validate(raw)
    if doc_type == "other":
        return OtherDoc.model_validate(raw)
    raise ValueError(f"Unknown doc_type {doc_type!r} in {path}")


def _normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u00a0", " ")).strip()


def _extract_all_signed_amounts(text: str) -> list[int]:
    """Extract all German/decimal monetary amounts (preserving sign, trailing minus, or S/H)."""
    pattern = re.compile(
        r"(?<!\d)([+-]?\s*\d{1,3}(?:\.\d{3})*,\d{2}(?:\s*[+-]|\s+[SH]\b)?)"
    )
    amounts: list[int] = []
    for match in pattern.finditer(text.replace("−", "-")):
        parsed = parse_eur_de(match.group(1))
        if parsed is not None:
            amounts.append(parsed)
    return amounts


def _contains_iban(text: str, target_iban: str) -> bool:
    target = normalize_iban(target_iban)
    compact = re.sub(r"[^A-Z0-9]", "", text.upper())
    return target in compact


def _contains_token(text: str, token: str) -> bool:
    return _normalize_ws(token).lower() in _normalize_ws(text).lower()


def _contains_amount(
    pred_amounts: list[int],
    target_cents: int,
    *,
    require_exact_sign: bool = False,
) -> bool:
    if target_cents in pred_amounts:
        return True
    if not require_exact_sign and abs(target_cents) in [abs(a) for a in pred_amounts]:
        return True
    return False


@dataclass
class MarkdownScore:
    doc_id: str
    doc_type: str
    critical_facts_hit: int
    critical_facts_total: int
    critical_fact_recall: float
    signed_amount_hits: int
    signed_amount_total: int
    signed_amount_recall: float
    table_rows_hit: int
    table_rows_total: int
    table_row_recall: float
    text_similarity: float
    missing_facts: list[str]


def _extract_logical_rows(text: str) -> list[str]:
    """Return non-empty lines plus collapsed single-line HTML <tr> rows for fair table scoring."""
    rows = [line for line in text.splitlines() if line.strip()]
    for tr_match in re.finditer(r"<tr\b[^>]*>(.*?)</tr>", text, flags=re.IGNORECASE | re.DOTALL):
        inner = re.sub(r"</t[dh]\s*>", " | ", tr_match.group(1), flags=re.IGNORECASE)
        inner = re.sub(r"<[^>]+>", " ", inner)
        collapsed = _normalize_ws(inner)
        if collapsed:
            rows.append(collapsed)
    return rows


def score_markdown(doc: AccountingDoc, gold_md: str, pred_md: str) -> MarkdownScore:
    """Evaluate a Markdown / raw OCR text output against ground-truth accounting facts."""
    pred_amounts = _extract_all_signed_amounts(pred_md)
    pred_lines = _extract_logical_rows(pred_md)

    hits = 0
    total = 0
    missing: list[str] = []

    def check(label: str, ok: bool) -> None:
        nonlocal hits, total
        total += 1
        if ok:
            hits += 1
        else:
            missing.append(label)

    signed_hits = 0
    signed_total = 0

    def check_amount(label: str, cents: int, *, require_sign: bool = False) -> None:
        nonlocal signed_hits, signed_total
        ok = _contains_amount(pred_amounts, cents, require_exact_sign=require_sign)
        check(f"{label}={format_eur_de(cents)}", ok)
        if require_sign:
            signed_total += 1
            if ok:
                signed_hits += 1

    table_hits = 0
    table_total = 0

    if isinstance(doc, RechnungDoc):
        check("invoice_number", _contains_token(pred_md, doc.invoice_number))
        check("issue_date", _contains_token(pred_md, doc.issue_date))
        if doc.vendor_iban:
            check("vendor_iban", _contains_iban(pred_md, doc.vendor_iban))
        if doc.vendor_steuernummer:
            check("vendor_steuernummer", _contains_token(pred_md, doc.vendor_steuernummer))
        if doc.vendor_ust_id:
            check("vendor_ust_id", _contains_token(pred_md, doc.vendor_ust_id))
        check_amount("total_net", doc.total_net_cents)
        check_amount("total_vat", doc.total_vat_cents)
        check_amount("total_gross", doc.total_gross_cents)

        for item in doc.line_items:
            table_total += 1
            amt_str = format_eur_de(item.net_cents)
            key_word = item.description.split()[0].lower()
            row_ok = any(
                (amt_str in ln) and (key_word in ln.lower())
                for ln in pred_lines
            )
            if row_ok:
                table_hits += 1
            else:
                missing.append(f"line_item_{item.position}_row")

    elif isinstance(doc, KontoauszugDoc):
        check("iban", _contains_iban(pred_md, doc.iban))
        check("statement_number", _contains_token(pred_md, doc.statement_number))
        check("period_start", _contains_token(pred_md, doc.period_start))
        check("period_end", _contains_token(pred_md, doc.period_end))
        check_amount("opening_balance", doc.opening_balance_cents, require_sign=True)
        check_amount("closing_balance", doc.closing_balance_cents, require_sign=True)

        remaining = list(pred_amounts)
        for idx, tx in enumerate(doc.transactions, start=1):
            signed_total += 1
            total += 1
            if tx.amount_cents in remaining:
                remaining.remove(tx.amount_cents)
                signed_hits += 1
                hits += 1
            else:
                missing.append(f"tx_{idx}_signed_amount={format_eur_de(tx.amount_cents)}")

            table_total += 1
            amt_abs = format_eur_de(abs(tx.amount_cents))
            cp_word = tx.counterparty.split()[0].lower()
            row_ok = any(
                (tx.booking_date in ln) and (amt_abs in ln) and (cp_word in ln.lower())
                for ln in pred_lines
            )
            if row_ok:
                table_hits += 1
            else:
                missing.append(f"tx_{idx}_row")

    elif isinstance(doc, KassenbonDoc):
        check("date", _contains_token(pred_md, doc.date))
        check("receipt_number", _contains_token(pred_md, doc.receipt_number))
        check("tax_id", _contains_token(pred_md, doc.tax_id))
        check_amount("total_gross", doc.total_gross_cents)
        if doc.is_bewirtungsbeleg and doc.tip_cents is not None and doc.total_with_tip_cents is not None:
            check_amount("tip", doc.tip_cents)
            check_amount("total_with_tip", doc.total_with_tip_cents)

        for idx, item in enumerate(doc.items, start=1):
            table_total += 1
            amt_str = format_eur_de(item.gross_cents)
            key_word = item.description.split()[0].lower()
            row_ok = any(
                (amt_str in "\n".join(pred_lines[i : i + 3]))
                and (key_word in "\n".join(pred_lines[i : i + 3]).lower())
                for i in range(len(pred_lines))
            )
            if row_ok:
                table_hits += 1
            else:
                missing.append(f"receipt_item_{idx}_row")

    elif isinstance(doc, LohnabrechnungDoc):
        check("payroll_month", _contains_token(pred_md, doc.payroll_month))
        check("personal_number", _contains_token(pred_md, doc.personal_number))
        check("tax_id", _contains_token(pred_md, doc.tax_id))
        check("employee_iban", _contains_iban(pred_md, doc.employee_iban))
        check_amount("total_gross", doc.total_gross_cents)
        check_amount("lohnsteuer", doc.lohnsteuer_cents)
        check_amount("total_taxes", doc.total_taxes_cents)
        check_amount("total_social", doc.total_social_cents)
        check_amount("net_payout", doc.net_payout_cents)

        for item in doc.earnings:
            table_total += 1
            amt_str = format_eur_de(item.amount_cents)
            key_word = item.label.split()[0].lower()
            row_ok = any((amt_str in ln) and (key_word in ln.lower()) for ln in pred_lines)
            if row_ok:
                table_hits += 1
            else:
                missing.append(f"earning_{item.code}_row")

        for label, cents in [
            ("Lohnsteuer", doc.lohnsteuer_cents),
            ("Krankenversicherung", doc.kv_cents),
            ("Rentenversicherung", doc.rv_cents),
            ("Arbeitslosenversicherung", doc.av_cents),
            ("Pflegeversicherung", doc.pv_cents),
        ]:
            table_total += 1
            amt_str = format_eur_de(cents)
            row_ok = any((amt_str in ln) and (label.lower() in ln.lower()) for ln in pred_lines)
            if row_ok:
                table_hits += 1
            else:
                missing.append(f"deduction_{label.lower()}_row")

    sim = SequenceMatcher(None, _normalize_ws(gold_md), _normalize_ws(pred_md)).ratio()
    return MarkdownScore(
        doc_id=doc.doc_id,
        doc_type=doc.doc_type,
        critical_facts_hit=hits,
        critical_facts_total=total,
        critical_fact_recall=round(hits / max(total, 1), 4),
        signed_amount_hits=signed_hits,
        signed_amount_total=signed_total,
        signed_amount_recall=round(signed_hits / signed_total, 4) if signed_total > 0 else 1.0,
        table_rows_hit=table_hits,
        table_rows_total=table_total,
        table_row_recall=round(table_hits / max(table_total, 1), 4),
        text_similarity=round(sim, 4),
        missing_facts=missing,
    )


@dataclass
class StructuredScore:
    doc_id: str
    doc_type: str
    schema_valid: bool
    accounting_reconciled: bool
    reconciliation_errors: list[str]
    key_fields_hit: int
    key_fields_total: int
    key_field_accuracy: float
    exact_totals_match: bool
    mismatched_fields: list[str]


def parse_json_payload(raw_text: str) -> dict[str, Any] | None:
    """Extract a JSON object from model output (tolerating optional ```json fences)."""
    s = raw_text.strip()
    s = re.sub(r"<think>.*?</think>", "", s, flags=re.DOTALL).strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\n?", "", s)
        s = re.sub(r"\n?```$", "", s).strip()
    try:
        parsed = json.loads(s)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(s[start : end + 1])
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            return None
    return None


def _hydrate_internal_fields(gold: AccountingDoc, pred_data: dict[str, Any]) -> dict[str, Any]:
    """Fill non-visible internal metadata (doc_id/split/template) so compact JSON validates."""
    hydrated = dict(pred_data)
    hydrated.setdefault("doc_id", gold.doc_id)
    hydrated.setdefault("split", gold.split)
    hydrated.setdefault("template", gold.template)
    hydrated.setdefault("doc_type", gold.doc_type)
    return hydrated


def score_structured(gold: AccountingDoc, pred_data: dict[str, Any]) -> StructuredScore:
    """Evaluate a structured JSON extraction against exact cent and accounting invariants."""
    mismatches: list[str] = []
    hits = 0
    total = 0

    def cmp_str(field: str, g_val: str | None, p_val: Any, *, is_iban: bool = False) -> None:
        nonlocal hits, total
        total += 1
        if g_val is None and p_val is None:
            hits += 1
            return
        if not isinstance(p_val, str) or g_val is None:
            mismatches.append(f"{field}: expected {g_val!r}, got {p_val!r}")
            return
        gv = normalize_iban(g_val) if is_iban else _normalize_ws(g_val).lower()
        pv = normalize_iban(p_val) if is_iban else _normalize_ws(p_val).lower()
        if gv == pv:
            hits += 1
        else:
            mismatches.append(f"{field}: expected {g_val!r}, got {p_val!r}")

    def cmp_int(field: str, g_val: int | None, p_val: Any) -> bool:
        nonlocal hits, total
        total += 1
        if g_val == p_val:
            hits += 1
            return True
        mismatches.append(f"{field}: expected {g_val!r}, got {p_val!r}")
        return False

    schema_valid = False
    reconciled = False
    recon_errors: list[str] = []
    totals_ok = False
    hydrated = _hydrate_internal_fields(gold, pred_data)

    if isinstance(gold, RechnungDoc):
        try:
            pred_doc = RechnungDoc.model_validate(hydrated)
            schema_valid = True
            recon_errors = validate_accounting_invariants(pred_doc)
            reconciled = len(recon_errors) == 0
        except Exception as exc:  # noqa: BLE001
            recon_errors = [f"Schema validation error: {exc}"]

        cmp_str("invoice_number", gold.invoice_number, pred_data.get("invoice_number"))
        cmp_str("issue_date", gold.issue_date, pred_data.get("issue_date"))
        if gold.vendor_iban:
            cmp_str("vendor_iban", gold.vendor_iban, pred_data.get("vendor_iban"), is_iban=True)
        if gold.vendor_steuernummer:
            cmp_str("vendor_steuernummer", gold.vendor_steuernummer, pred_data.get("vendor_steuernummer"))
        if gold.vendor_ust_id:
            cmp_str("vendor_ust_id", gold.vendor_ust_id, pred_data.get("vendor_ust_id"))
        t1 = cmp_int("total_net_cents", gold.total_net_cents, pred_data.get("total_net_cents"))
        t2 = cmp_int("total_vat_cents", gold.total_vat_cents, pred_data.get("total_vat_cents"))
        t3 = cmp_int("total_gross_cents", gold.total_gross_cents, pred_data.get("total_gross_cents"))
        totals_ok = t1 and t2 and t3

    elif isinstance(gold, KontoauszugDoc):
        try:
            pred_doc = KontoauszugDoc.model_validate(hydrated)
            schema_valid = True
            recon_errors = validate_accounting_invariants(pred_doc)
            reconciled = len(recon_errors) == 0
        except Exception as exc:  # noqa: BLE001
            recon_errors = [f"Schema validation error: {exc}"]

        cmp_str("iban", gold.iban, pred_data.get("iban"), is_iban=True)
        cmp_str("statement_number", gold.statement_number, pred_data.get("statement_number"))
        cmp_str("period_start", gold.period_start, pred_data.get("period_start"))
        cmp_str("period_end", gold.period_end, pred_data.get("period_end"))
        t1 = cmp_int("opening_balance_cents", gold.opening_balance_cents, pred_data.get("opening_balance_cents"))
        t2 = cmp_int("closing_balance_cents", gold.closing_balance_cents, pred_data.get("closing_balance_cents"))
        gold_amts = [t.amount_cents for t in gold.transactions]
        pred_txns = pred_data.get("transactions") or []
        pred_amts = [t.get("amount_cents") for t in pred_txns if isinstance(t, dict)]
        total += 1
        if gold_amts == pred_amts:
            hits += 1
            tx_ok = True
        else:
            tx_ok = False
            mismatches.append(f"transactions.amount_cents mismatch ({len(pred_amts)} vs {len(gold_amts)})")
        totals_ok = t1 and t2 and tx_ok

    elif isinstance(gold, KassenbonDoc):
        try:
            pred_doc = KassenbonDoc.model_validate(hydrated)
            schema_valid = True
            recon_errors = validate_accounting_invariants(pred_doc)
            reconciled = len(recon_errors) == 0
        except Exception as exc:  # noqa: BLE001
            recon_errors = [f"Schema validation error: {exc}"]

        cmp_str("date", gold.date, pred_data.get("date"))
        cmp_str("receipt_number", gold.receipt_number, pred_data.get("receipt_number"))
        cmp_str("tax_id", gold.tax_id, pred_data.get("tax_id"))
        t1 = cmp_int("total_gross_cents", gold.total_gross_cents, pred_data.get("total_gross_cents"))
        t2 = True
        if gold.is_bewirtungsbeleg and gold.tip_cents is not None:
            t2 = cmp_int("tip_cents", gold.tip_cents, pred_data.get("tip_cents")) and cmp_int(
                "total_with_tip_cents",
                gold.total_with_tip_cents,
                pred_data.get("total_with_tip_cents"),
            )
        totals_ok = t1 and t2

    elif isinstance(gold, LohnabrechnungDoc):
        try:
            pred_doc = LohnabrechnungDoc.model_validate(hydrated)
            schema_valid = True
            recon_errors = validate_accounting_invariants(pred_doc)
            reconciled = len(recon_errors) == 0
        except Exception as exc:  # noqa: BLE001
            recon_errors = [f"Schema validation error: {exc}"]

        cmp_str("payroll_month", gold.payroll_month, pred_data.get("payroll_month"))
        cmp_str("personal_number", gold.personal_number, pred_data.get("personal_number"))
        cmp_str("tax_id", gold.tax_id, pred_data.get("tax_id"))
        cmp_str("employee_iban", gold.employee_iban, pred_data.get("employee_iban"), is_iban=True)
        t1 = cmp_int("total_gross_cents", gold.total_gross_cents, pred_data.get("total_gross_cents"))
        t2 = cmp_int("total_taxes_cents", gold.total_taxes_cents, pred_data.get("total_taxes_cents"))
        t3 = cmp_int("total_social_cents", gold.total_social_cents, pred_data.get("total_social_cents"))
        t4 = cmp_int("net_payout_cents", gold.net_payout_cents, pred_data.get("net_payout_cents"))
        totals_ok = t1 and t2 and t3 and t4

    return StructuredScore(
        doc_id=gold.doc_id,
        doc_type=gold.doc_type,
        schema_valid=schema_valid,
        accounting_reconciled=reconciled,
        reconciliation_errors=recon_errors,
        key_fields_hit=hits,
        key_fields_total=total,
        key_field_accuracy=round(hits / max(total, 1), 4),
        exact_totals_match=totals_ok,
        mismatched_fields=mismatches,
    )


def oracle_self_check(dataset_dir: Path) -> dict[str, Any]:
    """Verify every document in a dataset scores 1.0 against its own ground truth."""
    manifest_path = dataset_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    md_scores: list[MarkdownScore] = []
    st_scores: list[StructuredScore] = []
    failures: list[str] = []

    for rec in manifest["records"]:
        gold_path = dataset_dir / rec["json"]
        md_path = dataset_dir / rec["markdown"]
        doc = load_gold_doc(gold_path)
        gold_md = md_path.read_text(encoding="utf-8")
        gold_dict = json.loads(gold_path.read_text(encoding="utf-8"))

        ms = score_markdown(doc, gold_md, gold_md)
        ss = score_structured(doc, gold_dict)
        md_scores.append(ms)
        st_scores.append(ss)

        if ms.critical_fact_recall < 1.0 or ms.table_row_recall < 1.0 or ms.signed_amount_recall < 1.0:
            failures.append(f"{doc.doc_id} markdown oracle failed: {ms.missing_facts}")
        if not ss.schema_valid or not ss.accounting_reconciled or ss.key_field_accuracy < 1.0:
            failures.append(
                f"{doc.doc_id} structured oracle failed: {ss.reconciliation_errors} / {ss.mismatched_fields}"
            )

    return {
        "dataset": str(dataset_dir),
        "total_docs": len(md_scores),
        "all_passed": len(failures) == 0,
        "failures": failures,
        "markdown_avg_fact_recall": round(
            sum(s.critical_fact_recall for s in md_scores) / max(len(md_scores), 1), 4
        ),
        "structured_reconciled_rate": round(
            sum(1 for s in st_scores if s.accounting_reconciled) / max(len(st_scores), 1), 4
        ),
        "details": {
            "markdown": [asdict(s) for s in md_scores],
            "structured": [asdict(s) for s in st_scores],
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score German accounting OCR outputs.")
    parser.add_argument("--dataset", required=True, help="Path to dataset directory containing manifest.json")
    parser.add_argument("--oracle-self-check", action="store_true", help="Assert 100% self-consistency on gold")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = parser.parse_args(argv)

    if args.oracle_self_check:
        result = oracle_self_check(Path(args.dataset))
        if args.json:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        else:
            print(
                f"Oracle self-check on {result['dataset']}: "
                f"{result['total_docs']} docs | fact_recall={result['markdown_avg_fact_recall']} | "
                f"reconciled={result['structured_reconciled_rate']}"
            )
            for fail in result["failures"]:
                print(f"  FAIL: {fail}")
        return 0 if result["all_passed"] else 1

    parser.error("Specify --oracle-self-check (or import score_markdown / score_structured directly)")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
