"""Canonical ground-truth schemas and German accounting invariant checks.

Covers the three highest-pain Steuerberater / Buchhaltung OCR document classes:
  1. `rechnung`     — German B2B Eingangsrechnung (multi-rate VAT, IBAN, USt-IdNr., line items)
  2. `kontoauszug`  — German bank statement (multi-line Verwendungszweck, S/H or trailing-minus polarity, balances)
  3. `kassenbon`    — German thermal receipt & Bewirtungsbeleg (mixed 7%/19% MwSt., optional tip/occasion)

All monetary amounts are stored as exact integer Euro cents to prevent floating-point drift.
"""

from __future__ import annotations

import random
import re
from typing import Literal, Union

from pydantic import BaseModel, Field

DocumentType = Literal["rechnung", "kontoauszug", "kassenbon", "lohnabrechnung"]
DegradationProfile = Literal[
    "clean",
    "office_scan",
    "phone_photo",
    "crumpled_receipt",
    "harsh_phone",
    "brutal_phone",
]
BankStyle = Literal["sparkasse_sh", "volksbank_trailing_minus", "modern_signed"]


# ---------------------------------------------------------------------------
# German formatting, parsing, and checksum helpers
# ---------------------------------------------------------------------------


def format_eur_de(
    cents: int,
    *,
    show_currency: bool = False,
    trailing_minus: bool = False,
    sh_suffix: bool = False,
    explicit_plus: bool = False,
) -> str:
    """Format integer cents into canonical German notation, e.g. `1.234,56`."""
    negative = cents < 0
    abs_cents = abs(cents)
    euros, rem = divmod(abs_cents, 100)
    euro_str = f"{euros:,}".replace(",", ".")
    base = f"{euro_str},{rem:02d}"

    if sh_suffix:
        suffix = "S" if negative else "H"
        return f"{base} {suffix}"
    if trailing_minus:
        return f"{base}-" if negative else f"{base}+" if explicit_plus else base

    sign = "-" if negative else ("+" if explicit_plus and cents > 0 else "")
    cur = " EUR" if show_currency else ""
    return f"{sign}{base}{cur}"


_EUR_RE = re.compile(
    r"""
    ^\s*
    (?P<lead_sign>[+-])?\s*
    (?:EUR|€)?\s*
    (?P<num>\d{1,3}(?:\.\d{3})*,\d{2}|\d+,\d{2}|\d+\.\d{2})
    \s*
    (?P<trail_sign>[+-])?
    \s*
    (?P<sh>[SH])?
    \s*
    (?:EUR|€)?
    \s*$
    """,
    re.VERBOSE | re.IGNORECASE,
)


def parse_eur_de(raw: str) -> int | None:
    """Parse German currency strings (including `1.234,56-` and `1.234,56 S/H`) to integer cents."""
    if not raw:
        return None
    cleaned = raw.replace("\u00a0", " ").replace("−", "-").strip()
    m = _EUR_RE.match(cleaned)
    if not m:
        return None
    num = m.group("num")
    if "," in num:
        euros_s, cents_s = num.split(",")
        euros = int(euros_s.replace(".", ""))
    else:
        euros_s, cents_s = num.split(".")
        euros = int(euros_s)
    total = euros * 100 + int(cents_s)

    lead = m.group("lead_sign")
    trail = m.group("trail_sign")
    sh = (m.group("sh") or "").upper()
    if lead == "-" or trail == "-" or sh == "S":
        return -total
    return total


def normalize_iban(iban: str) -> str:
    return re.sub(r"\s+", "", iban).upper()


def format_iban_grouped(iban: str) -> str:
    clean = normalize_iban(iban)
    return " ".join(clean[i : i + 4] for i in range(0, len(clean), 4))


def validate_iban(iban: str) -> bool:
    """Validate IBAN structure and ISO 13616 mod-97 checksum."""
    clean = normalize_iban(iban)
    if not re.fullmatch(r"[A-Z]{2}\d{2}[A-Z0-9]{11,30}", clean):
        return False
    if clean.startswith("DE") and len(clean) != 22:
        return False
    rearranged = clean[4:] + clean[:4]
    digits = "".join(str(ord(ch) - 55) if ch.isalpha() else ch for ch in rearranged)
    return int(digits) % 97 == 1


def generate_valid_de_iban(rng: random.Random, blz: str | None = None) -> str:
    """Generate a syntactically valid 22-char German IBAN with exact mod-97 check digits."""
    bank_code = blz if blz and len(blz) == 8 else "".join(str(rng.randint(0, 9)) for _ in range(8))
    account = "".join(str(rng.randint(0, 9)) for _ in range(10))
    bban = bank_code + account
    # DE00 -> D=13, E=14 -> 131400
    rem = int(bban + "131400") % 97
    check = 98 - rem
    return f"DE{check:02d}{bban}"


# ---------------------------------------------------------------------------
# Document Models
# ---------------------------------------------------------------------------


class VatBreakdownRow(BaseModel):
    rate_pct: int = Field(..., description="VAT rate percentage: 0, 7, or 19")
    net_cents: int
    vat_cents: int
    gross_cents: int


class InvoiceLineItem(BaseModel):
    position: int
    description: str
    quantity: int
    unit: str
    unit_price_cents: int
    vat_rate_pct: int
    net_cents: int


class RechnungDoc(BaseModel):
    doc_id: str
    doc_type: Literal["rechnung"] = "rechnung"
    split: Literal["train", "val", "bench"] = "bench"
    template: str
    invoice_number: str
    issue_date: str  # DD.MM.YYYY
    service_period: str
    vendor_name: str
    vendor_address: str
    vendor_ust_id: str | None = None
    vendor_steuernummer: str | None = None
    vendor_iban: str | None = None
    vendor_bic: str | None = None
    customer_name: str
    customer_address: str
    reverse_charge: bool = False
    skonto_note: str | None = None
    line_items: list[InvoiceLineItem]
    vat_breakdown: list[VatBreakdownRow]
    total_net_cents: int
    total_vat_cents: int
    total_gross_cents: int
    currency: str = "EUR"


class BankTransaction(BaseModel):
    booking_date: str  # DD.MM.YYYY
    value_date: str  # DD.MM.YYYY
    counterparty: str
    purpose_lines: list[str]
    amount_cents: int  # signed: negative = Soll/debit, positive = Haben/credit


class KontoauszugDoc(BaseModel):
    doc_id: str
    doc_type: Literal["kontoauszug"] = "kontoauszug"
    split: Literal["train", "val", "bench"] = "bench"
    template: BankStyle
    bank_name: str
    account_holder: str
    iban: str
    bic: str
    statement_number: str
    period_start: str  # DD.MM.YYYY
    period_end: str  # DD.MM.YYYY
    opening_balance_cents: int
    closing_balance_cents: int
    transactions: list[BankTransaction]
    currency: Literal["EUR"] = "EUR"


class ReceiptLineItem(BaseModel):
    description: str
    quantity: int
    unit_price_cents: int
    gross_cents: int
    vat_rate_pct: int  # 7 or 19
    vat_code: Literal["A", "B"]  # A = 19%, B = 7%


class KassenbonDoc(BaseModel):
    doc_id: str
    doc_type: Literal["kassenbon"] = "kassenbon"
    split: Literal["train", "val", "bench"] = "bench"
    template: str
    merchant_name: str
    merchant_address: str
    tax_id: str  # USt-IdNr or Steuernummer
    date: str  # DD.MM.YYYY
    time: str  # HH:MM
    receipt_number: str
    tse_serial: str
    items: list[ReceiptLineItem]
    vat_breakdown: list[VatBreakdownRow]
    total_gross_cents: int
    payment_method: str
    is_bewirtungsbeleg: bool = False
    tip_cents: int | None = None
    total_with_tip_cents: int | None = None
    bewirtung_anlass: str | None = None
    bewirtung_teilnehmer: str | None = None
    currency: str = "EUR"


class PayrollEarningItem(BaseModel):
    code: str  # e.g. "001", "200"
    label: str  # e.g. "Gehalt", "Vermögenswirksame Leistungen"
    amount_cents: int


class LohnabrechnungDoc(BaseModel):
    doc_id: str
    doc_type: Literal["lohnabrechnung"] = "lohnabrechnung"
    split: Literal["train", "val", "bench"] = "bench"
    template: str  # "datev_classic" | "lexware_compact"
    employer_name: str
    employer_address: str
    employee_name: str
    personal_number: str
    payroll_month: str  # e.g. "10/2026"
    tax_class: str  # e.g. "I", "III", "IV"
    tax_id: str  # 11-digit Steuer-ID
    sv_number: str  # Sozialversicherungsnummer
    health_insurer: str
    employee_iban: str
    earnings: list[PayrollEarningItem]
    total_gross_cents: int
    lohnsteuer_cents: int
    soli_cents: int
    kirchensteuer_cents: int
    total_taxes_cents: int
    kv_cents: int  # Krankenversicherung AN
    rv_cents: int  # Rentenversicherung AN
    av_cents: int  # Arbeitslosenversicherung AN
    pv_cents: int  # Pflegeversicherung AN
    total_social_cents: int
    net_payout_cents: int
    currency: str = "EUR"


class OtherDoc(BaseModel):
    doc_id: str
    doc_type: Literal["other"] = "other"
    split: Literal["train", "val", "bench"] = "bench"
    template: str
    document_category: str  # bilanz | bwa | jahresabschluss | bescheid | mahnung | brief | vertrag | sonstiges
    title: str
    issuer_name: str | None = None
    date: str | None = None  # DD.MM.YYYY
    summary: str


AccountingDoc = Union[RechnungDoc, KontoauszugDoc, KassenbonDoc, LohnabrechnungDoc, OtherDoc]


# ---------------------------------------------------------------------------
# Accounting Invariant Checks (Deterministic Ground-Truth & Prediction Guards)
# ---------------------------------------------------------------------------


def validate_accounting_invariants(doc: AccountingDoc) -> list[str]:
    """Return a list of accounting/format invariant violations. Empty == 100% valid."""
    errors: list[str] = []

    if isinstance(doc, RechnungDoc):
        if doc.vendor_iban and not validate_iban(doc.vendor_iban):
            errors.append(f"Invalid vendor IBAN checksum: {doc.vendor_iban}")
        line_sum = 0
        for item in doc.line_items:
            expected_net = item.quantity * item.unit_price_cents
            if item.net_cents != expected_net:
                errors.append(
                    f"Line {item.position} net mismatch: {item.net_cents} != {expected_net}"
                )
            line_sum += item.net_cents
        if line_sum != doc.total_net_cents:
            errors.append(f"Sum of line items ({line_sum}) != total_net ({doc.total_net_cents})")

        vat_net_sum = 0
        vat_tax_sum = 0
        for row in doc.vat_breakdown:
            expected_vat = round(row.net_cents * row.rate_pct / 100)
            if abs(row.vat_cents - expected_vat) > 1:
                errors.append(
                    f"VAT {row.rate_pct}% mismatch: {row.vat_cents} != {expected_vat}"
                )
            if row.net_cents + row.vat_cents != row.gross_cents:
                errors.append(f"VAT row gross mismatch at {row.rate_pct}%")
            vat_net_sum += row.net_cents
            vat_tax_sum += row.vat_cents

        if vat_net_sum != doc.total_net_cents:
            errors.append(f"VAT breakdown net sum ({vat_net_sum}) != total_net ({doc.total_net_cents})")
        if vat_tax_sum != doc.total_vat_cents:
            errors.append(f"VAT breakdown tax sum ({vat_tax_sum}) != total_vat ({doc.total_vat_cents})")
        if doc.total_net_cents + doc.total_vat_cents != doc.total_gross_cents:
            errors.append(
                f"total_net + total_vat ({doc.total_net_cents + doc.total_vat_cents}) != total_gross ({doc.total_gross_cents})"
            )
        if doc.reverse_charge and doc.total_vat_cents != 0:
            errors.append("Reverse charge invoice (§ 13b UStG) must have total_vat_cents == 0")

    elif isinstance(doc, KontoauszugDoc):
        if not validate_iban(doc.iban):
            errors.append(f"Invalid account IBAN checksum: {doc.iban}")
        txn_sum = sum(t.amount_cents for t in doc.transactions)
        expected_close = doc.opening_balance_cents + txn_sum
        if expected_close != doc.closing_balance_cents:
            errors.append(
                f"Balance reconciliation failed: {doc.opening_balance_cents} + {txn_sum} = "
                f"{expected_close} != {doc.closing_balance_cents}"
            )

    elif isinstance(doc, KassenbonDoc):
        item_sum = 0
        for idx, item in enumerate(doc.items, start=1):
            expected_gross = item.quantity * item.unit_price_cents
            if item.gross_cents != expected_gross:
                errors.append(f"Item {idx} gross mismatch: {item.gross_cents} != {expected_gross}")
            item_sum += item.gross_cents
        if item_sum != doc.total_gross_cents:
            errors.append(f"Sum of receipt items ({item_sum}) != total_gross ({doc.total_gross_cents})")

        vat_gross_sum = 0
        for row in doc.vat_breakdown:
            if row.net_cents + row.vat_cents != row.gross_cents:
                errors.append(f"Receipt VAT row mismatch at {row.rate_pct}%")
            vat_gross_sum += row.gross_cents
        if vat_gross_sum != doc.total_gross_cents:
            errors.append(
                f"Receipt VAT breakdown gross sum ({vat_gross_sum}) != total_gross ({doc.total_gross_cents})"
            )
        if doc.is_bewirtungsbeleg and doc.tip_cents is not None:
            expected_with_tip = doc.total_gross_cents + doc.tip_cents
            if doc.total_with_tip_cents != expected_with_tip:
                errors.append(
                    f"Bewirtungsbeleg total_with_tip ({doc.total_with_tip_cents}) != {expected_with_tip}"
                )

    elif isinstance(doc, LohnabrechnungDoc):
        if not validate_iban(doc.employee_iban):
            errors.append(f"Invalid employee IBAN checksum: {doc.employee_iban}")
        earn_sum = sum(e.amount_cents for e in doc.earnings)
        if earn_sum != doc.total_gross_cents:
            errors.append(f"Earnings sum ({earn_sum}) != total_gross ({doc.total_gross_cents})")
        tax_sum = doc.lohnsteuer_cents + doc.soli_cents + doc.kirchensteuer_cents
        if tax_sum != doc.total_taxes_cents:
            errors.append(f"Tax sum ({tax_sum}) != total_taxes ({doc.total_taxes_cents})")
        sv_sum = doc.kv_cents + doc.rv_cents + doc.av_cents + doc.pv_cents
        if sv_sum != doc.total_social_cents:
            errors.append(f"Social security sum ({sv_sum}) != total_social ({doc.total_social_cents})")
        expected_net = doc.total_gross_cents - doc.total_taxes_cents - doc.total_social_cents
        if expected_net != doc.net_payout_cents:
            errors.append(
                f"Payroll net reconciliation failed: {doc.total_gross_cents} - {doc.total_taxes_cents} - "
                f"{doc.total_social_cents} = {expected_net} != {doc.net_payout_cents}"
            )

    return errors


# ---------------------------------------------------------------------------
# Canonical Reference Markdown Renderer (for Markdown/Table OCR Evaluation)
# ---------------------------------------------------------------------------


def to_reference_markdown(doc: AccountingDoc) -> str:
    """Render ground truth into clean canonical German Markdown + tables."""
    if isinstance(doc, RechnungDoc):
        lines = [
            f"# {doc.vendor_name}",
            doc.vendor_address,
            "",
            f"**Empfänger:** {doc.customer_name}, {doc.customer_address}",
            "",
            f"## Rechnung Nr. {doc.invoice_number}",
            f"- Rechnungsdatum: {doc.issue_date}",
            f"- Leistungszeitraum: {doc.service_period}",
            "",
            "| Pos. | Beschreibung | Menge | Einheit | Einzelpreis (EUR) | MwSt. | Netto (EUR) |",
            "|---:|---|---:|---|---:|---:|---:|",
        ]
        for item in doc.line_items:
            lines.append(
                f"| {item.position} | {item.description} | {item.quantity} | {item.unit} | "
                f"{format_eur_de(item.unit_price_cents)} | {item.vat_rate_pct} % | "
                f"{format_eur_de(item.net_cents)} |"
            )
        lines.append("")
        lines.append("### Summen")
        cur = doc.currency or "EUR"
        for row in doc.vat_breakdown:
            lines.append(
                f"- Netto ({row.rate_pct} %): {format_eur_de(row.net_cents)} {cur} | "
                f"USt. {row.rate_pct} %: {format_eur_de(row.vat_cents)} {cur} | "
                f"Brutto: {format_eur_de(row.gross_cents)} {cur}"
            )
        lines.extend(
            [
                f"- **Gesamt Netto:** {format_eur_de(doc.total_net_cents)} {cur}",
                f"- **Gesamt USt.:** {format_eur_de(doc.total_vat_cents)} {cur}",
                f"- **Rechnungsbetrag Brutto:** {format_eur_de(doc.total_gross_cents)} {cur}",
            ]
        )
        if doc.reverse_charge:
            lines.append("- Hinweis: Steuerschuldnerschaft des Leistungsempfängers (§ 13b UStG).")
        if doc.skonto_note:
            lines.append(f"- Zahlungsbedingungen: {doc.skonto_note}")
        footer_lines: list[str] = []
        if doc.vendor_iban:
            footer_lines.append(
                f"Bankverbindung: IBAN {format_iban_grouped(doc.vendor_iban)} | BIC {doc.vendor_bic or ''}".rstrip()
            )
        tax_parts = []
        if doc.vendor_steuernummer:
            tax_parts.append(f"Steuernummer: {doc.vendor_steuernummer}")
        if doc.vendor_ust_id:
            tax_parts.append(f"USt-IdNr.: {doc.vendor_ust_id}")
        if tax_parts:
            footer_lines.append(" | ".join(tax_parts))
        if footer_lines:
            lines.append("")
            lines.extend(footer_lines)
        return "\n".join(lines) + "\n"

    if isinstance(doc, KontoauszugDoc):
        lines = [
            f"# {doc.bank_name} — Kontoauszug {doc.statement_number}",
            f"- Kontoinhaber: {doc.account_holder}",
            f"- IBAN: {format_iban_grouped(doc.iban)} | BIC: {doc.bic}",
            f"- Zeitraum: {doc.period_start} bis {doc.period_end}",
            f"- Alter Kontostand: {format_eur_de(doc.opening_balance_cents, show_currency=True)}",
            "",
            "| Buchung | Valuta | Empfänger / Auftraggeber | Verwendungszweck | Betrag (EUR) |",
            "|---|---|---|---|---:|",
        ]
        for tx in doc.transactions:
            purpose = " ".join(tx.purpose_lines)
            lines.append(
                f"| {tx.booking_date} | {tx.value_date} | {tx.counterparty} | {purpose} | "
                f"{format_eur_de(tx.amount_cents)} |"
            )
        lines.extend(
            [
                "",
                f"**Neuer Kontostand:** {format_eur_de(doc.closing_balance_cents, show_currency=True)}",
            ]
        )
        return "\n".join(lines) + "\n"

    if isinstance(doc, LohnabrechnungDoc):
        lines = [
            f"# Abrechnung der Brutto/Netto-Bezüge — {doc.payroll_month}",
            f"- Arbeitgeber: {doc.employer_name}, {doc.employer_address}",
            f"- Arbeitnehmer: {doc.employee_name} (Pers.-Nr.: {doc.personal_number})",
            f"- Steuerklasse: {doc.tax_class} | Steuer-ID: {doc.tax_id} | SV-Nr.: {doc.sv_number}",
            f"- Krankenkasse: {doc.health_insurer} | Auszahlung IBAN: {format_iban_grouped(doc.employee_iban)}",
            "",
            "| Lohnart | Bezeichnung | Betrag (EUR) |",
            "|---|---|---:|",
        ]
        for item in doc.earnings:
            lines.append(f"| {item.code} | {item.label} | {format_eur_de(item.amount_cents)} |")
        lines.extend(
            [
                "",
                f"**Gesamt-Brutto:** {format_eur_de(doc.total_gross_cents)} EUR",
                "",
                "| Abzug | Betrag (EUR) |",
                "|---|---:|",
                f"| Lohnsteuer | -{format_eur_de(doc.lohnsteuer_cents)} |",
                f"| Solidaritätszuschlag | -{format_eur_de(doc.soli_cents)} |",
                f"| Kirchensteuer | -{format_eur_de(doc.kirchensteuer_cents)} |",
                f"| **Steuerrechtliche Abzüge** | **-{format_eur_de(doc.total_taxes_cents)}** |",
                f"| Krankenversicherung (AN) | -{format_eur_de(doc.kv_cents)} |",
                f"| Rentenversicherung (AN) | -{format_eur_de(doc.rv_cents)} |",
                f"| Arbeitslosenversicherung (AN) | -{format_eur_de(doc.av_cents)} |",
                f"| Pflegeversicherung (AN) | -{format_eur_de(doc.pv_cents)} |",
                f"| **SV-rechtliche Abzüge** | **-{format_eur_de(doc.total_social_cents)}** |",
                "",
                f"**Auszahlungsbetrag (Netto):** {format_eur_de(doc.net_payout_cents)} EUR",
            ]
        )
        return "\n".join(lines) + "\n"

    if isinstance(doc, OtherDoc):
        lines = [
            f"# {doc.title}",
            f"- Kategorie: {doc.document_category}",
        ]
        if doc.issuer_name:
            lines.append(f"- Absender: {doc.issuer_name}")
        if doc.date:
            lines.append(f"- Datum: {doc.date}")
        lines.extend(["", doc.summary])
        return "\n".join(lines) + "\n"

    # KassenbonDoc
    lines = [
        f"# {doc.merchant_name}",
        doc.merchant_address,
        f"Steuer-ID: {doc.tax_id}",
        f"Datum: {doc.date} {doc.time} | Beleg-Nr.: {doc.receipt_number}",
        "",
        "| Artikel | Menge | Einzelpreis (EUR) | Gesamt (EUR) | MwSt. |",
        "|---|---:|---:|---:|---|",
    ]
    for item in doc.items:
        lines.append(
            f"| {item.description} | {item.quantity} | {format_eur_de(item.unit_price_cents)} | "
            f"{format_eur_de(item.gross_cents)} | {item.vat_code} ({item.vat_rate_pct} %) |"
        )
    lines.append("")
    lines.append(f"**SUMME EUR:** {format_eur_de(doc.total_gross_cents)}")
    lines.append(f"Zahlart: {doc.payment_method}")
    for row in doc.vat_breakdown:
        lines.append(
            f"- MwSt. {row.rate_pct} %: Netto {format_eur_de(row.net_cents)} | "
            f"Steuer {format_eur_de(row.vat_cents)} | Brutto {format_eur_de(row.gross_cents)}"
        )
    lines.append(f"TSE-Seriennummer: {doc.tse_serial}")
    if doc.is_bewirtungsbeleg:
        lines.extend(
            [
                "",
                "## Bewirtungsbeleg",
                f"- Trinkgeld: {format_eur_de(doc.tip_cents or 0)} EUR",
                f"- Gesamt inkl. Trinkgeld: {format_eur_de(doc.total_with_tip_cents or doc.total_gross_cents)} EUR",
                f"- Anlass: {doc.bewirtung_anlass or ''}",
                f"- Teilnehmer: {doc.bewirtung_teilnehmer or ''}",
            ]
        )
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# Compact Visible-Fields Accounting JSON (for Dual-Mode Extraction & Scoring)
# ---------------------------------------------------------------------------

_INTERNAL_META_KEYS = {"doc_id", "split", "template"}

# Totals-First JSON key ordering (eliminates max_tokens truncation before totals structurally!).
_TOTALS_FIRST_ORDER: dict[str, tuple[str, ...]] = {
    "rechnung": (
        "doc_type",
        "currency",
        "issue_date",
        "invoice_number",
        "vendor_name",
        "vendor_iban",
        "vendor_bic",
        "vendor_ust_id",
        "vendor_steuernummer",
        "total_net_cents",
        "total_vat_cents",
        "total_gross_cents",
        "reverse_charge",
        "vat_breakdown",
        "service_period",
        "vendor_address",
        "customer_name",
        "customer_address",
        "skonto_note",
        "line_items",
    ),
    "kassenbon": (
        "doc_type",
        "currency",
        "date",
        "time",
        "merchant_name",
        "is_bewirtungsbeleg",
        "total_gross_cents",
        "tip_cents",
        "total_with_tip_cents",
        "payment_method",
        "vat_breakdown",
        "receipt_number",
        "tax_id",
        "tse_serial",
        "merchant_address",
        "bewirtung_anlass",
        "bewirtung_teilnehmer",
        "items",
    ),
    "kontoauszug": (
        "doc_type",
        "currency",
        "bank_name",
        "account_holder",
        "iban",
        "bic",
        "statement_number",
        "period_start",
        "period_end",
        "opening_balance_cents",
        "closing_balance_cents",
        "transactions",
    ),
    "lohnabrechnung": (
        "doc_type",
        "currency",
        "employer_name",
        "employee_name",
        "payroll_month",
        "employee_iban",
        "total_gross_cents",
        "net_payout_cents",
        "total_taxes_cents",
        "total_social_cents",
        "lohnsteuer_cents",
        "soli_cents",
        "kirchensteuer_cents",
        "kv_cents",
        "rv_cents",
        "av_cents",
        "pv_cents",
        "employer_address",
        "personal_number",
        "tax_class",
        "tax_id",
        "sv_number",
        "health_insurer",
        "earnings",
    ),
    "other": (
        "doc_type",
        "document_category",
        "title",
        "issuer_name",
        "date",
        "summary",
    ),
}


def reorder_totals_first(raw: dict[str, object]) -> dict[str, object]:
    """Reorder any accounting JSON dict so header + totals ALWAYS precede line_items/transactions."""
    dt = str(raw.get("doc_type") or "")
    order = _TOTALS_FIRST_ORDER.get(dt)
    if not order:
        return dict(raw)
    ordered: dict[str, object] = {}
    for k in order:
        if k in raw:
            ordered[k] = raw[k]
    for k, v in raw.items():
        if k not in ordered:
            ordered[k] = v
    return ordered


def to_compact_accounting_json(doc: AccountingDoc) -> dict[str, object]:
    """Export only visible accounting fields in natural v6/v8 schema order (vat_breakdown BEFORE totals)."""
    raw = doc.model_dump()
    for k in _INTERNAL_META_KEYS:
        raw.pop(k, None)
    return raw


JSON_EXTRACTION_PROMPT = (
    "Extract this accounting document into ONE strict JSON object (valid JSON only, no markdown fences, "
    "exact integer minor currency units/cents for every `*_cents` field e.g. 520.00 -> 52000 and 10 EUR -> 1000, "
    "signed negative for debits/Soll/`-` on bank statements, exact 3-letter `currency` matching the document e.g. EUR/USD/GBP/CHF, "
    "IBAN uppercase without spaces, dates normalized to `DD.MM.YYYY`). "
    "RULES: (1) Restaurant/gastronomy bills, hospitality receipts, and Bewirtungsbelege (food/drinks, Tisch, Bedienung, Trinkgeld/Tip, "
    "or § 4 Abs. 5 EStG / Bewirtungsangaben — EVEN IF titled 'Rechnung' or taped as two strips onto A4) MUST use `doc_type: \"kassenbon\"` "
    "with `is_bewirtungsbeleg: true`, `tip_cents` (null if no tip shown), `total_with_tip_cents`, and `date` set to the MEAL/RECEIPT date "
    "(NEVER the later form signature date). "
    "(2) Non-receipt/non-invoice documents (Bilanz, Jahresabschluss, BWA, tax notices/Bescheide, IHK notices, hotel booking confirmations, "
    "letters, reminders/Mahnungen, contracts) MUST use `doc_type: \"other\"` and NEVER invent invoice totals. "
    "(3) Corporate credit-card monthly statements ('Kreditkartenabrechnung', 'Alter Saldo', 'Neuer Saldo') MUST use `doc_type: \"kontoauszug\"`, NEVER `rechnung`. "
    "(4) SaaS receipts, Gutschriften, marketplace invoices, and § 19 UStG / reverse-charge invoices MUST use `doc_type: \"rechnung\"` (NEVER `kassenbon`); "
    "when VAT/Tax is 0.00, reverse charge, or § 19 UStG Kleinunternehmer, set `total_vat_cents: 0`, `total_net_cents == total_gross_cents`, and `vat_breakdown` with `rate_pct: 0, vat_cents: 0`.\n"
    "Use ONLY the schema matching `doc_type`:\n"
    '- rechnung: {"doc_type":"rechnung","invoice_number","issue_date","service_period","vendor_name","vendor_address",'
    '"vendor_ust_id","vendor_steuernummer","vendor_iban","vendor_bic","customer_name","customer_address","reverse_charge","skonto_note",'
    '"line_items":[{"position","description","quantity","unit","unit_price_cents","vat_rate_pct","net_cents"}],'
    '"vat_breakdown":[{"rate_pct","net_cents","vat_cents","gross_cents"}],"total_net_cents","total_vat_cents","total_gross_cents","currency"}\n'
    '- kontoauszug: {"doc_type":"kontoauszug","bank_name","account_holder","iban","bic","statement_number","period_start","period_end",'
    '"opening_balance_cents","closing_balance_cents","transactions":[{"booking_date","value_date","counterparty","purpose_lines":[...],"amount_cents"}],"currency"}\n'
    '- kassenbon: {"doc_type":"kassenbon","merchant_name","merchant_address","tax_id","date","time","receipt_number","tse_serial",'
    '"items":[{"description","quantity","unit_price_cents","gross_cents","vat_rate_pct","vat_code"}],'
    '"vat_breakdown":[{"rate_pct","net_cents","vat_cents","gross_cents"}],"total_gross_cents","payment_method","is_bewirtungsbeleg",'
    '"tip_cents","total_with_tip_cents","bewirtung_anlass","bewirtung_teilnehmer","currency"}\n'
    '- lohnabrechnung: {"doc_type":"lohnabrechnung","employer_name","employer_address","employee_name","personal_number","payroll_month",'
    '"tax_class","tax_id","sv_number","health_insurer","employee_iban","earnings":[{"code","label","amount_cents"}],'
    '"total_gross_cents","lohnsteuer_cents","soli_cents","kirchensteuer_cents","total_taxes_cents",'
    '"kv_cents","rv_cents","av_cents","pv_cents","total_social_cents","net_payout_cents","currency"}\n'
    '- other: {"doc_type":"other","document_category","title","issuer_name","date","summary"}'
)

