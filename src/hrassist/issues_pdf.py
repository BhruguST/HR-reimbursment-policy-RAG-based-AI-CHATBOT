"""Generate a publication-grade, multi-page executive PDF (and matching Markdown mirror)
of all quality issues, user complaints, root causes, fixes, and open items from
reports/quality_issues.json.

Uses per-block exact-height measurement with PyMuPDF Story so:
  - No issue card ever splits mid-card across pages
  - No category heading is orphaned at the bottom of a page
  - No table thead repeats or leaks artifacts across page breaks.

Usage:
    .venv/Scripts/python.exe -m hrassist.issues_pdf
    # or: make issues-pdf
"""
from __future__ import annotations

import html
import json
from collections import OrderedDict
from datetime import datetime
from pathlib import Path

import pymupdf

from . import config

JSON_PATH = config.ROOT / "reports" / "quality_issues.json"
PDF_PATH = config.ROOT / "reports" / "QUALITY_ISSUES_LOG.pdf"
MD_PATH = config.ROOT / "reports" / "QUALITY_ISSUES_LOG.md"

COMMON_CSS = """
  * { box-sizing: border-box; }
  body {
    font-family: Helvetica, Arial, sans-serif;
    font-size: 9pt;
    line-height: 1.4;
    color: #1e293b;
    margin: 0;
    padding: 0;
  }
  .banner {
    background-color: #0f172a;
    color: #f8fafc;
    padding: 15px 18px;
    border-bottom: 4px solid #f97316;
  }
  .banner-kicker {
    font-size: 7.8pt;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    color: #fb923c;
    font-weight: bold;
    margin: 0 0 3px 0;
  }
  .banner-title {
    font-size: 16pt;
    font-weight: bold;
    color: #ffffff;
    margin: 0 0 5px 0;
  }
  .banner-sub {
    font-size: 8.2pt;
    color: #cbd5e1;
    margin: 0;
  }
  .note-box {
    background-color: #f8fafc;
    border-left: 3.5px solid #7c3aed;
    padding: 7px 11px;
    font-size: 8.3pt;
    color: #334155;
  }
  .kpi-tbl {
    width: 100%;
    border-collapse: separate;
    border-spacing: 6px 0;
  }
  .kpi-cell {
    width: 25%;
    background-color: #f1f5f9;
    border: 1px solid #cbd5e1;
    padding: 7px 8px;
    text-align: center;
  }
  .kpi-num {
    font-size: 14.5pt;
    font-weight: bold;
    color: #0f172a;
    margin: 0;
  }
  .kpi-num-green { color: #047857; }
  .kpi-num-amber { color: #b45309; }
  .kpi-num-red { color: #b91c1c; }
  .kpi-lbl {
    font-size: 7.2pt;
    text-transform: uppercase;
    color: #475569;
    margin: 2px 0 0 0;
    font-weight: bold;
  }
  .sec-h {
    font-size: 11pt;
    font-weight: bold;
    color: #0f172a;
    border-bottom: 1.5px solid #cbd5e1;
    padding-bottom: 3px;
    margin: 0;
  }
  .sec-count {
    font-size: 8pt;
    font-weight: normal;
    color: #64748b;
  }
  .lead {
    margin: 0 0 6px 0;
    color: #334155;
    font-size: 8.4pt;
  }
  .summary-tbl {
    width: 100%;
    border-collapse: collapse;
    font-size: 7.8pt;
    line-height: 1.32;
  }
  .summary-tbl th {
    background-color: #1e293b;
    color: #ffffff;
    text-align: left;
    padding: 5px 6px;
    font-weight: bold;
    border: 1px solid #1e293b;
  }
  .summary-tbl td {
    padding: 4px 6px;
    border: 1px solid #cbd5e1;
    vertical-align: top;
  }
  .summary-tbl tr.alt td {
    background-color: #f8fafc;
  }
  .card {
    border: 1px solid #cbd5e1;
    border-left: 4px solid #059669;
    background-color: #ffffff;
    padding: 8px 11px;
  }
  .card-open {
    border-left: 4px solid #d97706;
    background-color: #fffbeb;
  }
  .card-head {
    border-bottom: 1px solid #e2e8f0;
    padding-bottom: 4px;
    margin-bottom: 5px;
  }
  .card-id {
    font-family: Courier, monospace;
    font-size: 8.4pt;
    font-weight: bold;
    color: #ffffff;
    background-color: #0f172a;
    padding: 1px 5px;
  }
  .card-title {
    font-size: 9.4pt;
    font-weight: bold;
    color: #0f172a;
  }
  .card-meta {
    font-size: 7.6pt;
    color: #475569;
    margin-top: 3px;
  }
  .field {
    margin: 0 0 3.5px 0;
    font-size: 8.3pt;
    color: #1e293b;
  }
  .last-field {
    margin-bottom: 0;
  }
  .lbl {
    font-weight: bold;
    color: #0f172a;
  }
  code {
    font-family: Courier, monospace;
    font-size: 7.6pt;
    background-color: #f1f5f9;
    color: #334155;
    padding: 1px 3px;
  }
  .badge {
    font-size: 7pt;
    font-weight: bold;
    padding: 1px 4px;
  }
  .badge-resolved { background-color: #d1fae5; color: #065f46; }
  .badge-open { background-color: #fef3c7; color: #92400e; }
  .badge-partial { background-color: #e0f2fe; color: #075985; }
  .sev-critical { background-color: #fee2e2; color: #991b1b; }
  .sev-high { background-color: #ffedd5; color: #9a3412; }
  .sev-medium { background-color: #fef9c3; color: #854d0e; }
  .sev-low { background-color: #e2e8f0; color: #334155; }
"""


def _esc(val: object) -> str:
    return html.escape(str(val or ""), quote=True)


def _status_badge(status: str) -> str:
    s = status.strip().lower()
    cls = "badge-resolved" if s == "resolved" else ("badge-partial" if "partial" in s else "badge-open")
    return f'<span class="badge {cls}">{_esc(status.upper())}</span>'


def _sev_badge(sev: str) -> str:
    s = sev.strip().lower()
    cls = (
        "sev-critical"
        if s == "critical"
        else ("sev-high" if s == "high" else ("sev-medium" if s == "medium" else "sev-low"))
    )
    return f'<span class="badge {cls}">{_esc(sev)}</span>'


def _wrap_block(body_html: str) -> str:
    return f"<!doctype html><html><head><meta charset='utf-8'/><style>{COMMON_CSS}</style></head><body>{body_html}</body></html>"


def _measure_height(body_html: str, width: float) -> float:
    """Measure the exact rendered height of a single HTML block at `width`."""
    story = pymupdf.Story(html=_wrap_block(body_html))
    _, filled = story.place(pymupdf.Rect(0, 0, width, 10000))
    return float(pymupdf.Rect(filled).height)


def _draw_block(page: pymupdf.Page, body_html: str, x: float, y: float, width: float, height: float) -> None:
    """Draw a measured HTML block cleanly onto `page` at (x, y)."""
    rect = pymupdf.Rect(x, y, x + width, y + height + 2)
    page.insert_htmlbox(rect, _wrap_block(body_html))


def _render_card_html(item: dict) -> str:
    files_str = ", ".join(item.get("affected_files", [])) or "—"
    is_open = item.get("status", "").lower() != "resolved"
    card_cls = "card card-open" if is_open else "card"
    res_label = "Status &amp; Planned Next Fix" if is_open else "Resolution"
    return (
        f'<div class="{card_cls}">'
        '<div class="card-head">'
        f'<span class="card-id">{_esc(item["id"])}</span> '
        f'<span class="card-title">{_esc(item["title"])}</span>'
        f'<div class="card-meta">Logged: {_esc(item.get("date_logged", ""))} &nbsp;|&nbsp; '
        f'Severity: {_sev_badge(item["severity"])} &nbsp;|&nbsp; '
        f'Status: {_status_badge(item["status"])}</div>'
        "</div>"
        f'<p class="field"><span class="lbl">User Complaint / Trigger:</span> {_esc(item["user_complaint"])}</p>'
        f'<p class="field"><span class="lbl">Root Cause:</span> {_esc(item["root_cause"])}</p>'
        f'<p class="field"><span class="lbl">{res_label}:</span> {_esc(item["resolution_or_plan"])}</p>'
        f'<p class="field"><span class="lbl">Affected Files:</span> <code>{_esc(files_str)}</code></p>'
        f'<p class="field last-field"><span class="lbl">Verification:</span> {_esc(item["verification"])}</p>'
        "</div>"
    )


def build_markdown(data: dict) -> str:
    issues: list[dict] = data.get("issues", [])
    total = len(issues)
    resolved = sum(1 for i in issues if i.get("status", "").lower() == "resolved")
    open_cnt = total - resolved

    lines = [
        f"# {data.get('document_title', 'Quality Issues & User Complaints Log')}",
        "",
        f"**Project:** {data.get('project')} · **Last Updated:** `{data.get('last_updated')}` · **Total:** `{total}` (`{resolved}` Resolved, `{open_cnt}` Open)",
        "",
        f"> {data.get('note', '')}",
        "",
        "## Issue Index",
        "",
        "| ID | Category | Issue | Severity | Status |",
        "|---|---|---|---|---|",
    ]
    for i in issues:
        lines.append(f"| **{i['id']}** | {i['category']} | {i['title']} | {i['severity']} | **{i['status']}** |")

    grouped: OrderedDict[str, list[dict]] = OrderedDict()
    for i in issues:
        grouped.setdefault(i["category"], []).append(i)

    for idx, (cat, items) in enumerate(grouped.items(), 1):
        lines.extend(["", f"## {idx}. {cat}", ""])
        for i in items:
            res_lbl = "Status & Planned Next Fix" if i["status"].lower() != "resolved" else "Resolution"
            lines.extend([
                f"### {i['id']} — {i['title']}",
                f"- **Logged:** `{i.get('date_logged', '')}` · **Severity:** `{i['severity']}` · **Status:** **{i['status']}**",
                f"- **User Complaint / Trigger:** {i['user_complaint']}",
                f"- **Root Cause:** {i['root_cause']}",
                f"- **{res_lbl}:** {i['resolution_or_plan']}",
                f"- **Affected Files:** {', '.join(f'`{f}`' for f in i.get('affected_files', []))}",
                f"- **Verification:** {i['verification']}",
                "",
            ])
    return "\n".join(lines).strip() + "\n"


def generate(json_path: Path = JSON_PATH, pdf_path: Path = PDF_PATH, md_path: Path = MD_PATH) -> tuple[Path, Path, int]:
    data = json.loads(json_path.read_text(encoding="utf-8"))
    issues: list[dict] = data.get("issues", [])
    total = len(issues)
    resolved = sum(1 for i in issues if i.get("status", "").lower() == "resolved")
    open_cnt = total - resolved
    high_crit = sum(1 for i in issues if i.get("severity", "").lower() in ("critical", "high"))

    # Write matching Markdown mirror
    md_path.write_text(build_markdown(data), encoding="utf-8")

    # Build crisp paginated A4 PDF with exact per-block placement (zero split cards, zero table artifacts)
    page_rect = pymupdf.paper_rect("a4")
    margin_x = 34.0
    margin_top = 32.0
    margin_bottom = 42.0
    content_w = page_rect.width - 2 * margin_x
    max_y = page_rect.height - margin_bottom

    doc = pymupdf.open()
    page = doc.new_page(width=page_rect.width, height=page_rect.height)
    cursor_y = margin_top

    def new_page():
        nonlocal page, cursor_y
        page = doc.new_page(width=page_rect.width, height=page_rect.height)
        cursor_y = margin_top

    def place_block(body_html: str, gap_after: float = 8.0, min_follow_h: float = 0.0):
        nonlocal cursor_y
        h = _measure_height(body_html, content_w)
        if cursor_y > margin_top and (cursor_y + h + min_follow_h) > max_y:
            new_page()
        _draw_block(page, body_html, margin_x, cursor_y, content_w, h)
        cursor_y += h + gap_after

    policies = ", ".join(data.get("active_policy_versions", []))
    updated = data.get("last_updated", datetime.now().strftime("%Y-%m-%d"))
    note_clean = _esc(data.get("note", "")).replace("`make issues-pdf`", "<code>make issues-pdf</code>")

    # 1. Header Banner + Living Register Note + KPI Strip
    banner_html = (
        '<div class="banner">'
        f'<p class="banner-kicker">{_esc(data.get("project", "Galent HR Assistant"))}</p>'
        f'<h1 class="banner-title">{_esc(data.get("document_title", "Quality Issues & User Complaints Log"))}</h1>'
        f'<p class="banner-sub">Log Version {_esc(data.get("version", "1.0"))} &nbsp;·&nbsp; '
        f'Last Updated: {_esc(updated)} &nbsp;·&nbsp; Active Policies: {_esc(policies)} &nbsp;·&nbsp; '
        'Source: reports/quality_issues.json</p>'
        "</div>"
    )
    place_block(banner_html, gap_after=10)

    place_block(f'<div class="note-box"><b>Living Quality Register:</b> {note_clean}</div>', gap_after=10)

    kpi_html = (
        '<table class="kpi-tbl"><tr>'
        f'<td class="kpi-cell"><p class="kpi-num">{total}</p><p class="kpi-lbl">Total Issues Logged</p></td>'
        f'<td class="kpi-cell"><p class="kpi-num kpi-num-green">{resolved}</p><p class="kpi-lbl">Resolved &amp; Verified</p></td>'
        f'<td class="kpi-cell"><p class="kpi-num kpi-num-amber">{open_cnt}</p><p class="kpi-lbl">Open / Tracked</p></td>'
        f'<td class="kpi-cell"><p class="kpi-num kpi-num-red">{high_crit}</p><p class="kpi-lbl">High &amp; Critical</p></td>'
        "</tr></table>"
    )
    place_block(kpi_html, gap_after=12)

    # 2. Executive Issue Index — auto-chunked into clean non-splitting page tables
    index_hdr = '<h2 class="sec-h">Executive Issue Index</h2>'
    idx_thead = (
        '<thead><tr>'
        '<th style="width:9%">ID</th>'
        '<th style="width:23%">Category</th>'
        '<th style="width:45%">Quality Issue / User Complaint</th>'
        '<th style="width:10%">Severity</th>'
        '<th style="width:13%">Status</th>'
        "</tr></thead>"
    )

    def _build_index_tbl(rows_subset: list[dict]) -> str:
        trs = []
        for ri, item in enumerate(rows_subset):
            alt = ' class="alt"' if ri % 2 == 1 else ""
            trs.append(
                f"<tr{alt}>"
                f'<td style="width:9%"><b>{_esc(item["id"])}</b></td>'
                f'<td style="width:23%">{_esc(item["category"])}</td>'
                f'<td style="width:45%">{_esc(item["title"])}</td>'
                f'<td style="width:10%">{_sev_badge(item["severity"])}</td>'
                f'<td style="width:13%">{_status_badge(item["status"])}</td>'
                "</tr>"
            )
        return f'<table class="summary-tbl">{idx_thead}<tbody>{"".join(trs)}</tbody></table>'

    # Fit as many rows as cleanly possible on current page, then continue cleanly on next page with fresh header
    remaining = list(issues)
    first_chunk = True
    while remaining:
        hdr_html = index_hdr if first_chunk else '<h2 class="sec-h">Executive Issue Index <span class="sec-count">(continued)</span></h2>'
        hdr_h = _measure_height(hdr_html, content_w)
        avail = max_y - cursor_y - hdr_h - 8
        take = 0
        for k in range(1, len(remaining) + 1):
            if _measure_height(_build_index_tbl(remaining[:k]), content_w) <= avail:
                take = k
            else:
                break
        if take == 0:
            new_page()
            continue
        place_block(hdr_html, gap_after=6)
        place_block(_build_index_tbl(remaining[:take]), gap_after=12)
        remaining = remaining[take:]
        first_chunk = False

    # 3. Open & Tracked Quality Backlog
    open_items = [i for i in issues if i.get("status", "").lower() != "resolved"]
    if open_items:
        open_hdr = (
            '<h2 class="sec-h">Open &amp; Tracked Quality Backlog</h2>'
            '<p class="lead" style="margin-top:5px;">The following user-reported quality gaps are actively documented and tracked for upcoming fixes:</p>'
        )
        open_trs = []
        for ri, i in enumerate(open_items):
            alt = ' class="alt"' if ri % 2 == 1 else ""
            open_trs.append(
                f"<tr{alt}>"
                f'<td style="width:10%"><b>{_esc(i["id"])}</b></td>'
                f'<td style="width:26%">{_esc(i["title"])}</td>'
                f'<td style="width:11%">{_sev_badge(i["severity"])}</td>'
                f'<td style="width:53%">{_esc(i["resolution_or_plan"])}</td>'
                "</tr>"
            )
        open_tbl = (
            '<table class="summary-tbl">'
            '<thead><tr>'
            '<th style="width:10%">ID</th>'
            '<th style="width:26%">Issue</th>'
            '<th style="width:11%">Severity</th>'
            '<th style="width:53%">Status &amp; Planned Next Action</th>'
            "</tr></thead>"
            f'<tbody>{"".join(open_trs)}</tbody>'
            "</table>"
        )
        open_tbl_h = _measure_height(open_tbl, content_w)
        place_block(open_hdr, gap_after=4, min_follow_h=open_tbl_h + 4)
        place_block(open_tbl, gap_after=14)

    # 4. Detailed Issue Cards grouped by Category (never orphan heading, never split a card)
    grouped: OrderedDict[str, list[dict]] = OrderedDict()
    for item in issues:
        grouped.setdefault(item["category"], []).append(item)

    for cat_idx, (cat_name, items) in enumerate(grouped.items(), 1):
        cat_resolved = sum(1 for i in items if i.get("status", "").lower() == "resolved")
        cat_open = len(items) - cat_resolved
        sec_hdr = (
            f'<h2 class="sec-h">{cat_idx}. {_esc(cat_name)} '
            f'<span class="sec-count">({len(items)} total · {cat_resolved} resolved · {cat_open} open)</span></h2>'
        )
        first_card_html = _render_card_html(items[0])
        first_card_h = _measure_height(first_card_html, content_w)
        place_block(sec_hdr, gap_after=7, min_follow_h=first_card_h + 7)
        for item in items:
            place_block(_render_card_html(item), gap_after=9)
        cursor_y += 4

    # 5. Stamp clean running footer + Page X of Y on every page
    n_pages = len(doc)
    for pno, pg in enumerate(doc, 1):
        y = page_rect.height - 20
        pg.draw_line(
            pymupdf.Point(margin_x, y - 10),
            pymupdf.Point(page_rect.width - margin_x, y - 10),
            color=(0.80, 0.84, 0.88),
            width=0.6,
        )
        pg.insert_text(
            pymupdf.Point(margin_x, y),
            f"Galent HR Assistant (CODERED'26) — Quality Issues & User Complaints Log  |  Updated {updated}",
            fontsize=7.5,
            fontname="helv",
            color=(0.39, 0.45, 0.55),
        )
        pg_lbl = f"Page {pno} of {n_pages}"
        tw = pymupdf.get_text_length(pg_lbl, fontname="helv", fontsize=7.5)
        pg.insert_text(
            pymupdf.Point(page_rect.width - margin_x - tw, y),
            pg_lbl,
            fontsize=7.5,
            fontname="helv",
            color=(0.39, 0.45, 0.55),
        )

    pdf_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(pdf_path), garbage=4, deflate=True)
    doc.close()

    return pdf_path, md_path, n_pages


if __name__ == "__main__":
    p_pdf, p_md, pages = generate()
    print(f"Generated {p_pdf} ({pages} pages) and {p_md}")
