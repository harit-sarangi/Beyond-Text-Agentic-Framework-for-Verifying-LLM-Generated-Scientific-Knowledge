import os
import re
import html
import logging
from typing import Dict, Any, List, Optional
from datetime import datetime
from src.models.pipeline_trace import DocumentPipelineTrace, QueryPipelineTrace, CitationTrace

logger = logging.getLogger(__name__)

class ReportRenderer:
    """
    Renders structured pipeline traces into:
    1. Rich JSON representation (pipeline_trace.json) for automated benchmarking.
    2. Visually stunning, thesis-ready HTML reports following the Progressive Disclosure
       principle (Scan -> Drill -> Inspect) with multimodal evidence rendering (tables, images,
       spans), side-by-side golden truth comparison, 3-way resource matching, and Stage 4 audit trails.
    """

    @staticmethod
    def save_pipeline_trace(trace: DocumentPipelineTrace, output_dir: str):
        os.makedirs(output_dir, exist_ok=True)
        json_path = os.path.join(output_dir, "pipeline_trace.json")
        try:
            with open(json_path, "w", encoding="utf-8") as f:
                f.write(trace.model_dump_json(indent=2))
            logger.info("Saved complete pipeline trace: %s", json_path)
        except Exception as e:
            logger.error("Failed saving pipeline trace JSON: %s", e)

    @staticmethod
    def _md_table_to_html(raw_md: str) -> str:
        """Converts raw markdown table text into styled HTML table."""
        if not raw_md or "|" not in raw_md:
            return f"<pre style='margin:0;font-size:11px;color:#94a3b8;white-space:pre-wrap;'>{html.escape(raw_md or '')}</pre>"
        
        lines = [l.strip() for l in raw_md.strip().split("\n") if l.strip()]
        if len(lines) < 2:
            return f"<pre style='margin:0;font-size:11px;color:#94a3b8;'>{html.escape(raw_md)}</pre>"

        html_out = ["<div style='overflow-x:auto;'><table class='inner-table'>"]
        header_parsed = False

        for idx, line in enumerate(lines):
            # Check if this is a separator line (|---|---|)
            if re.match(r"^\|?[\s\:\-\|]+\|?$", line):
                header_parsed = True
                continue
            
            cells = [c.strip() for c in line.strip("|").split("|")]
            if not header_parsed and idx == 0:
                html_out.append("<thead><tr>")
                for cell in cells:
                    html_out.append(f"<th>{html.escape(cell)}</th>")
                html_out.append("</tr></thead><tbody>")
            else:
                html_out.append("<tr>")
                for cell in cells:
                    html_out.append(f"<td>{html.escape(cell)}</td>")
                html_out.append("</tr>")
        
        if header_parsed:
            html_out.append("</tbody>")
        html_out.append("</table></div>")
        return "".join(html_out)

    @staticmethod
    def _highlight_citations(text: str) -> str:
        """Highlights provenance citation tags [tbl_...], [img_...], [txt_...] with badges."""
        if not text:
            return ""
        escaped = html.escape(text)
        
        def replace_tag(match):
            tag = match.group(1)
            if tag.startswith("tbl_"):
                bg, border, icon = "#064e3b", "#059669", "📊 "
            elif tag.startswith("img_"):
                bg, border, icon = "#431407", "#ea580c", "🖼️ "
            elif tag.startswith("txt_"):
                bg, border, icon = "#1e1b4b", "#6366f1", "📄 "
            else:
                bg, border, icon = "#1e293b", "#475569", "🏷️ "
            return f"<span class='citation-tag' style='background:{bg};border-color:{border};'>{icon}[{tag}]</span>"

        return re.sub(r"\[(tbl_[^\]]+|img_[^\]]+|txt_[^\]]+)\]", replace_tag, escaped)

    @staticmethod
    def _get_relative_path(target_path: Optional[str], from_dir: str) -> Optional[str]:
        if not target_path:
            return None
        try:
            rel = os.path.relpath(target_path, from_dir)
            return rel.replace("\\", "/")
        except Exception:
            return target_path.replace("\\", "/")

    @classmethod
    def render_html_report(cls, trace: DocumentPipelineTrace, output_path: str):
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        report_dir = os.path.dirname(output_path)

        query_cards_html = []
        for q_idx, q in enumerate(trace.queries, 1):
            # 1. Stage 4 Audit Status Styling
            audit_status = q.audit_status or "PASS"
            if audit_status == "PASS":
                audit_badge = "<span class='status-pill status-pass'>✓ Stage 4 Audit: PASS</span>"
            elif audit_status == "PARTIAL_PASS":
                audit_badge = "<span class='status-pill status-warn'>⚠ Stage 4 Audit: PARTIAL PASS</span>"
            else:
                audit_badge = "<span class='status-pill status-fail'>✗ Stage 4 Audit: FAIL</span>"

            # 2. Resource Matching 3-Way Widget (Mentor Requirement)
            rm = q.resource_matching
            rm_html = ""
            if rm:
                exp_mod = (rm.expected_modality or "UNSPECIFIED").upper()
                cited_mods = ", ".join(m.upper() for m in rm.cited_modalities) if rm.cited_modalities else "NONE"
                is_correct = (rm.status == "CORRECT") or rm.modality_match
                verdict_color = "#10b981" if is_correct else "#f43f5e"
                verdict_text = "✓ CORRECT MODALITY MATCH" if is_correct else f"⚠ {rm.status}"

                rm_html = f"""
                <div class="rm-container">
                    <div class="rm-header">3-Way Provenance & Resource Matching Alignment</div>
                    <div class="rm-grid">
                        <div class="rm-col">
                            <span class="rm-label">1. Expected Modality (GT)</span>
                            <span class="rm-val" style="color:#38bdf8;">📌 {exp_mod}</span>
                        </div>
                        <div class="rm-arrow">➔</div>
                        <div class="rm-col">
                            <span class="rm-label">2. LLM Cited Modalities</span>
                            <span class="rm-val" style="color:#c084fc;">🔍 {cited_mods}</span>
                        </div>
                        <div class="rm-arrow">➔</div>
                        <div class="rm-col">
                            <span class="rm-label">3. Resource Verdict</span>
                            <span class="rm-val" style="color:{verdict_color};">{verdict_text}</span>
                        </div>
                    </div>
                </div>
                """

            # 3. Dual-Pane Answer vs Golden Ground Truth (Reference-Based Comparison)
            highlighted_pred = cls._highlight_citations(q.answer)
            if q.ground_truth:
                answer_section = f"""
                <div class="dual-pane-grid">
                    <div class="pane-box">
                        <div class="pane-header" style="color:#38bdf8;">
                            <span>🤖 Agent Verified Synthesis</span>
                            <span style="font-size:11px;color:#94a3b8;">Stage 3 Output</span>
                        </div>
                        <div class="pane-content">{highlighted_pred}</div>
                    </div>
                    <div class="pane-box" style="border-color:#059669;background:#062319;">
                        <div class="pane-header" style="color:#34d399;">
                            <span>🎯 Author Golden Ground Truth</span>
                            <span style="font-size:11px;color:#a7f3d0;">Verified Benchmark Target</span>
                        </div>
                        <div class="pane-content" style="color:#e2e8f0;">{html.escape(q.ground_truth)}</div>
                    </div>
                </div>
                """
            else:
                answer_section = f"""
                <div class="pane-box">
                    <div class="pane-header" style="color:#38bdf8;">
                        <span>🤖 Agent Verified Synthesis</span>
                        <span style="font-size:11px;color:#94a3b8;">Reference-Free Exploration</span>
                    </div>
                    <div class="pane-content">{highlighted_pred}</div>
                </div>
                """

            # 4. Multimodal Evidence Gallery (Rendered Tables, Image Cards, Text Spans)
            evidence_cards = []
            for ev in q.cited_evidence:
                status_badge = "<span class='tag-grounded'>✓ Grounded</span>" if ev.status == "GROUNDED" else "<span class='tag-ungrounded'>✗ Ungrounded</span>"
                mod_upper = ev.modality.upper()
                bbox_str = f"[{', '.join(str(round(x, 1)) for x in ev.bbox)}]" if ev.bbox else "N/A"
                page_str = f"Page {ev.page}" if ev.page else "Unknown Page"

                # Modality specific rendering
                if ev.modality == "table":
                    preview_content = f"""
                    <details style="margin-top:8px;">
                        <summary class="details-summary">📊 View Rendered Table Data Grid</summary>
                        <div style="margin-top:6px;">{cls._md_table_to_html(ev.text_span)}</div>
                    </details>
                    """
                elif ev.modality == "image":
                    rel_img = cls._get_relative_path(ev.file_path, report_dir)
                    img_elem = f"<div style='margin-top:8px;'><a href='{rel_img}' target='_blank'><img src='{rel_img}' alt='{ev.asset_id}' style='max-height:180px;border-radius:6px;border:1px solid #334155;background:#000;' onerror=\"this.style.display='none'\"/></a><div style='font-size:11px;color:#94a3b8;margin-top:4px;'>Click thumbnail to view full image</div></div>" if rel_img else ""
                    caption_block = f"<div style='font-size:12px;color:#cbd5e1;margin-top:6px;'><strong>Caption:</strong> {html.escape(ev.text_span[:250])}</div>" if ev.text_span else ""
                    preview_content = f"{img_elem}{caption_block}"
                else: # text
                    preview_content = f"""
                    <div class="quote-block">
                        <div style="color:#94a3b8;font-size:11px;margin-bottom:4px;">Spatial BBox: <code>{bbox_str}</code></div>
                        <div style="color:#cbd5e1;font-size:12px;line-height:1.5;">"{html.escape(ev.text_span[:400])}{'...' if len(ev.text_span) > 400 else ''}"</div>
                    </div>
                    """

                evidence_cards.append(f"""
                <div class="ev-item">
                    <div class="ev-header">
                        <div style="display:flex;align-items:center;gap:8px;">
                            <strong style="color:#f8fafc;font-family:monospace;">[{ev.asset_id}]</strong>
                            <span class="mod-pill mod-{ev.modality.lower()}">{mod_upper}</span>
                            <span style="font-size:11px;color:#94a3b8;">{page_str}</span>
                        </div>
                        {status_badge}
                    </div>
                    {preview_content}
                </div>
                """)

            evidence_section = "".join(evidence_cards) if evidence_cards else "<div style='color:#64748b;font-size:13px;padding:12px;text-align:center;'>No explicit multimodal evidence cited for this query.</div>"

            # 5. Stage 4 Audit Feedback / Iteration Details
            audit_feedback_html = ""
            if q.audit_feedback:
                audit_feedback_html = f"""
                <div class="audit-feedback-box">
                    <strong>🔄 Stage 4 Self-Correction Feedback:</strong>
                    <div style="margin-top:4px;color:#fde047;font-size:12px;">{html.escape(q.audit_feedback)}</div>
                </div>
                """

            # 6. Per-Query Metrics Pills
            metric_pills = []
            for k, v in q.metrics.items():
                clean_k = k.replace("_", " ").title()
                metric_pills.append(f"<div class='metric-pill-item'><span class='metric-k'>{clean_k}</span><span class='metric-v'>{v}</span></div>")
            metrics_display = "".join(metric_pills) if metric_pills else "<span style='color:#64748b;'>No metrics available</span>"

            # Assemble Query Card
            query_cards_html.append(f"""
            <div class="query-card" id="q_{q.query_id}">
                <div class="query-top-bar">
                    <div style="display:flex;align-items:center;gap:10px;">
                        <span class="badge-qid">Q{q_idx}: {q.query_id}</span>
                        <span style="font-size:15px;font-weight:600;color:#f1f5f9;">{html.escape(q.question)}</span>
                    </div>
                    {audit_badge}
                </div>

                <!-- Progressive Disclosure: Stage 3 Reasoning Trajectory -->
                <details class="reasoning-details">
                    <summary class="reasoning-summary">
                        <span>🧠 View Agentic Reasoning Flow & Synthesis Trajectory (Stage 3)</span>
                        <span style="font-size:11px;color:#38bdf8;">Click to expand</span>
                    </summary>
                    <div class="reasoning-body">{html.escape(q.reasoning_trajectory or 'Direct derivation from retrieved multimodal evidence.')}</div>
                </details>

                <!-- Dual-Pane Answer View -->
                <div style="margin-top:16px;">
                    {answer_section}
                </div>

                <!-- 3-Way Resource Matching Widget -->
                {rm_html}

                <!-- Stage 4 Audit Feedback if triggered -->
                {audit_feedback_html}

                <!-- Multimodal Evidence Gallery -->
                <div style="margin-top:16px;">
                    <div class="section-title">Cited Multimodal Evidence & Localization Proof ({len(q.cited_evidence)} assets)</div>
                    <div class="ev-gallery">
                        {evidence_section}
                    </div>
                </div>

                <!-- Per-Query Evaluation Metrics -->
                <div style="margin-top:16px;">
                    <div class="section-title">Evaluated Performance Metrics</div>
                    <div class="metrics-grid">
                        {metrics_display}
                    </div>
                </div>
            </div>
            """)

        # Calculate quick document summary
        total_queries = len(trace.queries)
        total_citations = sum(len(q.cited_evidence) for q in trace.queries)
        grounded_citations = sum(sum(1 for ev in q.cited_evidence if ev.status == "GROUNDED") for q in trace.queries)
        precision = (grounded_citations / total_citations * 100) if total_citations > 0 else 100.0

        full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Stage 2 Trace & Verification Audit: {trace.doc_id}</title>
    <style>
        :root {{
            --bg-main: #090d16;
            --bg-card: #111827;
            --bg-card-sub: #1f2937;
            --border: #374151;
            --border-sub: #1f2937;
            --text-main: #f3f4f6;
            --text-muted: #9ca3af;
            --cyan: #38bdf8;
            --green: #10b981;
            --rose: #f43f5e;
            --amber: #f59e0b;
        }}
        * {{ box-sizing: border-box; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background: var(--bg-main);
            color: var(--text-main);
            margin: 0;
            padding: 24px 40px;
            line-height: 1.5;
        }}
        .top-nav {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding-bottom: 16px;
            margin-bottom: 24px;
            border-bottom: 1px solid var(--border);
        }}
        .back-link {{
            color: var(--cyan);
            text-decoration: none;
            font-size: 13px;
            font-weight: 600;
            display: inline-flex;
            align-items: center;
            gap: 6px;
            padding: 6px 12px;
            border-radius: 6px;
            background: #0f172a;
            border: 1px solid #1e293b;
            transition: all 0.2s;
        }}
        .back-link:hover {{ background: #1e293b; border-color: var(--cyan); }}
        
        h1 {{ margin: 0; font-size: 24px; color: #f8fafc; font-weight: 700; }}
        .header-meta {{ font-size: 13px; color: var(--text-muted); margin-top: 4px; }}

        /* KPI Cards Grid */
        .kpi-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 28px;
        }}
        .kpi-card {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            padding: 16px 20px;
            border-radius: 8px;
        }}
        .kpi-title {{ font-size: 11px; text-transform: uppercase; color: var(--text-muted); letter-spacing: 0.5px; font-weight: 600; }}
        .kpi-val {{ font-size: 26px; font-weight: 700; margin-top: 6px; }}

        /* Query Card */
        .query-card {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 24px;
            margin-bottom: 28px;
            box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.2);
        }}
        .query-top-bar {{
            display: flex;
            justify-content: space-between;
            align-items: flex-start;
            gap: 16px;
            margin-bottom: 14px;
        }}
        .badge-qid {{
            background: #0284c7;
            color: #fff;
            padding: 3px 8px;
            border-radius: 4px;
            font-size: 12px;
            font-weight: 700;
            white-space: nowrap;
        }}
        .status-pill {{
            padding: 4px 10px;
            border-radius: 20px;
            font-size: 12px;
            font-weight: 700;
            white-space: nowrap;
        }}
        .status-pass {{ background: #064e3b; color: #34d399; border: 1px solid #059669; }}
        .status-warn {{ background: #451a03; color: #fde047; border: 1px solid #d97706; }}
        .status-fail {{ background: #4c0519; color: #fda4af; border: 1px solid #e11d48; }}

        /* Progressive Disclosure: Details/Summary */
        .reasoning-details {{
            background: #0b1120;
            border: 1px solid #1e293b;
            border-radius: 6px;
            overflow: hidden;
            margin-top: 10px;
        }}
        .reasoning-summary {{
            padding: 10px 14px;
            cursor: pointer;
            font-size: 13px;
            font-weight: 600;
            color: #94a3b8;
            display: flex;
            justify-content: space-between;
            align-items: center;
            user-select: none;
        }}
        .reasoning-summary:hover {{ color: var(--cyan); }}
        .reasoning-body {{
            padding: 14px;
            font-size: 12px;
            color: #cbd5e1;
            white-space: pre-wrap;
            border-top: 1px solid #1e293b;
            background: #060911;
            line-height: 1.6;
        }}

        /* Dual Pane Grid */
        .dual-pane-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 16px;
        }}
        @media (max-width: 900px) {{
            .dual-pane-grid {{ grid-template-columns: 1fr; }}
        }}
        .pane-box {{
            background: #0f172a;
            border: 1px solid #1e293b;
            border-radius: 8px;
            padding: 14px 16px;
        }}
        .pane-header {{
            font-size: 12px;
            font-weight: 700;
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 8px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        .pane-content {{
            font-size: 13px;
            color: #f1f5f9;
            line-height: 1.6;
            white-space: pre-wrap;
        }}
        .citation-tag {{
            display: inline-block;
            border: 1px solid transparent;
            padding: 1px 6px;
            border-radius: 4px;
            font-family: monospace;
            font-size: 11px;
            font-weight: 600;
            margin: 0 2px;
        }}

        /* 3-Way Resource Matching Widget */
        .rm-container {{
            margin-top: 14px;
            background: #0b1120;
            border: 1px solid #1e293b;
            border-radius: 6px;
            padding: 12px 16px;
        }}
        .rm-header {{
            font-size: 11px;
            text-transform: uppercase;
            color: #94a3b8;
            font-weight: 700;
            margin-bottom: 8px;
            letter-spacing: 0.5px;
        }}
        .rm-grid {{
            display: flex;
            align-items: center;
            gap: 16px;
            flex-wrap: wrap;
        }}
        .rm-col {{ display: flex; flex-direction: column; gap: 2px; }}
        .rm-label {{ font-size: 10px; color: #64748b; text-transform: uppercase; }}
        .rm-val {{ font-size: 12px; font-weight: 700; font-family: monospace; }}
        .rm-arrow {{ color: #475569; font-size: 14px; }}

        /* Multimodal Evidence Gallery */
        .section-title {{
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            color: var(--text-muted);
            font-weight: 700;
            margin-bottom: 8px;
        }}
        .ev-gallery {{
            display: flex;
            flex-direction: column;
            gap: 10px;
        }}
        .ev-item {{
            background: #0f172a;
            border: 1px solid #1e293b;
            border-radius: 6px;
            padding: 12px;
        }}
        .ev-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
        }}
        .mod-pill {{
            font-size: 10px;
            font-weight: 700;
            padding: 2px 6px;
            border-radius: 3px;
            text-transform: uppercase;
        }}
        .mod-table {{ background: #064e3b; color: #34d399; }}
        .mod-image {{ background: #431407; color: #fb923c; }}
        .mod-text {{ background: #1e1b4b; color: #818cf8; }}
        .tag-grounded {{ color: #34d399; font-size: 11px; font-weight: 600; }}
        .tag-ungrounded {{ color: #fda4af; font-size: 11px; font-weight: 600; }}
        
        .quote-block {{
            margin-top: 8px;
            padding: 8px 12px;
            background: #060911;
            border-left: 3px solid #6366f1;
            border-radius: 0 4px 4px 0;
        }}
        .details-summary {{
            cursor: pointer;
            font-size: 12px;
            color: #38bdf8;
            font-weight: 600;
        }}
        .inner-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 11px;
            margin-top: 6px;
        }}
        .inner-table th, .inner-table td {{
            border: 1px solid #334155;
            padding: 6px 10px;
            text-align: left;
        }}
        .inner-table th {{ background: #1e293b; color: #cbd5e1; }}
        .inner-table tr:nth-child(even) {{ background: #0b1120; }}

        /* Metrics Grid */
        .metrics-grid {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .metric-pill-item {{
            background: #0f172a;
            border: 1px solid #334155;
            padding: 4px 10px;
            border-radius: 6px;
            font-size: 12px;
            display: flex;
            gap: 6px;
            align-items: center;
        }}
        .metric-k {{ color: #94a3b8; font-weight: 500; }}
        .metric-v {{ color: #f8fafc; font-weight: 700; }}

        .audit-feedback-box {{
            margin-top: 12px;
            padding: 10px 14px;
            background: #2a1b02;
            border: 1px solid #b45309;
            border-radius: 6px;
            font-size: 12px;
            color: #fef08a;
        }}
    </style>
</head>
<body>
    <div class="top-nav">
        <div>
            <h1>Multimodal Scientific Knowledge Verification Trace</h1>
            <div class="header-meta">
                Document ID: <strong style="color:#38bdf8;">{trace.doc_id}</strong> &bull; 
                Source: <code>{os.path.basename(trace.source_file)}</code> &bull; 
                Timestamp: {trace.timestamp}
            </div>
        </div>
        <div>
            <a href="../../Master_Reports/master_evaluation_dashboard.html" class="back-link">
                <span>←</span> Back to Master Dashboard
            </a>
        </div>
    </div>

    <div class="kpi-grid">
        <div class="kpi-card">
            <div class="kpi-title">Queries Evaluated</div>
            <div class="kpi-val" style="color:#38bdf8;">{total_queries}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Spatial Precision</div>
            <div class="kpi-val" style="color:#10b981;">{precision:.1f}%</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Grounded Citations</div>
            <div class="kpi-val">{grounded_citations} / {total_citations}</div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Extracted Modality Assets</div>
            <div class="kpi-val" style="font-size:18px;margin-top:10px;">
                T: {trace.extraction_summary.get('text', 0)} &bull; 
                Tbl: {trace.extraction_summary.get('tables', 0)} &bull; 
                Img: {trace.extraction_summary.get('images', 0)}
            </div>
        </div>
        <div class="kpi-card">
            <div class="kpi-title">Inference Cost</div>
            <div class="kpi-val" style="color:#f59e0b;">${trace.cost_summary.get('total_cost_usd', 0.0):.5f}</div>
        </div>
    </div>

    {''.join(query_cards_html)}
</body>
</html>
"""
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(full_html)
        logger.info("Rendered full pipeline trace HTML report: %s", output_path)
