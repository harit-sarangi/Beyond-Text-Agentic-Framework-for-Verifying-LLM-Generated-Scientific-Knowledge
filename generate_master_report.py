import os
import glob
import json
from datetime import datetime
from typing import List, Dict, Any

def generate_master_dashboard(
    reports_dir: str = "reports/Stage_2_Reports",
    output_html: str = "reports/Master_Reports/master_evaluation_dashboard.html",
    output_log: str = "reports/Master_Reports/master_benchmark_report.log"
):
    summary_files = glob.glob(os.path.join(reports_dir, "**", "eval_summary.json"), recursive=True)
    
    # Sort files by directory modification time descending to prioritize most recent runs
    summary_files.sort(key=lambda x: os.path.getmtime(x), reverse=True)

    # De-duplicate by doc_id (keep latest)
    seen_docs = set()
    all_summaries = []
    for sf in summary_files:
        try:
            with open(sf, "r", encoding="utf-8") as f:
                data = json.load(f)
                doc_id = data.get("doc_id")
                if doc_id and doc_id not in seen_docs:
                    seen_docs.add(doc_id)
                    data["_summary_path"] = sf
                    all_summaries.append(data)
        except Exception:
            pass

    total_docs = len(all_summaries)
    
    # Reference-Free Metric Averages
    avg_precision = sum(s.get("spatial_localization", {}).get("retrieval_precision", 0.0) for s in all_summaries) / total_docs if total_docs > 0 else 0.0
    avg_mod_acc = sum(s.get("modality_verification", {}).get("accuracy_rate", 0.0) for s in all_summaries) / total_docs if total_docs > 0 else 0.0
    avg_alignment = sum(s.get("reference_free_evaluation", {}).get("avg_evidence_alignment", 0.0) for s in all_summaries) / total_docs if total_docs > 0 else 0.0

    # Reference-Based Metric Averages
    ref_based_docs = [s for s in all_summaries if s.get("mode") == "REFERENCE_BASED"]
    num_ref_based = len(ref_based_docs)

    # New Reference-Free Metric Averages (Faithfulness, Citation F1, CMCI)
    avg_faithfulness = sum(s.get("reference_free_evaluation", {}).get("avg_faithfulness", 0.0) for s in all_summaries) / total_docs if total_docs > 0 else 0.0
    avg_citation_f1 = sum(s.get("reference_free_evaluation", {}).get("avg_citation_f1", 0.0) for s in all_summaries) / total_docs if total_docs > 0 else 0.0
    # CMCI is N/A (None) for documents where no query cites two comparable modalities
    cmci_values = [s.get("reference_free_evaluation", {}).get("avg_cmci") for s in all_summaries]
    cmci_values = [v for v in cmci_values if v is not None]
    avg_cmci = sum(cmci_values) / len(cmci_values) if cmci_values else None
    avg_cmci_str = "N/A" if avg_cmci is None else f"{avg_cmci:.1f}%"

    # Extract Reasoner, Auditor, Runtime, Cost, and Exceptions
    reasoning_model = "Unknown"
    auditor_model = "Unknown"
    total_runtime_fmt = "N/A"
    total_cost_usd = 0.0
    total_tokens = 0
    total_files_configured = total_docs
    run_exceptions = []

    for check_dir in (reports_dir, os.path.dirname(reports_dir), os.path.dirname(output_html)):
        cfg_p = os.path.join(check_dir, "run_config.json")
        if os.path.exists(cfg_p):
            try:
                with open(cfg_p, "r", encoding="utf-8") as f_cfg:
                    cfg_d = json.load(f_cfg)
                    reasoning_model = cfg_d.get("reasoning_model", reasoning_model)
                    auditor_model = cfg_d.get("auditor_model", auditor_model)
                    total_runtime_fmt = cfg_d.get("total_duration_formatted", total_runtime_fmt)
                    total_cost_usd = float(cfg_d.get("total_cost_usd", 0.0))
                    total_tokens = int(cfg_d.get("total_tokens", 0))
                    total_files_configured = int(cfg_d.get("total_files", total_docs))
                    run_exceptions = cfg_d.get("exceptions", [])
                    break
            except Exception:
                pass

    if total_cost_usd == 0.0 and all_summaries:
        total_cost_usd = sum(s.get("cost_summary", {}).get("total_cost_usd", 0.0) for s in all_summaries)
    if total_tokens == 0 and all_summaries:
        total_tokens = sum(s.get("cost_summary", {}).get("total_tokens", 0) for s in all_summaries)

    if (reasoning_model == "Unknown" or auditor_model == "Unknown") and all_summaries:
        for s in all_summaries:
            mu = s.get("models_used", {})
            if mu.get("reasoning_model"):
                if reasoning_model == "Unknown":
                    reasoning_model = mu.get("reasoning_model")
                if auditor_model == "Unknown":
                    auditor_model = mu.get("auditor_model", auditor_model)
            by_mod = s.get("cost_summary", {}).get("by_model", {})
            if by_mod and (reasoning_model == "Unknown" or auditor_model == "Unknown"):
                mods = list(by_mod.keys())
                if len(mods) >= 2:
                    if reasoning_model == "Unknown": reasoning_model = mods[0]
                    if auditor_model == "Unknown": auditor_model = mods[1]
                elif len(mods) == 1 and reasoning_model == "Unknown":
                    reasoning_model = mods[0]

    if reasoning_model == "Unknown":
        reasoning_model = os.getenv("REASONING_LLM_MODEL", "z-ai/glm-5.3-flash")
    if auditor_model == "Unknown":
        auditor_model = os.getenv("AUDITOR_LLM_MODEL", "google/gemini-3.8-flash")

    def parse_float_metric(val):
        if val is None or val == "N/A" or "N/A" in str(val):
            return None
        try:
            clean = str(val).replace("%", "").strip()
            return float(clean)
        except ValueError:
            return None

    em_scores = [parse_float_metric(s.get("reference_based_evaluation", {}).get("track_1_exact_match")) for s in ref_based_docs]
    em_scores = [x for x in em_scores if x is not None]
    avg_em = (sum(em_scores) / len(em_scores)) if em_scores else None  # values are already percentages

    raw_f1 = [parse_float_metric(s.get("reference_based_evaluation", {}).get("track_2_token_f1", {}).get("f1_score")) for s in ref_based_docs]
    normalized_f1 = [x for x in raw_f1 if x is not None]  # values are already percentages
    avg_f1 = (sum(normalized_f1) / len(normalized_f1)) if normalized_f1 else None

    bert_scores = [parse_float_metric(s.get("reference_based_evaluation", {}).get("track_4_neural", {}).get("bertscore_f1")) for s in ref_based_docs]
    bert_scores = [x for x in bert_scores if x is not None]
    avg_bert = (sum(bert_scores) / len(bert_scores)) if bert_scores else None

    # Modality accuracy needs gold expected-modality labels, so it belongs to the reference-based track
    ref_mod = [s.get("modality_verification", {}) for s in ref_based_docs]
    ref_mod_acc = sum(m.get("accuracy_rate", 0.0) for m in ref_mod) / len(ref_mod) if ref_mod else None
    ref_mod_cov_vals = [m["strict_coverage_rate"] for m in ref_mod if "strict_coverage_rate" in m]
    ref_mod_cov = sum(ref_mod_cov_vals) / len(ref_mod_cov_vals) if ref_mod_cov_vals else None

    def _pct(v):
        return "N/A" if v is None else f"{v:.1f}%"

    # Write Master Execution Log
    log_lines = [
        "=" * 80,
        " MASTER BENCHMARK EXECUTION LOG & STAGE TRACE",
        f" Generated At: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "=" * 80,
        f" Stage 3 Reasoner Model: {reasoning_model}",
        f" Stage 4 Auditor Model:  {auditor_model}",
        f" Total Wall-Clock Runtime: {total_runtime_fmt}",
        f" Total Inference Cost:    ${total_cost_usd:.5f} ({total_tokens:,} tokens)",
        f" Total Documents Configured: {total_files_configured}",
        f" Successfully Evaluated:    {total_docs}",
        f" Failed Documents:          {len(run_exceptions)}",
        f" Reference-Free Track Average Precision: {avg_precision:.2f}%",
        f" Reference-Free Track Average Modality Accuracy: {avg_mod_acc:.2f}%",
        f" Reference-Free Track Average Evidence Alignment: {avg_alignment:.2f}%",
        f" Reference-Based Track Docs: {num_ref_based}",
        f" Reference-Based Track Average Token F1: {normalized_f1 and f'{avg_f1:.2f}%' or 'N/A'}",
        "-" * 80,
        ""
    ]

    if run_exceptions:
        log_lines.append(" EXECUTION EXCEPTIONS & DIAGNOSTICS:")
        for exc in run_exceptions:
            log_lines.append(f"  - Document: {exc.get('doc_id')} ({exc.get('filename')})")
            log_lines.append(f"    Stage:    {exc.get('stage')}")
            log_lines.append(f"    Error:    {exc.get('error')}")
        log_lines.append("-" * 80)
        log_lines.append("")

    for s in all_summaries:
        sp = s.get("spatial_localization", {})
        m = s.get("modality_verification", {})
        log_lines.append(f"Document ID: {s.get('doc_id')}")
        log_lines.append(f"  - Mode: {s.get('mode')}")
        log_lines.append(f"  - Citation Validity: {sp.get('retrieval_precision', 0.0)}%")
        log_lines.append(f"  - Modality Accuracy: {m.get('accuracy_rate', 0.0)}%")
        log_lines.append(f"  - Grounded Citations: {sp.get('grounded_citations', 0)} / {sp.get('total_citations', 0)}")
        log_lines.append("-" * 50)

    os.makedirs(os.path.dirname(output_log), exist_ok=True)
    with open(output_log, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    # Build Interactive HTML Dashboard Rows
    out_dir = os.path.dirname(output_html)
    rows_html = []

    for s in all_summaries:
        sp = s.get("spatial_localization", {})
        m = s.get("modality_verification", {})
        rf = s.get("reference_free_evaluation", {})
        rb = s.get("reference_based_evaluation", {})
        doc_id = s.get("doc_id", "Unknown")
        mode = s.get("mode", "REFERENCE_FREE_EXPLORATION")

        # Health Diagnostics status
        prec = sp.get("retrieval_precision", 0.0)
        total_cits = sp.get("total_citations", 0)
        grounded_cits = sp.get("grounded_citations", 0)
        mod_breakdown = sp.get("modality_breakdown", {})
        total_assets = mod_breakdown.get("table", 0) + mod_breakdown.get("image", 0) + mod_breakdown.get("text", 0)

        if total_assets == 0 or (total_cits == 0 and ("Word" in doc_id or "Doc" in doc_id)):
            health_badge = "<span class='badge-health badge-warn'>⚠️ Extraction Warning</span>"
            health_status = "WARN"
        elif prec >= 75.0 and grounded_cits > 0:
            health_badge = "<span class='badge-health badge-pass'>✓ Verified</span>"
            health_status = "PASS"
        else:
            health_badge = "<span class='badge-health badge-partial'>⚡ Partial Grounding</span>"
            health_status = "PARTIAL"

        # Construct Drill-Down Links to Stage 2 Report (both HTTP static and relative file)
        report_link_rel = ""
        report_link_static = ""
        sf_path = s.get("_summary_path")
        if sf_path:
            cand_html = os.path.join(os.path.dirname(sf_path), "report.html")
            try:
                report_link_rel = os.path.relpath(cand_html, out_dir).replace("\\", "/")
            except Exception:
                report_link_rel = ""
            try:
                proj_rel = os.path.relpath(cand_html, os.path.abspath(".")).replace("\\", "/").lstrip("./")
                import urllib.parse
                quoted_proj_rel = urllib.parse.quote(proj_rel, safe="/")
                report_link_static = f"/app/static/{quoted_proj_rel}"
            except Exception:
                report_link_static = ""

        default_href = report_link_static or report_link_rel or "#"
        doc_link_html = (
            f"<a href='{default_href}' "
            f"data-docid='{doc_id}' "
            f"data-static-href='{report_link_static}' "
            f"data-rel-href='{report_link_rel}' "
            f"onclick='openReportInNewTab(event, this);' "
            f"target='_blank' rel='noopener noreferrer' "
            f"class='doc-link' "
            f"title='Open full Stage 2 verification trace for {doc_id}'>"
            f"<strong>{doc_id}</strong> ↗</a>"
        )

        mode_badge = "<span class='badge-mode badge-mode-ref'>Reference-Based</span>" if mode == "REFERENCE_BASED" else "<span class='badge-mode badge-mode-free'>Reference-Free</span>"

        # Reference-Based metric summary string
        tok_f1_raw = rb.get("track_2_token_f1", {}).get("f1_score")
        parsed_f1 = parse_float_metric(tok_f1_raw)
        if parsed_f1 is not None:
            f1_display = f"{parsed_f1 * 100:.1f}%" if parsed_f1 <= 1.0 else f"{parsed_f1:.1f}%"
            ref_metrics_display = f"<span style='color:#34d399;font-weight:600;'>F1: {f1_display}</span>"
        else:
            ref_metrics_display = "<span style='color:#64748b;'>—</span>"

        # Modality asset pills
        tbl_count = mod_breakdown.get('table', 0)
        img_count = mod_breakdown.get('image', 0)
        txt_count = mod_breakdown.get('text', 0)
        asset_breakdown_html = f"""
        <div class="asset-pills">
            <span class="pill-asset pill-tbl">Tables: {tbl_count}</span>
            <span class="pill-asset pill-img">Images: {img_count}</span>
            <span class="pill-asset pill-txt">Text: {txt_count}</span>
        </div>
        """

        rows_html.append(f"""
        <tr data-mode="{mode}" data-health="{health_status}" data-docid="{doc_id.lower()}">
            <td>{doc_link_html}</td>
            <td>{health_badge}</td>
            <td>{mode_badge}</td>
            <td data-sort="{prec}"><strong>{prec:.1f}%</strong></td>
            <td data-sort="{m.get('accuracy_rate', 0.0)}">{m.get('accuracy_rate', 0.0):.1f}%</td>
            <td data-sort="{rf.get('avg_evidence_alignment', 0.0)}">{rf.get('avg_evidence_alignment', 0.0):.1f}%</td>
            <td>{ref_metrics_display}</td>
            <td data-sort="{grounded_cits}">{grounded_cits} / {total_cits}</td>
            <td>{asset_breakdown_html}</td>
        </tr>
        """)

    # Build Exception Diagnostic Alert block if any exceptions occurred
    exceptions_banner_html = ""
    if run_exceptions:
        exc_rows = []
        for e in run_exceptions:
            d_id = e.get("doc_id", "Unknown")
            stg = e.get("stage", "Unknown")
            err = e.get("error", "Unknown")
            exc_rows.append(
                f"<tr style='border-bottom:1px solid rgba(217,119,6,0.3);'>"
                f"<td style='padding:6px 10px;font-family:monospace;'><strong>{d_id}</strong></td>"
                f"<td style='padding:6px 10px;'><span style='background:#78350f;padding:2px 8px;border-radius:3px;'>{stg}</span></td>"
                f"<td style='padding:6px 10px;color:#fed7aa;'>{err}</td>"
                f"</tr>"
            )
        exceptions_banner_html = f"""
        <!-- Run Exception Diagnostic Alerts -->
        <div style="background:#451a03;border:1px solid #d97706;border-radius:8px;padding:14px 20px;margin-bottom:24px;">
            <div style="display:flex;align-items:center;gap:8px;font-weight:700;color:#fde047;font-size:14px;margin-bottom:8px;">
                <span>⚠️ Run Diagnostics: {len(run_exceptions)} Paper(s) Encountered Execution Errors</span>
            </div>
            <div style="font-size:12px;color:#fef3c7;margin-bottom:8px;">The following documents failed to complete all stages during this execution run:</div>
            <table style="width:100%;border-collapse:collapse;font-size:12px;color:#fef3c7;">
                <thead>
                    <tr style="border-bottom:1px solid #92400e;text-align:left;">
                        <th style="padding:6px 10px;">Document ID</th>
                        <th style="padding:6px 10px;">Stage</th>
                        <th style="padding:6px 10px;">Failure Reason</th>
                    </tr>
                </thead>
                <tbody>
                    {''.join(exc_rows)}
                </tbody>
            </table>
        </div>
        """

    ref_based_f1_card = f"{avg_f1:.1f}%" if avg_f1 is not None else "N/A"

    html_content = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Master Agentic Framework Evaluation Dashboard</title>
    <style>
        :root {{
            --bg-main: #090d16;
            --bg-card: #111827;
            --border: #374151;
            --cyan: #38bdf8;
            --green: #10b981;
            --amber: #f59e0b;
            --rose: #f43f5e;
            --text-main: #f3f4f6;
            --text-muted: #9ca3af;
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
        .top-header {{
            display: flex;
            justify-content: space-between;
            align-items: flex-end;
            margin-bottom: 24px;
            border-bottom: 1px solid var(--border);
            padding-bottom: 16px;
        }}
        h1 {{ margin: 0; font-size: 26px; color: #f8fafc; font-weight: 700; }}
        .subtitle {{ color: var(--text-muted); font-size: 13px; margin-top: 4px; }}
        .meta-timestamp {{ font-size: 12px; color: #64748b; font-family: monospace; }}

        /* Split-Track KPI Summary Cards */
        .summary-sections {{
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 20px;
            margin-bottom: 28px;
        }}
        @media (max-width: 1000px) {{
            .summary-sections {{ grid-template-columns: 1fr; }}
        }}
        .track-box {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 10px;
            padding: 18px 20px;
        }}
        .track-title {{
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            font-weight: 700;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .kpi-row {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(130px, 1fr));
            gap: 14px;
        }}
        .kpi-item {{
            background: #0b1120;
            border: 1px solid #1e293b;
            padding: 12px 14px;
            border-radius: 6px;
        }}
        .kpi-k {{ font-size: 11px; color: var(--text-muted); text-transform: uppercase; }}
        .kpi-v {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}

        /* Controls: Search, Filter */
        .controls-bar {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 16px;
            margin-bottom: 16px;
            flex-wrap: wrap;
        }}
        .search-input {{
            background: #111827;
            border: 1px solid #374151;
            color: #f3f4f6;
            padding: 8px 14px;
            border-radius: 6px;
            font-size: 13px;
            width: 280px;
        }}
        .filter-select {{
            background: #111827;
            border: 1px solid #374151;
            color: #f3f4f6;
            padding: 8px 12px;
            border-radius: 6px;
            font-size: 13px;
        }}

        /* Table */
        .table-container {{
            background: var(--bg-card);
            border: 1px solid var(--border);
            border-radius: 10px;
            overflow: hidden;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
        }}
        th, td {{
            padding: 12px 16px;
            border-bottom: 1px solid #1f2937;
            text-align: left;
        }}
        th {{
            background: #171e2e;
            color: #cbd5e1;
            font-weight: 600;
            font-size: 12px;
            cursor: pointer;
            user-select: none;
        }}
        th:hover {{ color: var(--cyan); }}
        tr:hover {{ background: #162032; }}

        .doc-link {{
            color: var(--cyan);
            text-decoration: none;
            transition: color 0.15s;
        }}
        .doc-link:hover {{ text-decoration: underline; }}

        .badge-health {{
            font-size: 11px;
            padding: 3px 8px;
            border-radius: 4px;
            font-weight: 600;
            display: inline-block;
        }}
        .badge-pass {{ background: #064e3b; color: #34d399; border: 1px solid #059669; }}
        .badge-partial {{ background: #451a03; color: #fde047; border: 1px solid #d97706; }}
        .badge-warn {{ background: #4c0519; color: #fda4af; border: 1px solid #e11d48; }}

        .badge-mode {{
            font-size: 10px;
            padding: 2px 6px;
            border-radius: 3px;
            font-weight: 600;
            text-transform: uppercase;
        }}
        .badge-mode-ref {{ background: #1e1b4b; color: #a5b4fc; border: 1px solid #4338ca; }}
        .badge-mode-free {{ background: #0f172a; color: #94a3b8; border: 1px solid #334155; }}

        .asset-pills {{
            display: flex;
            gap: 6px;
            font-size: 11px;
            flex-wrap: wrap;
        }}
        .pill-asset {{
            padding: 1px 6px;
            border-radius: 3px;
            font-weight: 500;
        }}
        .pill-tbl {{ background: #064e3b; color: #34d399; }}
        .pill-img {{ background: #431407; color: #fb923c; }}
        .pill-txt {{ background: #1e1b4b; color: #818cf8; }}
    </style>
</head>
<body>
    <div class="top-header">
        <div>
            <h1>Master Evaluation Dashboard</h1>
            <div class="subtitle">Agentic Multi-Modal RAG Verification Pipeline &bull; Comprehensive Corpus Performance</div>
        </div>
        <div class="meta-timestamp">
            Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} &bull; Corpus: {total_docs} Documents
        </div>
    </div>

    <!-- Active Model Architecture & Run Telemetry Banner -->
    <div style="background:#111827;border:1px solid #1f2937;border-radius:8px;padding:14px 20px;margin-bottom:20px;display:flex;gap:24px;align-items:center;flex-wrap:wrap;">
        <div>
            <span style="color:#94a3b8;font-size:11px;text-transform:uppercase;letter-spacing:0.5px;font-weight:600;display:block;">Stage 3 Reasoner Model</span>
            <strong style="color:#38bdf8;font-size:13px;font-family:monospace;">{reasoning_model}</strong>
        </div>
        <div style="border-left:1px solid #374151;height:28px;"></div>
        <div>
            <span style="color:#94a3b8;font-size:11px;text-transform:uppercase;letter-spacing:0.5px;font-weight:600;display:block;">Stage 4 Auditor Model</span>
            <strong style="color:#a78bfa;font-size:13px;font-family:monospace;">{auditor_model}</strong>
        </div>
        <div style="border-left:1px solid #374151;height:28px;"></div>
        <div>
            <span style="color:#94a3b8;font-size:11px;text-transform:uppercase;letter-spacing:0.5px;font-weight:600;display:block;">Total Wall-Clock Runtime</span>
            <strong style="color:#10b981;font-size:13px;font-family:monospace;">{total_runtime_fmt}</strong>
        </div>
        <div style="border-left:1px solid #374151;height:28px;"></div>
        <div>
            <span style="color:#94a3b8;font-size:11px;text-transform:uppercase;letter-spacing:0.5px;font-weight:600;display:block;">Total Inference Cost</span>
            <strong style="color:#f59e0b;font-size:13px;font-family:monospace;">${total_cost_usd:.5f} <span style="font-size:11px;color:#94a3b8;">({total_tokens:,} tok)</span></strong>
        </div>
        <div style="border-left:1px solid #374151;height:28px;"></div>
        <div>
            <span style="color:#94a3b8;font-size:11px;text-transform:uppercase;letter-spacing:0.5px;font-weight:600;display:block;">Run Completion</span>
            <span style="font-size:13px;font-weight:600;color:{'#10b981' if not run_exceptions else '#f59e0b'};">{total_docs} / {total_files_configured} Papers {('(' + str(len(run_exceptions)) + ' failed)') if run_exceptions else '✓'}</span>
        </div>
    </div>

    {exceptions_banner_html}

    <!-- Dual-Track Performance Summaries -->
    <div class="summary-sections">
        <div class="track-box">
            <div class="track-title" style="color:#38bdf8;">
                <span>🌐 Reference-Free Exploration Track ({total_docs} Documents)</span>
            </div>
            <div class="kpi-row">
                <div class="kpi-item">
                    <div class="kpi-k">Avg Citation Validity</div>
                    <div class="kpi-v" style="color:#10b981;">{avg_precision:.1f}%</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-k">Evidence Alignment</div>
                    <div class="kpi-v" style="color:#c084fc;">{avg_alignment:.1f}%</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-k">NLI Faithfulness</div>
                    <div class="kpi-v" style="color:#fb923c;">{avg_faithfulness:.1f}%</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-k">Citation F1</div>
                    <div class="kpi-v" style="color:#a78bfa;">{avg_citation_f1:.1f}%</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-k">CMCI (lower=better)</div>
                    <div class="kpi-v" style="color:#f87171;">{avg_cmci_str}</div>
                </div>
            </div>
        </div>

        <div class="track-box">
            <div class="track-title" style="color:#34d399;">
                <span>🎯 Reference-Based Golden Track ({num_ref_based} Docs)</span>
            </div>
            <div class="kpi-row">
                <div class="kpi-item">
                    <div class="kpi-k">Avg Token F1</div>
                    <div class="kpi-v" style="color:#34d399;">{ref_based_f1_card}</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-k">Avg Exact Match</div>
                    <div class="kpi-v" style="color:#fde047;">{_pct(avg_em)}</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-k">Avg BERTScore F1</div>
                    <div class="kpi-v" style="color:#a78bfa;">{_pct(avg_bert)}</div>
                </div>
                <div class="kpi-item">
                    <div class="kpi-k">Modality Accuracy (any / all)</div>
                    <div class="kpi-v" style="color:#38bdf8;">{_pct(ref_mod_acc)} / {_pct(ref_mod_cov)}</div>
                </div>
            </div>
        </div>
    </div>

    <!-- Filter & Search Controls -->
    <div class="controls-bar">
        <input type="text" id="searchInput" class="search-input" placeholder="🔍 Search document name..." onkeyup="filterTable()">
        <div>
            <label style="font-size:12px;color:#94a3b8;margin-right:6px;">Filter by Mode:</label>
            <select id="modeFilter" class="filter-select" onchange="filterTable()">
                <option value="ALL">All Evaluation Modes</option>
                <option value="REFERENCE_BASED">Reference-Based Only</option>
                <option value="REFERENCE_FREE_EXPLORATION">Reference-Free Only</option>
            </select>
        </div>
    </div>

    <div class="table-container">
        <table id="masterTable">
            <thead>
                <tr>
                    <th onclick="sortTable(0)">Document ID ↕</th>
                    <th onclick="sortTable(1)">Health Status ↕</th>
                    <th onclick="sortTable(2)">Evaluation Mode ↕</th>
                    <th onclick="sortTable(3)">Citation Validity ↕</th>
                    <th onclick="sortTable(4)">Modality Accuracy ↕</th>
                    <th onclick="sortTable(5)">Evidence Alignment ↕</th>
                    <th onclick="sortTable(6)">Ref-Based F1 ↕</th>
                    <th onclick="sortTable(7)">Grounded Citations ↕</th>
                    <th>Modality Assets</th>
                </tr>
            </thead>
            <tbody>
                {''.join(rows_html)}
            </tbody>
        </table>
    </div>

    <script>
        function getWebOrigin() {{
            try {{
                if (window.parent && window.parent.location && window.parent.location.origin && window.parent.location.origin.startsWith("http")) {{
                    return window.parent.location.origin;
                }}
            }} catch (e) {{}}
            if (window.location.origin && window.location.origin.startsWith("http")) {{
                return window.location.origin;
            }}
            return "";
        }}

        function openReportInNewTab(event, linkEl) {{
            if (event) event.preventDefault();
            const staticHref = linkEl.getAttribute("data-static-href") || "";
            const relHref = linkEl.getAttribute("data-rel-href") || "";
            const webOrigin = getWebOrigin();

            let targetUrl = "";
            if (webOrigin && staticHref) {{
                // Inside Streamlit: open the pure Stage 2 HTML report via static HTTP
                targetUrl = webOrigin + staticHref;
            }} else {{
                // Standalone file:// viewing
                targetUrl = relHref || staticHref || "#";
            }}

            if (targetUrl) {{
                window.open(targetUrl, "_blank", "noopener,noreferrer");
            }}
        }}

        document.addEventListener("DOMContentLoaded", () => {{
            const webOrigin = getWebOrigin();
            document.querySelectorAll(".doc-link").forEach(link => {{
                const staticHref = link.getAttribute("data-static-href") || "";
                const relHref = link.getAttribute("data-rel-href") || "";
                if (webOrigin && staticHref) {{
                    link.href = webOrigin + staticHref;
                }} else {{
                    link.href = relHref || "#";
                }}
            }});
        }});

        function filterTable() {{
            const searchVal = document.getElementById("searchInput").value.toLowerCase();
            const modeVal = document.getElementById("modeFilter").value;
            const rows = document.querySelectorAll("#masterTable tbody tr");

            rows.forEach(row => {{
                const docId = row.getAttribute("data-docid") || "";
                const mode = row.getAttribute("data-mode") || "";
                
                const matchesSearch = docId.includes(searchVal);
                const matchesMode = (modeVal === "ALL" || mode === modeVal);

                if (matchesSearch && matchesMode) {{
                    row.style.display = "";
                }} else {{
                    row.style.display = "none";
                }}
            }});
        }}

        let sortDir = {{}};
        function sortTable(colIndex) {{
            const table = document.getElementById("masterTable");
            const tbody = table.querySelector("tbody");
            const rows = Array.from(tbody.querySelectorAll("tr"));
            
            sortDir[colIndex] = !sortDir[colIndex];
            const asc = sortDir[colIndex];

            rows.sort((a, b) => {{
                const cellA = a.children[colIndex];
                const cellB = b.children[colIndex];

                const sortValA = cellA.getAttribute("data-sort") || cellA.innerText.trim();
                const sortValB = cellB.getAttribute("data-sort") || cellB.innerText.trim();

                const numA = parseFloat(sortValA);
                const numB = parseFloat(sortValB);

                if (!isNaN(numA) && !isNaN(numB)) {{
                    return asc ? numA - numB : numB - numA;
                }}
                return asc ? sortValA.localeCompare(sortValB) : sortValB.localeCompare(sortValA);
            }});

            rows.forEach(row => tbody.appendChild(row));
        }}
    </script>
</body>
</html>
"""

    os.makedirs(os.path.dirname(output_html), exist_ok=True)
    with open(output_html, "w", encoding="utf-8") as f:
        f.write(html_content)

    print(f"[OK] Master HTML Dashboard generated: {output_html}")
    print(f"[OK] Master Execution Log generated: {output_log}")

if __name__ == "__main__":
    generate_master_dashboard()