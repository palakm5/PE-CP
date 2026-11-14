"""RLM Code Auditor - Read-Only Streamlit Dashboard."""

from __future__ import annotations

import html
import json
from pathlib import Path
import sys

import streamlit as st

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dashboard.data_loader import (
    get_repo_snippet,
    load_all_runs,
    load_run_detail,
    safe_escape,
)


st.set_page_config(
    page_title="RLM Code Auditor Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def render_failover_banner(failovers: list[dict]):
    """Display warning banner if failover occurred during the run."""
    if not failovers:
        return
    st.warning(f"⚠️ **Model Failover Detected ({len(failovers)} event(s))**")
    for idx, fo in enumerate(failovers, 1):
        from_m = safe_escape(fo.get("from_model", "unknown"))
        to_m = safe_escape(fo.get("to_model", "unknown"))
        reason = safe_escape(fo.get("reason", "unknown error"))
        st.markdown(
            f"- **Event #{idx}**: Fallback from `{from_m}` to `{to_m}`<br>"
            f"  *Reason*: `{reason}`",
            unsafe_allow_html=True,
        )


def render_runs_overview(runs: list[dict]):
    """View 1: Filterable table of all audit runs."""
    st.title("📋 Audit Runs Overview")
    st.markdown("Inspect and compare all audited repositories, baselines, and RLM executions.")

    if not runs:
        st.info("No runs found in `logs/` or `results/`. Execute an audit via `python cli.py audit` or `python cli.py experiment` first.")
        return

    # Filters
    col1, col2, col3 = st.columns([2, 1, 1])
    with col1:
        search_query = st.text_input("🔍 Search Run ID or Repository", "").strip().lower()
    with col2:
        available_methods = ["All"] + sorted(list({r.get("method", "rlm") for r in runs}))
        selected_method = st.selectbox("Method", available_methods)
    with col3:
        available_statuses = ["All"] + sorted(list({r.get("status", "unknown") for r in runs}))
        selected_status = st.selectbox("Status", available_statuses)

    filtered_runs = runs
    if search_query:
        filtered_runs = [
            r for r in filtered_runs
            if search_query in r.get("run_id", "").lower() or search_query in str(r.get("repo", "")).lower()
        ]
    if selected_method != "All":
        filtered_runs = [r for r in filtered_runs if r.get("method") == selected_method]
    if selected_status != "All":
        filtered_runs = [r for r in filtered_runs if r.get("status") == selected_status]

    st.markdown(f"**Showing {len(filtered_runs)} of {len(runs)} total run(s)**")

    # Table formatting
    table_data = []
    for r in filtered_runs:
        prec = f"{r['precision'] * 100:.1f}%" if r.get("precision") is not None else "N/A"
        rec = f"{r['recall'] * 100:.1f}%" if r.get("recall") is not None else "N/A"
        cost_str = f"${r.get('cost', 0.0):.4f}"
        tok_str = f"{r.get('tokens', 0):,}"

        table_data.append({
            "Run ID": r.get("run_id"),
            "Method": (r.get("method") or "unknown").upper(),
            "Repo": str(r.get("repo") or "—"),
            "Status": r.get("status"),
            "Model Served": r.get("model_served", "—"),
            "Precision": prec,
            "Recall": rec,
            "Cost": cost_str,
            "Tokens": tok_str,
            "Findings": r.get("findings_count", 0),
            "Failovers": "⚠️ Yes" if r.get("failovers_count", 0) > 0 else "None",
        })

    st.dataframe(table_data, use_container_width=True)

    # Quick selector to open run detail
    st.divider()
    st.subheader("Open Run Detail")
    run_ids = [r["run_id"] for r in filtered_runs]
    if run_ids:
        chosen_id = st.selectbox("Select a Run ID to inspect:", run_ids)
        if st.button("Inspect Run Details"):
            st.session_state["selected_run_id"] = chosen_id
            st.session_state["active_view"] = "Run Detail"
            st.rerun()


def render_run_detail(runs: list[dict]):
    """View 2: Deep timeline, code generation, outputs, and nested sub-calls."""
    st.title("🔍 Run Detail & Timeline")

    if not runs:
        st.info("No runs available.")
        return

    all_ids = [r["run_id"] for r in runs]
    current_selected = st.session_state.get("selected_run_id", all_ids[0])
    current_index = all_ids.index(current_selected) if current_selected in all_ids else 0

    selected_id = st.selectbox("Select Run:", all_ids, index=current_index)
    st.session_state["selected_run_id"] = selected_id

    detail = load_run_detail(selected_id)
    summary = detail.get("summary", {})

    # Top summary metrics
    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.metric("Status", summary.get("final_status", "unknown").upper())
    with m2:
        st.metric("Total Tokens", f"{summary.get('total_tokens', 0):,}")
    with m3:
        st.metric("Total Cost", f"${summary.get('estimated_cost', 0.0):.4f}")
    with m4:
        st.metric("Iterations", summary.get("iteration", len(detail.get("root_steps", []))))
    with m5:
        st.metric("Findings", summary.get("findings_count", len(detail.get("findings", []))))

    render_failover_banner(detail.get("failovers", []))

    st.divider()
    st.subheader("Step-by-Step Execution Timeline")

    root_steps = detail.get("root_steps", [])
    sub_calls = detail.get("sub_calls_by_parent", {})

    if not root_steps and not detail.get("all_steps"):
        st.info("No execution step records found in this run log.")
        return

    steps_to_render = root_steps if root_steps else detail.get("all_steps", [])

    for step in steps_to_render:
        call_id = step.get("call_id", "call")
        iteration = step.get("iteration", 0)
        status = step.get("exec_status", "ok")
        latency = step.get("latency_ms", 0.0)
        model = step.get("model_served", "unknown")

        status_emoji = "✅" if status == "ok" else "❌"
        expander_title = f"{status_emoji} Iteration {iteration} | Call: {call_id} | Model: {model} | Latency: {latency}ms"

        with st.expander(expander_title, expanded=step.get("is_final", False)):
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown(f"**Tokens In / Out**: {step.get('tokens_in', 0)} / {step.get('tokens_out', 0)}")
                st.markdown(f"**Estimated Step Cost**: `${step.get('estimated_cost', 0.0):.6f}`")
            with col_b:
                st.markdown(f"**Execution Status**: `{status}`")
                if step.get("error_message"):
                    st.error(f"Error: {safe_escape(step.get('error_message'))}")

            # Generated Python Code
            code = step.get("extracted_code")
            if code:
                st.markdown("**Model Generated Code:**")
                st.code(code, language="python")

            # Execution stdout / stderr
            execution = step.get("execution") or {}
            out = execution.get("stdout") or step.get("stdout")
            err = execution.get("stderr") or step.get("stderr")

            if out:
                st.markdown("**Execution Output (stdout):**")
                st.code(out, language="text")
            if err:
                st.markdown("**Execution Errors (stderr):**")
                st.code(err, language="text")

            # Final findings if step is final
            if step.get("is_final"):
                st.markdown("🎯 **Final Findings Declared:**")
                st.json(step.get("final_findings", []))

            # Render Nested Sub-calls linked to this root call
            children = sub_calls.get(call_id, [])
            if children:
                st.markdown(f"↳ **Nested Sub-calls ({len(children)} call(s) spawned by {call_id}):**")
                for sub_idx, sub in enumerate(children, 1):
                    sub_model = sub.get("model_served", "sub-model")
                    sub_call_id = sub.get("call_id", "sub")
                    with st.container():
                        st.markdown(f"> **Sub-call #{sub_idx}** (`{sub_call_id}` via `{sub_model}`):")
                        if sub.get("extracted_code"):
                            st.code(sub.get("extracted_code"), language="python")
                        if sub.get("execution", {}).get("stdout"):
                            st.code(sub.get("execution", {}).get("stdout"), language="text")


def render_findings_explorer(runs: list[dict]):
    """View 3: Filterable findings table with code snippet and verified badges."""
    st.title("🛡️ Findings Explorer")

    if not runs:
        st.info("No runs available.")
        return

    all_ids = [r["run_id"] for r in runs]
    current_selected = st.session_state.get("selected_run_id", all_ids[0])
    current_index = all_ids.index(current_selected) if current_selected in all_ids else 0

    selected_id = st.selectbox("Select Run to inspect findings:", all_ids, index=current_index, key="findings_run_sel")
    detail = load_run_detail(selected_id)

    findings = detail.get("findings", [])
    eval_data = detail.get("evaluation") or {}
    verdicts = {
        (v.get("finding", {}).get("file"), int(v.get("finding", {}).get("line", 0))): v
        for v in eval_data.get("per_finding_verdicts", [])
        if v.get("finding")
    }

    repo_path = eval_data.get("repo")
    if not repo_path:
        for r in runs:
            if r["run_id"] == selected_id and r.get("repo") and r.get("repo") != "unknown":
                repo_path = r["repo"]
                break

    st.markdown(f"**Findings Count:** {len(findings)} | **Evaluated Repo:** `{repo_path or 'Not specified'}`")

    if not findings:
        st.info("No findings reported for this run.")
        return

    # Category and severity filters
    all_categories = ["All"] + sorted(list({str(f.get("category", "unknown")).lower() for f in findings}))
    selected_cat = st.selectbox("Filter by Category:", all_categories)

    filtered_findings = findings
    if selected_cat != "All":
        filtered_findings = [f for f in filtered_findings if str(f.get("category", "")).lower() == selected_cat]

    for idx, f in enumerate(filtered_findings, 1):
        file_name = str(f.get("file", "unknown"))
        line_num = int(f.get("line", 0)) if str(f.get("line", "")).isdigit() else 0
        cat = str(f.get("category", "unknown")).upper()
        sev = str(f.get("severity", "medium")).upper()
        evidence = str(f.get("evidence", ""))

        # Check verdict
        verdict_info = verdicts.get((file_name, line_num))
        is_tp = verdict_info.get("verdict") == "TP" if verdict_info else None
        is_verified = verdict_info.get("evidence_verified", False) if verdict_info else True

        card_title = f"#{idx} | {file_name}:{line_num} | {cat} | Severity: {sev}"
        with st.container():
            st.markdown(f"#### {card_title}")
            col1, col2 = st.columns([1, 3])
            with col1:
                if is_verified:
                    st.success("✔ Verified Evidence")
                else:
                    st.warning("⚠️ Unverified Evidence")

                if is_tp is True:
                    st.info("🎯 Ground Truth: Match (TP)")
                elif is_tp is False:
                    st.error("❌ Ground Truth: False Positive (FP)")

            with col2:
                st.markdown(f"**Evidence / Description:**\n```text\n{safe_escape(evidence)}\n```")

            # Code snippet around line
            if repo_path:
                snippet, start_l, end_l = get_repo_snippet(repo_path, file_name, line_num, context_lines=5)
                if snippet:
                    st.markdown(f"**Code Context (Lines {start_l} - {end_l}):**")
                    st.code(snippet, language="python")

            st.divider()


def render_compare_view(runs: list[dict]):
    """View 4: Method comparison and benchmark experiment charts."""
    st.title("⚖️ Method Comparison & Experiment Curves")

    tab1, tab2 = st.tabs(["📊 Compare Audit Runs", "📈 Benchmark Scaling Charts"])

    with tab1:
        st.subheader("Select Runs to Compare")
        all_ids = [r["run_id"] for r in runs]
        selected_compare_ids = st.multiselect("Choose 2 or more runs:", all_ids, default=all_ids[:min(5, len(all_ids))])

        if selected_compare_ids:
            compare_data = []
            for rid in selected_compare_ids:
                matching = next((r for r in runs if r["run_id"] == rid), None)
                if matching:
                    compare_data.append({
                        "Run ID": matching.get("run_id"),
                        "Method": (matching.get("method") or "unknown").upper(),
                        "Tokens": matching.get("tokens", 0),
                        "Cost ($)": matching.get("cost", 0.0),
                        "Precision": matching.get("precision"),
                        "Recall": matching.get("recall"),
                        "F1": matching.get("f1"),
                        "Findings": matching.get("findings_count", 0),
                    })

            st.dataframe(compare_data, use_container_width=True)

            # Chart comparison
            if compare_data:
                chart_metric = st.selectbox("Chart Metric:", ["Recall", "Precision", "Cost ($)", "Tokens", "Findings"])
                chart_dict = {
                    f"{d['Method']} ({d['Run ID'][:14]}...)": d.get(chart_metric) or 0.0
                    for d in compare_data
                }
                st.bar_chart(chart_dict)
        else:
            st.info("Select runs above to generate side-by-side comparison tables and charts.")

    with tab2:
        st.subheader("Experiment Benchmark Curves")
        st.markdown(
            "Empirical performance curves generated across repository file scales (10, 50, 200, 1000 files) "
            "with error bars across repetitions."
        )

        recall_plot = Path("experiments/plots/recall_vs_size.png").resolve()
        cost_plot = Path("experiments/plots/cost_vs_size.png").resolve()

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("### Recall vs. Repo Size")
            if recall_plot.exists():
                st.image(str(recall_plot), caption="Recall vs. Repository Size (Files)", use_column_width=True)
            else:
                st.info("Recall plot not found. Run `python scripts/plot_results.py` to generate.")

        with col2:
            st.markdown("### Cost ($) vs. Repo Size")
            if cost_plot.exists():
                st.image(str(cost_plot), caption="Cost ($) vs. Repository Size (Files)", use_column_width=True)
            else:
                st.info("Cost plot not found. Run `python scripts/plot_results.py` to generate.")


def main():
    # Load runs data
    runs = load_all_runs()

    # Sidebar Navigation
    st.sidebar.title("🛡️ RLM Auditor")
    st.sidebar.markdown("*Read-only Inspection Dashboard*")
    st.sidebar.divider()

    views = [
        "📋 Runs Overview",
        "🔍 Run Detail & Timeline",
        "🛡️ Findings Explorer",
        "⚖️ Method Comparison",
    ]

    active_view = st.session_state.get("active_view", "📋 Runs Overview")
    default_idx = 0
    for idx, v in enumerate(views):
        if active_view in v:
            default_idx = idx
            break

    selected_view = st.sidebar.radio("Navigation", views, index=default_idx)

    st.sidebar.divider()
    st.sidebar.markdown(f"**Total Runs Indexed**: `{len(runs)}`")
    st.sidebar.caption("Security constraints active: API keys redacted, repo code plain-text escaped.")

    if "Runs Overview" in selected_view:
        render_runs_overview(runs)
    elif "Run Detail" in selected_view:
        render_run_detail(runs)
    elif "Findings Explorer" in selected_view:
        render_findings_explorer(runs)
    elif "Method Comparison" in selected_view:
        render_compare_view(runs)


if __name__ == "__main__":
    main()
