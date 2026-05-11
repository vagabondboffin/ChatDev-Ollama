from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any, Optional, Dict, List, Tuple

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from chatdev.chat_chain import ChatChain
from camel.typing import ModelType

from llmmas_otel import enable_fault_injection, disable_fault_injection
from llmmas_otel.message_store import enable_message_store
from llmmas_otel.span_factory import default_span_factory


# -----------------------------
# Config + dataset helpers
# -----------------------------
def get_config_paths(company: str):
    root = Path(__file__).resolve().parent
    config_dir = root / "CompanyConfig" / company
    default_dir = root / "CompanyConfig" / "Default"
    files = ["ChatChainConfig.json", "PhaseConfig.json", "RoleConfig.json"]
    paths = []
    for f in files:
        p = config_dir / f
        paths.append(str(p if p.exists() else (default_dir / f)))
    return tuple(paths)


def _resolve_dataset_path(dataset_arg: str) -> Path:
    p = Path(dataset_arg)
    if p.is_absolute():
        return p
    repo_root = Path(__file__).resolve().parent
    candidates = [Path.cwd() / p, repo_root / p]
    for c in candidates:
        if c.exists():
            return c
    tried = "\n".join(f"- {c}" for c in candidates)
    raise FileNotFoundError(f"Dataset '{dataset_arg}' not found. Tried:\n{tried}")


# -----------------------------
# Trace conversion + indexing
# -----------------------------
def _hex_trace_id(tid: int) -> str:
    return f"{tid:032x}"


def _hex_span_id(sid: int) -> str:
    return f"{sid:016x}"


def spans_to_json(spans) -> dict:
    out = []
    for s in spans:
        ctx = s.get_span_context()
        parent = s.parent.span_id if s.parent is not None else None
        out.append(
            {
                "name": s.name,
                "trace_id": _hex_trace_id(ctx.trace_id),
                "span_id": _hex_span_id(ctx.span_id),
                "parent_span_id": _hex_span_id(parent) if parent is not None else None,
                "kind": str(s.kind.name),
                "start_time_unix_nano": int(s.start_time),
                "end_time_unix_nano": int(s.end_time),
                "attributes": dict(s.attributes) if s.attributes else {},
                "events": [
                    {
                        "name": e.name,
                        "timestamp_unix_nano": int(e.timestamp),
                        "attributes": dict(e.attributes) if e.attributes else {},
                    }
                    for e in (s.events or [])
                ],
                "status": {
                    "status_code": str(getattr(s.status, "status_code", "")),
                    "description": str(getattr(s.status, "description", "")),
                },
            }
        )
    return {"spans": out}


def build_index(spans: list[dict]) -> dict[str, dict]:
    return {s["span_id"]: s for s in spans}


def ancestor_attr(spans_by_id: dict[str, dict], span: dict, key: str):
    cur = span
    seen = set()
    while cur is not None:
        attrs = cur.get("attributes") or {}
        if key in attrs:
            return attrs[key]
        pid = cur.get("parent_span_id")
        if not pid or pid in seen:
            return None
        seen.add(pid)
        cur = spans_by_id.get(pid)
    return None


def session_id_for_trace(spans: list[dict]) -> Optional[str]:
    for s in spans:
        if s["name"] == "llmmas.session":
            sid = (s.get("attributes") or {}).get("llmmas.session.id")
            return sid if isinstance(sid, str) else None
    return None


def session_span_for_trace(spans: list[dict]) -> Optional[dict]:
    for s in spans:
        if s["name"] == "llmmas.session":
            return s
    return None


def compute_metrics(trace_spans: list[dict]) -> dict:
    sess = session_span_for_trace(trace_spans)
    if sess is None:
        return {}

    session_ms = (sess["end_time_unix_nano"] - sess["start_time_unix_nano"]) / 1e6

    injected_delay_ms = 0.0
    for s in trace_spans:
        for e in s.get("events") or []:
            if e.get("name") == "fault.applied":
                dm = (e.get("attributes") or {}).get("delay_ms")
                if isinstance(dm, (int, float)):
                    injected_delay_ms += float(dm)

    # Our llm_call wrapper sets gen_ai.operation.name="inference"
    llm_spans = [s for s in trace_spans if (s.get("attributes") or {}).get("gen_ai.operation.name") == "inference"]
    llm_count = len(llm_spans)
    llm_total_ms = sum((s["end_time_unix_nano"] - s["start_time_unix_nano"]) / 1e6 for s in llm_spans)

    return {
        "session_ms": float(session_ms),
        "injected_delay_ms": float(injected_delay_ms),
        "llm_call_count": int(llm_count),
        "llm_total_ms": float(llm_total_ms),
    }


def extract_injection_points(trace_spans: list[dict]) -> list[dict]:
    idx = build_index(trace_spans)
    pts = []
    for s in trace_spans:
        attrs = s.get("attributes") or {}
        if attrs.get("llmmas.fault.injected") is not True:
            continue

        delay_ms = None
        for e in s.get("events") or []:
            if e.get("name") == "fault.applied":
                dm = (e.get("attributes") or {}).get("delay_ms")
                if isinstance(dm, (int, float)):
                    delay_ms = float(dm)

        pts.append(
            {
                "span_name": s.get("name"),
                "span_kind": s.get("kind"),
                "fault_type": attrs.get("llmmas.fault.type"),
                "fault_spec_id": attrs.get("llmmas.fault.spec_id"),
                "fault_decision": attrs.get("llmmas.fault.decision"),
                "delay_ms": delay_ms,
                "phase_name": ancestor_attr(idx, s, "llmmas.segment.name"),
                "phase_order": ancestor_attr(idx, s, "llmmas.segment.order"),
                "agent_id": ancestor_attr(idx, s, "llmmas.agent.id"),
            }
        )
    return pts


def extract_fingerprints(trace_spans: list[dict]) -> dict:
    idx = build_index(trace_spans)

    # A2A send hashes
    a2a_send_sha: dict[str, str] = {}
    for s in trace_spans:
        attrs = s.get("attributes") or {}
        mid = attrs.get("llmmas.message.id")
        sha = attrs.get("llmmas.message.sha256")
        if isinstance(mid, str) and isinstance(sha, str) and s.get("kind") == "PRODUCER":
            a2a_send_sha[mid] = sha

    # LLM input hashes grouped by phase+agent
    llm_in: dict[str, list[str]] = {}
    for s in sorted(trace_spans, key=lambda x: x.get("start_time_unix_nano", 0)):
        attrs = s.get("attributes") or {}
        inp_sha = attrs.get("llmmas.llm.input.sha256")
        if not isinstance(inp_sha, str):
            continue
        phase = ancestor_attr(idx, s, "llmmas.segment.name") or "unknown_phase"
        agent = ancestor_attr(idx, s, "llmmas.agent.id") or "unknown_agent"
        k = f"{phase}:{agent}"
        llm_in.setdefault(k, []).append(inp_sha)

    return {"a2a_send_sha": a2a_send_sha, "llm_input_sha_by_phase_agent": llm_in}


def fingerprints_equal(a: dict, b: dict) -> bool:
    return a == b


def infer_last_context(trace_spans: list[dict]) -> dict:
    """
    Best-effort localization: last seen segment + last seen agent_step (by start time).
    """
    last_seg = None
    last_agent = None
    last_span = None

    for s in sorted(trace_spans, key=lambda x: x.get("start_time_unix_nano", 0)):
        attrs = s.get("attributes") or {}
        if "llmmas.segment.name" in attrs:
            last_seg = {
                "phase_name": attrs.get("llmmas.segment.name"),
                "phase_order": attrs.get("llmmas.segment.order"),
            }
        if "llmmas.agent.id" in attrs:
            last_agent = {"agent_id": attrs.get("llmmas.agent.id"), "step_index": attrs.get("llmmas.step.index")}
        last_span = {"span_name": s.get("name"), "kind": s.get("kind")}

    return {"last_segment": last_seg, "last_agent_step": last_agent, "last_span": last_span}


def parse_token_overflow(err_text: str) -> dict:
    """
    Pull out Camel's token overflow hints if present.
    """
    info = {}
    if "max_tokens_exceeded_by_camel" in err_text:
        info["reason"] = "max_tokens_exceeded_by_camel"
    m = re.search(r"'num_tokens':\s*(\d+)", err_text)
    if m:
        info["num_tokens"] = int(m.group(1))
    m2 = re.search(r"'termination_reasons':\s*\[([^\]]+)\]", err_text)
    if m2:
        info["termination_reasons_raw"] = m2.group(1).strip()
    return info


# -----------------------------
# Robust stats
# -----------------------------
def percentile(sorted_vals: list[float], p: float) -> float:
    if not sorted_vals:
        return float("nan")
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    k = (len(sorted_vals) - 1) * p
    f = int(k)
    c = min(f + 1, len(sorted_vals) - 1)
    if f == c:
        return float(sorted_vals[f])
    d0 = sorted_vals[f] * (c - k)
    d1 = sorted_vals[c] * (k - f)
    return float(d0 + d1)


def median_iqr(vals: list[float]) -> dict:
    s = sorted([float(x) for x in vals])
    q1 = percentile(s, 0.25)
    med = percentile(s, 0.50)
    q3 = percentile(s, 0.75)
    return {"median": med, "q1": q1, "q3": q3, "iqr": q3 - q1, "n": len(s)}


def write_yaml(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.strip() + "\n", encoding="utf-8")


# -----------------------------
# ChatDev task runner
# -----------------------------
def run_one_task(task: dict, config_name: str, org_name: str, model_type: ModelType):
    project_name = task["project_name"]
    prompt = task["description"]

    session_id = f"programdev::{project_name}"

    # record exceptions on the session span for easier trace inspection
    with default_span_factory.session(session_id=session_id) as span:
        config_path, phase_path, role_path = get_config_paths(config_name)

        chain = ChatChain(
            config_path=config_path,
            config_phase_path=phase_path,
            config_role_path=role_path,
            task_prompt=prompt,
            project_name=project_name,
            org_name=org_name,
            model_type=model_type,
            code_path="",
        )

        try:
            chain.pre_processing()
            chain.make_recruitment()
            chain.execute_chain()
            chain.post_processing()
        except Exception as e:
            try:
                from opentelemetry.trace.status import Status, StatusCode
                span.record_exception(e)
                span.set_status(Status(StatusCode.ERROR, str(e)))
            except Exception:
                pass
            raise


def run_once(
    *,
    label: str,
    run_id: str,
    tasks: list[dict],
    out_dir: Path,
    exporter: InMemorySpanExporter,
    faults_yaml_text: Optional[str],
    seed: str,
    config_name: str,
    org_name: str,
):
    exporter.clear()
    disable_fault_injection()

    faults_path = None
    if faults_yaml_text is not None:
        faults_path = out_dir / f"faults_{label}.yaml"
        if not faults_path.exists():
            write_yaml(faults_path, faults_yaml_text)
        enable_fault_injection(str(faults_path), seed=seed)

    enable_message_store(str(out_dir / f"messages_{label}_{run_id}.jsonl"))

    errors_by_sid: dict[str, dict] = {}

    # run tasks (skip failures)
    for t in tasks:
        sid = f"programdev::{t.get('project_name', 'unknown')}"
        try:
            run_one_task(t, config_name=config_name, org_name=org_name, model_type=ModelType.GPT_3_5_TURBO)
        except Exception as e:
            err_text = str(e)
            errors_by_sid[sid] = {
                "session_id": sid,
                "project_name": t.get("project_name"),
                "error_type": type(e).__name__,
                "error_text": err_text[:1000],
                **parse_token_overflow(err_text),
            }
            # Continue to next task
            continue

    trace.get_tracer_provider().force_flush()
    spans = exporter.get_finished_spans()
    spans_json = spans_to_json(spans)

    traces_path = out_dir / f"traces_{label}_{run_id}.json"
    traces_path.write_text(json.dumps(spans_json, indent=2), encoding="utf-8")

    # per-trace -> per-session
    by_trace: dict[str, list[dict]] = {}
    for sp in spans_json["spans"]:
        by_trace.setdefault(sp["trace_id"], []).append(sp)

    per_session: dict[str, dict] = {}
    for tid, t_spans in by_trace.items():
        sid = session_id_for_trace(t_spans)
        if sid is None:
            continue

        entry = {
            "trace_id": tid,
            "metrics": compute_metrics(t_spans),
            "injection_points": extract_injection_points(t_spans),
            "fingerprints": extract_fingerprints(t_spans),
        }

        if sid in errors_by_sid:
            entry["error"] = {
                **errors_by_sid[sid],
                **infer_last_context(t_spans),
            }

        per_session[sid] = entry

    return {
        "label": label,
        "run_id": run_id,
        "traces_file": str(traces_path),
        "messages_file": str(out_dir / f"messages_{label}_{run_id}.jsonl"),
        "faults_file": str(faults_path) if faults_path else None,
        "per_session": per_session,
        "errors_by_sid": errors_by_sid,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="programdev_dataset.json")
    parser.add_argument("--limit", type=int, default=2)
    parser.add_argument("--config", type=str, default="Default")
    parser.add_argument("--org", type=str, default="ProgramDevOrg")
    parser.add_argument("--delay_ms", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=str, default="icst")
    parser.add_argument("--out", type=str, default="out_chatdev_eval")
    args = parser.parse_args()

    exporter = InMemorySpanExporter()
    provider = TracerProvider(resource=Resource.create({"service.name": "chatdev-programdev-eval"}))
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    trace.set_tracer_provider(provider)

    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    dataset_path = _resolve_dataset_path(args.dataset)
    tasks = json.loads(dataset_path.read_text(encoding="utf-8"))[: args.limit]

    # Use phase_order=0 for robustness across config differences
    a1_yaml = f"""
faults:
  - id: A1_LLM_DELAY
    hook: llm_call
    selector:
      phase_order: 0
    action:
      type: llm.delay
      params:
        delay_ms: {args.delay_ms}
    limits:
      probability: 1.0
      max_times: 1
"""
    a2_yaml = f"""
faults:
  - id: A2_A2A_DELAY
    hook: a2a_send
    selector:
      phase_order: 0
    action:
      type: a2a.delay
      params:
        delay_ms: {args.delay_ms}
    limits:
      probability: 1.0
      max_times: 1
"""

    scenarios = {"baseline": None, "a1_llm_delay": a1_yaml, "a2_a2a_delay": a2_yaml}
    runs: dict[str, list[dict]] = {k: [] for k in scenarios}

    for r in range(1, args.repeats + 1):
        run_id = f"r{r:02d}"
        for label, yml in scenarios.items():
            runs[label].append(
                run_once(
                    label=label,
                    run_id=run_id,
                    tasks=tasks,
                    out_dir=out_dir,
                    exporter=exporter,
                    faults_yaml_text=yml,
                    seed=args.seed,
                    config_name=args.config,
                    org_name=args.org,
                )
            )
        print(f"Completed repeat {r}/{args.repeats}")

    # Aggregate by session_id
    all_sids = set()
    for label in runs:
        for run in runs[label]:
            all_sids |= set(run["per_session"].keys())

    report: dict[str, Any] = {
        "meta": {
            "dataset": str(dataset_path),
            "limit": args.limit,
            "config": args.config,
            "org": args.org,
            "delay_ms": args.delay_ms,
            "repeats": args.repeats,
            "seed": args.seed,
            "generated_at_unix": time.time(),
            "note_model": "ChatDev uses OLLAMA_MODEL from env; set it to llama2 (e.g., llama2:latest).",
        },
        "scenarios": {
            "baseline": {"faults_yaml": None},
            "a1_llm_delay": {"faults_yaml": a1_yaml, "faults_file": str(out_dir / "faults_a1_llm_delay.yaml")},
            "a2_a2a_delay": {"faults_yaml": a2_yaml, "faults_file": str(out_dir / "faults_a2_a2a_delay.yaml")},
        },
        "artifacts": {
            "runs": {
                label: [
                    {
                        "run_id": x["run_id"],
                        "traces": x["traces_file"],
                        "messages": x["messages_file"],
                        "failures": list(x["errors_by_sid"].keys()),
                    }
                    for x in lst
                ]
                for label, lst in runs.items()
            }
        },
        "failures": {},
        "results": {},
        "notes": {
            "matching_rule": "Runs matched by llmmas.session.id (stable). trace_id differs per run.",
            "failure_handling": "If a task fails (e.g., max_tokens_exceeded_by_camel), we skip it and continue. Failures are recorded with best-effort last phase/agent from trace.",
        },
    }

    # collect failures summary
    for label in ("baseline", "a1_llm_delay", "a2_a2a_delay"):
        all_fail = []
        for run in runs[label]:
            for sid, err in run["errors_by_sid"].items():
                all_fail.append({**err, "run_id": run["run_id"]})
        report["failures"][label] = {"count": len(all_fail), "items": all_fail}

    # baseline metrics and fingerprints for comparisons (only successes)
    baseline_by_runid: dict[str, dict] = {}
    for run in runs["baseline"]:
        baseline_by_runid[run["run_id"]] = run

    def vals(metrics_list: list[dict], key: str) -> list[float]:
        out = []
        for m in metrics_list:
            v = m.get(key)
            if isinstance(v, (int, float)):
                out.append(float(v))
        return out

    for sid in sorted(all_sids):
        # collect baseline successes by run_id
        base_metrics = []
        base_fp_ref = None
        base_success_runs = []

        for run in runs["baseline"]:
            if sid in run["errors_by_sid"]:
                continue
            entry = run["per_session"].get(sid)
            if not entry:
                continue
            base_metrics.append(entry["metrics"])
            base_success_runs.append(run["run_id"])
            if base_fp_ref is None:
                base_fp_ref = entry["fingerprints"]

        if not base_metrics:
            continue

        report["results"][sid] = {
            "baseline": {
                "success_repeats": len(base_metrics),
                "session_ms": median_iqr(vals(base_metrics, "session_ms")),
                "llm_total_ms": median_iqr(vals(base_metrics, "llm_total_ms")),
                "llm_call_count": median_iqr(vals(base_metrics, "llm_call_count")),
            }
        }

        # scenario stats (only success repeats, and overhead only where both baseline+scenario succeed for same run_id)
        for label in ("a1_llm_delay", "a2_a2a_delay"):
            met_list = []
            changed_flags = []
            injection_points = []
            success_run_ids = []

            for run in runs[label]:
                if sid in run["errors_by_sid"]:
                    continue
                entry = run["per_session"].get(sid)
                if not entry:
                    continue
                met_list.append(entry["metrics"])
                success_run_ids.append(run["run_id"])
                injection_points.extend(entry.get("injection_points") or [])
                if base_fp_ref is not None:
                    changed_flags.append(not fingerprints_equal(base_fp_ref, entry["fingerprints"]))

            if not met_list:
                continue

            # overhead computed on paired run_ids where both baseline and scenario succeeded
            overhead_vals = []
            amp_vals = []
            paired = set(success_run_ids).intersection(set(base_success_runs))
            for rid in sorted(paired):
                b_run = baseline_by_runid.get(rid)
                s_run = next((x for x in runs[label] if x["run_id"] == rid), None)
                if not b_run or not s_run:
                    continue
                if sid in b_run["errors_by_sid"] or sid in s_run["errors_by_sid"]:
                    continue
                b_entry = b_run["per_session"].get(sid)
                s_entry = s_run["per_session"].get(sid)
                if not b_entry or not s_entry:
                    continue
                bms = b_entry["metrics"].get("session_ms")
                sms = s_entry["metrics"].get("session_ms")
                inj = s_entry["metrics"].get("injected_delay_ms") or 0.0
                if isinstance(bms, (int, float)) and isinstance(sms, (int, float)):
                    overhead = float(sms) - float(bms)
                    overhead_vals.append(overhead)
                    if isinstance(inj, (int, float)) and float(inj) > 0:
                        amp_vals.append(overhead / float(inj))

            report["results"][sid][label] = {
                "success_repeats": len(met_list),
                "session_ms": median_iqr(vals(met_list, "session_ms")),
                "injected_delay_ms": median_iqr(vals(met_list, "injected_delay_ms")),
                "llm_total_ms": median_iqr(vals(met_list, "llm_total_ms")),
                "llm_call_count": median_iqr(vals(met_list, "llm_call_count")),
                "paired_overhead_repeats": len(overhead_vals),
                "overhead_ms": median_iqr(overhead_vals) if overhead_vals else None,
                "amplification": median_iqr(amp_vals) if amp_vals else None,
                "content_change_rate": (sum(1 for x in changed_flags if x) / len(changed_flags)) if changed_flags else None,
                "injection_point_example": injection_points[0] if injection_points else None,
            }

    out_json = out_dir / "report_goal_a_chatdev_repeats.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nWrote: {out_json}")
    print("Also wrote per-run traces/messages in the out folder.")


if __name__ == "__main__":
    main()