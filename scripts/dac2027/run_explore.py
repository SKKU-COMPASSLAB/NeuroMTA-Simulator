"""Summarize AR SLO hardware sweeps into a CSV and a profile inventory manifest."""

import argparse
import csv
import json
import math
from pathlib import Path
import sys
import warnings

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT, ROOT / "srcs"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from neuromta.framework.parser_utils import parse_ops_str


COUNT_FIELDS = ("successes", "requests", "violations", "dependency_failures")
RESPONSE_FIELDS = ("mean_response_ms", "p95_response_ms", "worst_response_ms")
SLACK_FIELDS = ("positive_slack_geomean", "positive_slack_mean")
TASK_FIELDS = (*COUNT_FIELDS, "slo_violation_rate", *RESPONSE_FIELDS, *SLACK_FIELDS)


def _request_slack_ratios(path, summaries, workload_kinds):
    """Compute geometric and arithmetic means, retaining zero-slack failed requests."""
    stats = {name: {kind: {**dict.fromkeys(COUNT_FIELDS, 0), "ratios": [], "logs": [], "zero": False}
                    for kind in workload_kinds} for name in summaries}
    status_fields = {"COMPLETED": "successes", "SLO_VIOLATED": "violations", "DEPENDENCY_FAILED": "dependency_failures"}
    seen = set()
    with path.open(newline="") as stream:
        for request in csv.DictReader(stream):
            scheduler, kind = request["scheduler"], request["workload_kind"]
            if scheduler not in stats:
                continue
            identity = scheduler, request["workload_id"]
            if request["scenario"] != "ar" or kind not in stats[scheduler] or identity in seen:
                raise ValueError(f"Unexpected or duplicate request in {path}: {identity}.")
            seen.add(identity)
            status = request["status"]
            if status not in status_fields:
                raise ValueError(f"Nonterminal or unknown request status in {path}: {identity}.")
            value = stats[scheduler][kind]
            value["requests"] += 1
            value[status_fields[status]] += 1
            ratio = 0.0
            if status == "COMPLETED":
                response, budget = float(request["response_ms"]), float(request["slo_ms"])
                if not math.isfinite(response) or response < 0 or not math.isfinite(budget) or budget <= 0:
                    raise ValueError(f"Invalid response time or SLO in {path}: {identity}.")
                ratio = max(0.0, 1 - response / budget)
            value["ratios"].append(ratio)
            if ratio == 0:
                value["zero"] = True
            else:
                value["logs"].append(math.log(ratio))
    results = {}
    for scheduler, tasks in stats.items():
        results[scheduler] = {}
        for kind in workload_kinds:
            if any(tasks[kind][field] != summaries[scheduler][kind][field] for field in COUNT_FIELDS):
                raise ValueError(f"Request counts do not match the summary in {path}: {scheduler}/{kind}.")
        # Each request receives equal weight, including across tasks with different periods.
        for kind, selected in [(kind, [tasks[kind]]) for kind in workload_kinds] + [("__all__", list(tasks.values()))]:
            count = sum(value["requests"] for value in selected)
            geomean, mean = None, None
            if count:
                geomean = 0.0 if any(value["zero"] for value in selected) else math.exp(math.fsum(log for value in selected for log in value["logs"]) / count)
                mean = math.fsum(ratio for value in selected for ratio in value["ratios"]) / count
            results[scheduler][kind] = {"positive_slack_geomean": geomean, "positive_slack_mean": mean}
    return results


def summarize_exploration(profile_dir):
    """Write counts, completed-request latency statistics and the saved-profile inventory."""
    root = Path(profile_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Exploration profile directory not found: {root}.")
    rows, kinds, profiles = [], [], []
    for path in sorted(root.glob("*/manifest.json")):
        manifest = json.loads(path.read_text())
        if manifest.get("request_contract") != "periodic_serial_deadline_abort":
            raise ValueError(f"Expected a periodic SLO profile: {path.parent}.")
        if set(manifest["scenarios"]) != {"ar"}:
            raise ValueError(f"Expected an AR-only exploration profile: {path.parent}.")
        scenario = manifest["scenarios"]["ar"]
        config = scenario["config"]
        # The manifest snapshot records the settings actually used by the experiment.
        rate = parse_ops_str(str(config["ccg_ops_per_seconds"]))
        channels = config["dma_ch_per_instance"]
        if not math.isfinite(rate) or rate < 1:
            raise ValueError(f"Invalid ccg_ops_per_seconds in {path}.")
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError(f"Invalid dma_ch_per_instance in {path}.")
        base = {"config_name": Path(scenario["config_path"]).name,
                "ccg_ops_per_seconds": int(rate), "dma_ch_per_instance": channels}
        workload_kinds = scenario["workloads"]
        if not workload_kinds or len(set(workload_kinds)) != len(workload_kinds):
            raise ValueError(f"Empty or duplicate workload kinds in {path}.")
        for kind in workload_kinds:
            if kind not in kinds:
                kinds.append(kind)

        cases = {}
        for case in manifest["cases"]:
            if case["scenario"] != "ar" or case["scheduler"] in cases:
                raise ValueError(f"Unexpected or duplicate case in {path}.")
            cases[case["scheduler"]] = case["status"]
            if case["status"] != "completed":
                warnings.warn(f"Skipping {path.parent.name}/{case['scheduler']}: {case['status']}.")
        profiles.append({
            **base, "scenario": "ar", "directory": path.parent.name,
            "manifest_file": str(path.relative_to(root)),
            "summary_file": str((path.parent / "slo_summary.csv").relative_to(root)),
            "requests_file": str((path.parent / "slo_requests.csv").relative_to(root)),
            "status": manifest.get("status", "unknown"), "duration_ms": manifest.get("duration_ms"),
            "config_path": scenario["config_path"], "config": config, "workloads": workload_kinds,
            "cases": [{"scheduler": case["scheduler"], "status": case["status"],
                       "directory": str(Path(path.parent.name) / case.get("directory", f"ar/{case['scheduler']}")),
                       "summarized": case["status"] == "completed"} for case in manifest["cases"]],
        })
        completed = [name for name, status in cases.items() if status == "completed"]
        if not completed:
            continue
        summary_path = path.parent / "slo_summary.csv"
        summaries = {name: {} for name in completed}
        with summary_path.open(newline="") as stream:
            for record in csv.DictReader(stream):
                scheduler, kind = record["scheduler"], record["workload_kind"]
                if scheduler not in cases or record["scenario"] != "ar":
                    raise ValueError(f"Unexpected case in {summary_path}.")
                if scheduler not in summaries:
                    continue
                if kind not in (*workload_kinds, "__all__") or kind in summaries[scheduler]:
                    raise ValueError(f"Unexpected or duplicate task in {summary_path}: {scheduler}/{kind}.")
                counts = {field: int(record[field]) for field in COUNT_FIELDS}
                if any(value < 0 for value in counts.values()) or counts["requests"] != counts["successes"] + counts["violations"] + counts["dependency_failures"]:
                    raise ValueError(f"Inconsistent request counts in {summary_path}: {scheduler}/{kind}.")
                # These statistics exclude aborted requests and their RPC drain times.
                for field in RESPONSE_FIELDS:
                    value = None
                    if counts["successes"]:
                        try:
                            value = float(record[field])
                        except (KeyError, TypeError, ValueError) as error:
                            raise ValueError(f"Missing or invalid {field} in {summary_path}: {scheduler}/{kind}.") from error
                        if not math.isfinite(value) or value < 0:
                            raise ValueError(f"Invalid {field} in {summary_path}: {scheduler}/{kind}.")
                    counts[field] = value
                summaries[scheduler][kind] = counts

        for scheduler in completed:
            if set(summaries[scheduler]) != {*workload_kinds, "__all__"}:
                raise ValueError(f"Incomplete task summaries in {summary_path}: {scheduler}.")
        request_slacks = _request_slack_ratios(path.parent / "slo_requests.csv", summaries, workload_kinds)
        for scheduler in completed:
            tasks = summaries[scheduler]
            totals = {field: sum(tasks[kind][field] for kind in workload_kinds)
                      for field in COUNT_FIELDS}
            if any(tasks["__all__"][field] != totals[field] for field in COUNT_FIELDS):
                raise ValueError(f"Inconsistent aggregate counts in {summary_path}: {scheduler}.")
            # Use the pooled request statistics, rather than averaging task percentiles.
            totals.update({field: tasks["__all__"][field] for field in RESPONSE_FIELDS})
            row = {**base, "scheduler": scheduler}
            for kind, counts in [(kind, tasks[kind]) for kind in workload_kinds] + [("total", totals)]:
                for field in (*COUNT_FIELDS, *RESPONSE_FIELDS):
                    row[f"{kind}_{field}"] = counts[field]
                # Dependency failures are distinct from deadline violations in SLO profiles.
                row[f"{kind}_slo_violation_rate"] = counts["violations"] / counts["requests"] if counts["requests"] else None
                for field in SLACK_FIELDS:
                    row[f"{kind}_{field}"] = request_slacks[scheduler]["__all__" if kind == "total" else kind][field]
            rows.append(row)

    if not rows:
        raise ValueError(f"No completed AR SLO cases found in {root}.")
    fields = ["config_name", "ccg_ops_per_seconds", "dma_ch_per_instance", "scheduler"]
    fields += [f"{kind}_{field}" for kind in (*kinds, "total") for field in TASK_FIELDS]
    inventory = {
        "schema_version": 1, "experiment": "dac2027_slo_exploration",
        "request_contract": "periodic_serial_deadline_abort",
        "status": "completed" if all(case["summarized"] for profile in profiles for case in profile["cases"]) else "partial",
        "summary_file": "exploration_result.csv", "row_count": len(rows),
        "profile_count": len(profiles), "workloads": kinds,
        "schedulers": list(dict.fromkeys(case["scheduler"] for profile in profiles for case in profile["cases"])),
        "columns": fields, "response_time_unit": "ms", "response_time_population": "COMPLETED requests only",
        "positive_slack_population": "All issued requests, each weighted equally",
        "positive_slack_formula": "max(0, 1 - response_ms / slo_ms); SLO_VIOLATED and DEPENDENCY_FAILED contribute zero",
        "positive_slack_aggregations": list(SLACK_FIELDS),
        "profiles": profiles,
    }
    output = root / "exploration_result.csv"
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    (root / "manifest.json").write_text(json.dumps(inventory, indent=2, allow_nan=False) + "\n")
    return output


def main(args=None):
    """Write exploration_result.csv and manifest.json in the selected directory."""
    if args is None:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("-p", "--profile-dir", type=Path, required=True,
                            help="Directory containing the per-config SLO profiles (e.g. scripts/dac2027/.cache/explore).")
        args = vars(parser.parse_args())
    output = summarize_exploration(args["profile_dir"])
    print(f"Saved {output}")
    print(f"Saved {output.parent / 'manifest.json'}")
    return output


if __name__ == "__main__":
    main()
