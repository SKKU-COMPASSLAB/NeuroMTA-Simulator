"""Staged hardware DSE plans: what each stage sweeps and what it fixes.

A plan (JSON, see plans/*.json) names base devices and an ordered list of
stages. A stage sweeps a few hardware parameters (hw_params_dse.PARAMS) while
everything else stays fixed. After reviewing a stage's summary, write the
selected value into that stage's "chosen" entry; every later stage then fixes
it. A value is either one entry for all devices or a {device: entry} mapping:

    "sweep":  {"ccg_ops": {"sweep_1": ["4GOPS", "8GOPS"], "sweep_2": ["2GOPS"]}}
    "chosen": {"ccg_ops": {"sweep_1": "8GOPS", "sweep_2": null}}

The command line can add or replace axes (--sweep) and fixed values (--fix)
with [DEVICE:]NAME=VALUE[,VALUE...]; it overrides the plan.
"""

from __future__ import annotations

import json
from pathlib import Path

from scripts.dse.hw_params_dse import PARAMS, parse_value


__all__ = ["PLANS_DIR", "load_plan", "parse_assignment", "resolve_stage"]
PLANS_DIR = Path(__file__).resolve().parent / "plans"
PLAN_KEYS = {"name", "description", "scenario", "devices", "fixed", "stages"}
STAGE_KEYS = {"name", "description", "sweep", "fixed", "chosen"}


def _check_keys(entry, allowed, where):
    if not isinstance(entry, dict):
        raise ValueError(f"{where} must be a JSON object.")
    unknown = set(entry) - allowed
    if unknown:
        raise ValueError(f"{where}: unknown field(s) {sorted(unknown)}; allowed {sorted(allowed)}.")


def _for_device(value, device, devices, where):
    """Resolve an entry that is either shared or a {device: entry} mapping."""
    if isinstance(value, dict):
        unknown = set(value) - set(devices)
        if unknown:
            raise ValueError(f"{where}: unknown device(s) {sorted(unknown)}; plan devices are {list(devices)}.")
        return value.get(device)
    return value


def _axis(name, values, where):
    """Parse a sweep axis; ascending, unique, nonempty."""
    values = values if isinstance(values, list) else [values]
    parsed = [parse_value(name, value) for value in values]
    if not parsed or len(set(parsed)) != len(parsed):
        raise ValueError(f"{where}: values of {name} must be nonempty and must not repeat, got {values}.")
    return sorted(parsed)


def _check_params(mapping, devices, where, sweep):
    _check_keys(mapping, set(PARAMS), where)
    for name, value in mapping.items():
        for device in devices:
            entry = _for_device(value, device, devices, f"{where}.{name}")
            if entry is not None and sweep:
                _axis(name, entry, f"{where}.{name}")
            elif entry is not None:
                parse_value(name, entry)


def load_plan(source, device_names):
    """Read and validate a plan: a path, or a name under plans/ (without .json)."""
    path = Path(source)
    if not path.exists() and not path.suffix:
        path = PLANS_DIR / f"{source}.json"
    try:
        plan = json.loads(path.read_text())
    except FileNotFoundError:
        available = sorted(p.stem for p in PLANS_DIR.glob("*.json"))
        raise ValueError(f"Plan {source!r} not found; give a JSON path or one of {available}.") from None
    _check_keys(plan, PLAN_KEYS, f"plan {path}")
    plan.setdefault("name", path.stem)
    plan["path"] = str(path.resolve())
    devices = plan.get("devices")
    if not devices or not isinstance(devices, list) or len(set(devices)) != len(devices) \
            or any(d not in device_names for d in devices):
        raise ValueError(f"plan devices must be unique names from {list(device_names)}, got {devices}.")
    _check_params(plan.get("fixed", {}), devices, "fixed", sweep=False)
    stages = plan.get("stages")
    if not stages or not isinstance(stages, list):
        raise ValueError("plan stages must be a nonempty list.")
    for index, stage in enumerate(stages):
        _check_keys(stage, STAGE_KEYS, f"stages[{index}]")
        if not isinstance(stage.get("name"), str) or not stage["name"]:
            raise ValueError(f"stages[{index}] needs a name.")
        where = f"stage {stage['name']}"
        _check_params(stage.get("sweep", {}), devices, f"{where}.sweep", sweep=True)
        _check_params(stage.get("fixed", {}), devices, f"{where}.fixed", sweep=False)
        _check_params(stage.get("chosen", {}), devices, f"{where}.chosen", sweep=False)
    names = [stage["name"] for stage in stages]
    if len(set(names)) != len(names):
        raise ValueError(f"plan stage names must be unique, got {names}.")
    return plan


def parse_assignment(text):
    """'[DEVICE:]NAME=V1[,V2...]' -> (device or None, name, [values])."""
    target, separator, values = text.partition("=")
    if not separator or not values:
        raise ValueError(f"expected [DEVICE:]NAME=VALUE[,VALUE...], got {text!r}.")
    device, _, name = target.rpartition(":")
    if name not in PARAMS:
        raise ValueError(f"{text!r}: unknown hardware parameter {name!r}; choose from {', '.join(PARAMS)}.")
    return device or None, name, [value.strip() for value in values.split(",")]


def _cli(assignments, device):
    """Shared assignments first, so device-specific ones win."""
    ordered = sorted(assignments, key=lambda item: item[0] is not None)
    return {name: values for target, name, values in ordered if target in (None, device)}


def resolve_stage(plan, stage_name, devices, sweep=(), fix=()):
    """Per device: {"fixed": {name: value}, "sweep": {name: [values]}} with parsed values.

    Precedence (later wins): plan fixed, earlier stages' chosen values, stage
    fixed, stage sweep, --sweep, --fix. A parameter swept by an earlier stage
    must have a chosen value unless this stage sweeps or fixes it again.
    """
    stages = plan["stages"] if plan else []
    if plan:
        names = [stage["name"] for stage in stages]
        if stage_name not in names:
            raise ValueError(f"Unknown stage {stage_name!r}; plan {plan['name']} has {names}.")
        index = names.index(stage_name)
        stage, earlier = stages[index], stages[:index]
    else:
        stage, earlier = {}, []
    plan_devices = plan["devices"] if plan else devices
    for target, _, _ in (*sweep, *fix):
        # Assignments for plan devices left out of this run are ignored.
        if target is not None and target not in devices and target not in plan_devices:
            raise ValueError(f"--sweep/--fix device {target!r} is not among the selected devices {list(devices)}.")
    resolved, missing = {}, []
    for device in devices:
        def entries(mapping, where):
            return {name: entry for name, value in mapping.items()
                    if (entry := _for_device(value, device, plan_devices, f"{where}.{name}")) is not None}

        cli_sweep, cli_fix = _cli(sweep, device), _cli(fix, device)
        both = set(cli_sweep) & set(cli_fix)
        if both:
            raise ValueError(f"{device}: {sorted(both)} cannot be both swept and fixed on the command line.")
        axes = {**entries(stage.get("sweep", {}), "sweep"), **cli_sweep}
        fixed = entries(plan.get("fixed", {}) if plan else {}, "fixed")
        for previous in earlier:
            chosen = entries(previous.get("chosen", {}), f"stage {previous['name']}.chosen")
            for name in entries(previous.get("sweep", {}), f"stage {previous['name']}.sweep"):
                if name not in chosen and name not in axes and name not in cli_fix:
                    missing.append((device, previous["name"], name))
            fixed.update(chosen)
        fixed.update(entries(stage.get("fixed", {}), "fixed"))
        for name, values in cli_fix.items():
            if len(values) != 1:
                raise ValueError(f"--fix {name} takes one value, got {values}.")
            fixed[name] = values[0]
            axes.pop(name, None)
        for name in axes:
            fixed.pop(name, None)
        resolved[device] = {
            "fixed": {name: parse_value(name, value) for name, value in fixed.items()},
            "sweep": {name: _axis(name, values, f"{device}.{name}") for name, values in axes.items()}}
    if missing:
        lines = [f"  {device}: {name} (swept in stage {previous})" for device, previous, name in missing]
        device, previous, name = missing[0]
        raise ValueError(
            f"Stage {stage_name!r} fixes the values chosen in earlier stages, but these have none:\n"
            + "\n".join(lines)
            + f"\nReview the earlier summary.md, then set e.g. \"chosen\": {{\"{name}\": {{\"{device}\": "
              f"VALUE}}}} in stage {previous!r} of {plan['path']}, or pass --fix {device}:{name}=VALUE.")
    return resolved
