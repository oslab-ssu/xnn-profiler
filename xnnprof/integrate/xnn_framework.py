"""Attach xnn-profiler to the consortium xNN framework (snn-compiler-r1).

The framework offers two extension contracts, and each part of the profiler goes
where the contract allows it:

  observers   `ssu.run.summary`, `ssu.ir.census`
              Callbacks get a stage-record snapshot and file paths, never the model.
              They can only read what a stage already delivered.
  providers   `ssu.snntorch.profile`, `ssu.crosscheck`
              Hook measurement needs the live module, which observers do not get,
              so it runs as its own stage. It consumes the same committed
              `numpy.arguments` snapshot as the native run stage, so both measure
              the same input. Results leave as a portable `ssu.trace` value with
              every spike file as a sidecar, which the framework hashes.

Nothing here imports `xnn` at module import time: the framework package is
located by `use_framework()`.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path


def use_framework(root: str) -> None:
    """Make the framework's `xnn` package importable from a source checkout."""
    py = os.path.join(os.path.abspath(root), "python")
    if not os.path.isdir(os.path.join(py, "xnn")):
        raise FileNotFoundError(f"no xnn package under {py}")
    os.environ.setdefault("XNN_ROOT", os.path.abspath(root))
    if py not in sys.path:
        sys.path.insert(0, py)


def _primary(context, record: dict, port: str) -> Path:
    file = record["outputs"][port]["files"]["primary"]["path"]
    return (Path(context.directory) / file).resolve()


# --- observers --------------------------------------------------------------

def run_summary(context, record: dict) -> dict:
    """Layer 1: what the native run returned, in the profiler's vocabulary."""
    import numpy as np
    out = np.load(_primary(context, record, "outputs"), allow_pickle=False)
    native = record.get("native", {})
    t = native.get("semantics", {}).get("timesteps")
    return {
        "schema": "ssu.run.summary", "version": 1,
        "rate": out.reshape(-1).tolist(),
        "spike_counts": ([round(v * t) for v in out.reshape(-1).tolist()] if t else None),
        "predicted": int(out.reshape(-1).argmax()),
        "timesteps": t,
        "invocations": native.get("invocations"),
        "outputs_sha256": record["outputs"]["outputs"]["files"]["primary"]["sha256"],
    }


def ir_census(context, record: dict) -> dict:
    """Layer 3: op counts and contraction MACs of the IR this stage produced."""
    from .snn_ir import analyze
    ports = [p for p, v in record["outputs"].items() if v["kind"].endswith("_ir")]
    if not ports:
        raise ValueError("stage delivered no IR")
    port = ports[0]
    result = analyze(_primary(context, record, port).read_text())
    return {"schema": "ssu.ir.census", "version": 1, "kind": record["outputs"][port]["kind"],
            **result}


OBSERVERS = {"ssu.run.summary": run_summary, "ssu.ir.census": ir_census}


# --- providers --------------------------------------------------------------

def _profile(context, values, options):
    import numpy as np
    import torch
    from xnn.execution import Refused, Value
    from ..emit import trace_json
    from ..run import profile
    from ..weights import fingerprint

    if set(options) - {"timesteps", "model_id", "forward_kw"}:
        raise Refused("ssu.snntorch.profile accepts timesteps, model_id, forward_kw")
    module = values["source"].data
    if not isinstance(module, torch.nn.Module):
        raise Refused("ssu.snntorch.profile needs the caller's torch module")
    args = values["arguments"]
    x = np.load(args.path, allow_pickle=False)
    # Match the native ABI (float64) so a spike disagreement means a real
    # semantic difference, not float32 rounding near the threshold.
    model = copy.deepcopy(module).to(torch.float64).eval()
    out = context.directory / "profile"
    trace = profile(model, torch.from_numpy(x), model_id=options.get("model_id", "model"),
                    timesteps=options.get("timesteps"), batch=int(x.shape[0]),
                    out_dir=str(out), with_torch_profiler=False, full_trace=False,
                    op_tree=False, **options.get("forward_kw", {}))
    trace.env["weights_sha256"] = fingerprint(model)
    from xnn.execution import digest
    trace.env["input_sha256"] = digest(args.path)
    path = out / "xnn-trace.json"
    trace_json.write(trace, str(path))
    sidecars = {}
    for f in sorted((out / "spikes").glob("*")):
        sidecars["spikes/" + f.name] = f
    meta = {"model_id": trace.model_id, "timesteps": trace.timesteps,
            "batch": trace.batch, "dtype": "float64",
            "spike_layers": [s.layer_id for s in trace.spikes]}
    return {"trace": Value("ssu.trace", path=path, meta=meta, sidecars=sidecars)}


def _crosscheck(context, values, options):
    """Compare the native run, the hook trace and the compiled IR for one input."""
    import numpy as np
    from xnn.execution import Refused, Value, write_json
    from .snn_ir import analyze

    if options:
        raise Refused("ssu.crosscheck accepts no options")
    native = np.load(values["outputs"].path, allow_pickle=False).reshape(-1)
    t_native = values["outputs"].meta.get("semantics", {}).get("timesteps")
    trace = json.loads(Path(values["trace"].path).read_text())["xnn"]
    t = trace["timesteps"]
    if t_native is not None and t_native != t:
        raise Refused(f"timesteps differ: native {t_native}, trace {t}")
    sidecars = values["trace"].sidecars
    # The readout layer is the last spiking layer the hooks saw.
    readout = [s for s in trace["spikes"] if s["neurons"] == native.size]
    if not readout:
        raise Refused("no hooked spiking layer matches the native output width")
    last = readout[-1]
    spikes = np.load(sidecars["spikes/" + os.path.basename(last["path"])], allow_pickle=False)
    hook_rate = spikes.sum(axis=0).reshape(-1) / t
    ir = analyze(Path(values["ir"].path).read_text())
    hook_macs = sum(l["macs"] for l in trace["layers"])
    checks = {
        "readout_layer": last["layer_id"],
        "native_rate": native.tolist(),
        "hook_rate": hook_rate.tolist(),
        "rate_max_abs_diff": float(np.abs(native - hook_rate).max()),
        "rate_equal": bool(np.array_equal(native, hook_rate)),
        "native_predicted": int(native.argmax()),
        "hook_predicted": int(hook_rate.argmax()),
        "hook_macs": hook_macs,
        "ir_static_macs": ir["static_macs"],
        "macs_equal": ir["static_macs"] == hook_macs,
        "ir_loop_invariant_macs": ir["loop_invariant_macs"],
        "per_layer_spikes": {s["layer_id"]: s["metrics"].get("spikes")
                             for s in trace["spikes"]},
    }
    checks["passed"] = checks["rate_equal"] and checks["macs_equal"]
    path = context.directory / "crosscheck.json"
    write_json(path, checks)
    return {"report": Value("ssu.crosscheck", path=path,
                            meta={"passed": checks["passed"]})}


def providers():
    from xnn.execution import Port, Provider
    return [
        Provider("ssu.snntorch.profile", "1",
                 {"source": Port("snntorch.source"), "arguments": Port("numpy.arguments")},
                 {"trace": Port("ssu.trace")}, _profile),
        Provider("ssu.crosscheck", "1",
                 {"outputs": Port("numpy.outputs"), "trace": Port("ssu.trace"),
                  "ir": Port("snn.memref_ir")},
                 {"report": Port("ssu.crosscheck")}, _crosscheck),
    ]


# --- plans ------------------------------------------------------------------

def compile_plan(timesteps: int, weights_mode: str = "external"):
    """The framework's CPU compile stages, with the IR census on every IR stage."""
    from xnn.execution import Stage
    census = ("outputs", "ssu.ir.census")
    return [
        Stage("emit", "snntorch.emit", {"source": "model"}, {"module": "module"},
              options={"timesteps": timesteps, "weights_mode": weights_mode}),
        Stage("materialize", "snn.materialize", {"source": "module"}, {"ir": "tensor_ir"},
              observe=census),
        Stage("bufferize", "snn.bufferize", {"ir": "tensor_ir"}, {"ir": "memref_ir"},
              observe=census),
        Stage("link", "snn.cpu.link", {"ir": "memref_ir"}, {"library": "library"},
              observe=("outputs",)),
    ]


def run_plan(timesteps: int, model_id: str, forward_kw: dict | None = None):
    """Native run plus the profiler stages, joined on the same argument snapshot."""
    from xnn.execution import Stage
    return [
        Stage("arguments", "numpy.arguments", {"source": "x"}, {"arguments": "arguments"},
              observe=("outputs",)),
        Stage("run", "snn.cpu.run", {"library": "library", "arguments": "arguments"},
              {"outputs": "outputs"}, observe=("outputs", "ssu.run.summary")),
        Stage("profile", "ssu.snntorch.profile", {"source": "model", "arguments": "arguments"},
              {"trace": "trace"},
              options={"timesteps": timesteps, "model_id": model_id,
                       "forward_kw": dict(forward_kw or {})},
              observe=("outputs",)),
        Stage("crosscheck", "ssu.crosscheck",
              {"outputs": "outputs", "trace": "trace", "ir": "memref_ir"},
              {"report": "report"}, observe=("outputs",)),
    ]
