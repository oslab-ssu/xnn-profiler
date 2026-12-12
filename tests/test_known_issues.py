"""Regression tests for defects found in the 2026-11-26 code review.

Each test states the contract the code must meet. A test fails while its defect is
present and becomes a regular regression guard once fixed. Kept apart from
`test_schema.py` so the contract suite stays green while fixes are pending.

Tests that need torch/snntorch are skipped (not passed) without them; run with the
measuring venv:  venv/bin/python tests/test_known_issues.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


class Skip(Exception):
    pass


def need_torch():
    try:
        import torch  # noqa: F401
        import snntorch  # noqa: F401
    except ImportError as e:
        raise Skip(f"needs torch and snntorch ({e.name})")


# Lines printed by torch-mlir 20260401 (linalg-on-tensors) for each Conv variant.
# Expected MACs follow the hook formula (torch_hooks.macs_of): out elements x in/groups x kernel.
CONV_VARIANTS = {
    "nn.Conv2d(4,8,3,padding=1,groups=2)": (
        "linalg.conv_2d_ngchw_gfchw",
        "%2 = linalg.conv_2d_ngchw_gfchw {dilations = dense<1> : vector<2xi64>, strides = "
        "dense<1> : vector<2xi64>} ins(%expanded, %expanded_1 : tensor<2x2x2x12x12xf32>, "
        "tensor<2x4x2x3x3xf32>) outs(%1 : tensor<2x2x4x10x10xf32>) -> tensor<2x2x4x10x10xf32>",
        2 * 8 * 10 * 10 * 2 * 9),
    "nn.Conv2d(4,4,3,padding=1,groups=4)": (
        "linalg.depthwise_conv_2d_nchw_chw",
        "%2 = linalg.depthwise_conv_2d_nchw_chw {dilations = dense<1> : vector<2xi64>, "
        "strides = dense<1> : vector<2xi64>} ins(%padded, %collapsed : tensor<2x4x12x12xf32>, "
        "tensor<4x3x3xf32>) outs(%1 : tensor<2x4x10x10xf32>) -> tensor<2x4x10x10xf32>",
        2 * 4 * 10 * 10 * 1 * 9),
    "nn.Conv1d(4,8,3)": (
        "linalg.conv_1d_ncw_fcw",
        "%2 = linalg.conv_1d_ncw_fcw {dilations = dense<1> : vector<1xi64>, strides = "
        "dense<1> : vector<1xi64>} ins(%arg0, %cst_0 : tensor<2x4x10xf32>, tensor<8x4x3xf32>) "
        "outs(%1 : tensor<2x8x8xf32>) -> tensor<2x8x8xf32>",
        2 * 8 * 8 * 4 * 3),
}


def test_contraction_macs_conv_variants():
    """Issue 1a: grouped, depthwise and 1-D convolutions must yield static MACs.

    Returning None makes the IR MAC of such a layer 0, which reads as "the compiler
    removed this computation".
    """
    from xnnprof.collect.mlir_static import contraction_macs
    bad = []
    for what, (op, line, want) in CONV_VARIANTS.items():
        got = contraction_macs(op, line)
        if got != want:
            bad.append(f"{what} -> {op}: got {got}, want {want:,}")
    assert not bad, "; ".join(bad)


def _crosscheck_trace(ir_linalg: dict) -> dict:
    """Minimal nsys-merged trace: one Linear layer, one region, given IR entry."""
    return {"traceEvents": [], "xnn": {
        "run_id": "r", "model_id": "fcsnn", "timesteps": 1, "batch": 1,
        "layers": [{"layer_id": "fc2", "op_type": "Linear", "calls": 1, "macs": 640000}],
        "regions": [{"region_id": 0, "layer_id": "fc2", "timestep": 0, "ts_us": 0.0,
                     "dur_us": 1.0, "gpu": {"kernels": 2, "kernel_us": 11.5},
                     "ir": {"linalg": ir_linalg}}],
        "sources": [{"collector": "mlir_static", "status": "captured",
                     "attribution": "static-name"}],
    }}


def _run_crosscheck(trace: dict) -> subprocess.CompletedProcess:
    d = tempfile.mkdtemp()
    os.makedirs(os.path.join(d, "fcsnn"))
    with open(os.path.join(d, "fcsnn", "xnn-trace.json"), "w") as f:
        json.dump(trace, f)
    return subprocess.run([sys.executable, os.path.join(REPO, "tools", "crosscheck"),
                           "--nsys", d, "--models", "fcsnn"],
                          capture_output=True, text=True)


def test_crosscheck_flags_missing_ir_macs():
    """Issue 1b: a layer with executed MACs whose IR region has no MAC count (and was not
    eliminated) must fail the IR MAC == hook MAC invariant, not be skipped."""
    p = _run_crosscheck(_crosscheck_trace({"ops": 7, "shared_ops": 0}))
    assert p.returncode != 0, ("crosscheck passed with executed MACs 640,000 and no IR "
                               "MACs:\n" + p.stdout[-400:])


def test_crosscheck_still_passes_when_consistent():
    """Guard for the fix of 1b: matching MACs and eliminated regions still pass."""
    ok = _run_crosscheck(_crosscheck_trace({"ops": 7, "macs": 640000}))
    assert ok.returncode == 0, ok.stdout[-400:]
    gone = _run_crosscheck(_crosscheck_trace({"ops": 0, "eliminated": True}))
    assert gone.returncode == 0, gone.stdout[-400:]


def test_targets_not_nested():
    """Issue 2: no instrumented module may contain another instrumented module.

    A parent region covering a child double-counts time, and nsys/ncu project the same
    kernels into both NVTX ranges. snntorch's SConv2dLSTM holds an nn.Conv2d.
    """
    need_torch()
    import torch.nn as nn
    import snntorch as snn
    from xnnprof.collect.torch_hooks import targets
    for cover in (False, True):
        m = nn.Sequential(snn.SConv2dLSTM(1, 4, 3), snn.Leaky(beta=0.9))
        names = [n for n, _ in targets(m, cover_leaves=cover)]
        nested = [(a, b) for a in names for b in names if b.startswith(a + ".")]
        assert not nested, f"cover_leaves={cover}: nested targets {nested} in {names}"


MOD_HEAD = 'module attributes {xnn.level = "%s"} {\n'
LINALG_WEIGHTS = MOD_HEAD % "linalg" + """\
  func.func @main(%arg0: tensor<2x1000xf32> loc(#loc1)) -> tensor<2x10xf32> {
    %cst_1 = arith.constant dense_resource<torch_tensor_10_1000_torch.float32> : tensor<10x1000xf32> loc(#loc2)
    return %arg0 : tensor<2x1000xf32> loc(#loc1)
  } loc(#loc1)
} loc(#loc1)
"""
LLVM_WEIGHTS = MOD_HEAD % "llvm_dialect" + """\
  llvm.mlir.global private constant @__constant_10x1000xf32(dense_resource<torch_tensor_10_1000_torch.float32> : tensor<10x1000xf32>) {addr_space = 0 : i32, alignment = 64 : i64} : !llvm.array<10 x array<1000 x f32>> loc(#loc1)
} loc(#loc1)
"""
LOCS = '#loc1 = loc("/x/linear.py":1:0)\n#loc2 = loc("fc2@t0"(#loc1))\n'


def test_static_memory_not_reported_as_zero():
    """Issue 3: a level that holds 10x1000 f32 weights (39.06 KB) must report them, or
    report None when it cannot. 0.0 claims the level has no static memory.

    Weights are `arith.constant dense_resource` at linalg and `llvm.mlir.global` at the
    LLVM dialect; only `memref.global` (bufferized) is counted today.
    """
    from xnnprof.collect.mlir_static import MlirStaticCollector
    from xnnprof.schema import Layer, Region, Trace
    d = tempfile.mkdtemp()
    for lv, body in (("linalg", LINALG_WEIGHTS), ("llvm_dialect", LLVM_WEIGHTS)):
        with open(os.path.join(d, f"m.{lv}.mlir"), "w") as f:
            f.write(LOCS + body)
    t = Trace(run_id="r", model_id="m", timesteps=1, batch=2)
    t.layers = [Layer("fc2", "Linear", calls=1, macs=20000)]
    t.regions = [Region(0, "fc2", 0, ts_us=0.0, dur_us=1.0)]
    MlirStaticCollector(d).collect(t)
    got = {lv.level: lv.static_memory_kb for lv in t.ir_levels}
    bad = {lv: kb for lv, kb in got.items() if kb is not None and kb != 39.06}
    assert not bad, f"want 39.06 KB or None, got {got}"


def test_observation_reset_from_module():
    """Issue 4: the spike observation's `state_reset` must describe the module, not a
    constant. A Leaky with reset_mechanism="zero" was written as "subtract"."""
    need_torch()
    import torch
    import torch.nn as nn
    import snntorch as snn
    from xnnprof.collect.torch_hooks import TorchHookCollector
    from xnnprof.schema import Trace

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc = nn.Linear(4, 6)
            self.lif = snn.Leaky(beta=0.9, reset_mechanism="zero")

        def forward(self, x):
            m = self.lif.init_leaky()
            for _ in range(3):
                s, m = self.lif(self.fc(x), m)
            return s

    torch.manual_seed(0)
    net = Net().eval()
    h = TorchHookCollector(emit_labels=False, membrane=False)
    h.attach(net)
    with torch.no_grad():
        net(torch.randn(2, 4) * 5)
    h.detach()
    t = Trace(run_id="r", model_id="m", timesteps=3, batch=2)
    h.collect(t, spike_dir=tempfile.mkdtemp())
    with open(os.path.splitext(t.spikes[0].path)[0] + ".json") as f:
        obs = json.load(f)
    assert obs["state_reset"] == "zero", f"state_reset={obs['state_reset']!r}"


def test_membrane_threshold_bins_match_spike_rule():
    """Guard: the arithmetic binning must agree with the spike rule at the two bins that
    carry meaning (mem < 0 -> bin 0, mem >= θ -> bin 65) for any θ, including values
    one ulp either side of 0 and θ. Interior bin edges may differ from `bucketize` by
    one bin for θ that is not a power of two (measured: 16 of 2M values at θ=0.7)."""
    need_torch()
    import torch
    from xnnprof.collect.torch_hooks import TorchHookCollector
    torch.manual_seed(0)
    for theta in (1.0, 0.7, 0.3, 1.5):
        th = torch.tensor(theta)
        edge = torch.stack([torch.tensor(0.0), th])
        v = torch.cat([edge, torch.nextafter(edge, edge - 1), torch.nextafter(edge, edge + 1),
                       torch.rand(200_000) * theta * 1.4 - 0.2 * theta])
        h = TorchHookCollector()
        h._theta["x"] = theta
        h._bucket("x", v)
        hist = h._hist["x"][0]
        assert int(hist[0]) == int((v < 0).sum()), f"θ={theta}: bin 0"
        assert int(hist[-1]) == int((v >= theta).sum()), f"θ={theta}: bin 65"
        assert int(hist.sum()) == v.numel()


TESTS = (test_contraction_macs_conv_variants, test_crosscheck_flags_missing_ir_macs,
         test_crosscheck_still_passes_when_consistent, test_targets_not_nested,
         test_static_memory_not_reported_as_zero, test_observation_reset_from_module,
         test_membrane_threshold_bins_match_spike_rule)


if __name__ == "__main__":
    failed = skipped = 0
    for fn in TESTS:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
        except Skip as e:
            skipped += 1
            print(f"  SKIP  {fn.__name__}: {e}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL  {fn.__name__}: {e}")
    print(f"\n{len(TESTS) - failed - skipped} passed, {failed} failed, {skipped} skipped")
    sys.exit(1 if failed else 0)
