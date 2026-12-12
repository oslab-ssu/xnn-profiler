"""Static census of the xNN framework's SNN IR (tensor or bufferized memref level).

The framework keeps the timestep loop as one `scf.for`, unlike the torch.export
path, which unrolls it. A contraction inside that loop therefore runs trip-count
times, and a contraction whose operands are all defined outside the loop computes
the same value at every step. Both facts are read from the IR text alone, so the
result can be compared with what the hooks counted during execution.

Only the constructs the framework's emitter produces are recognised. Anything
else is reported under `unrecognized` instead of being guessed.
"""

from __future__ import annotations

import re
from collections import Counter

_OP = re.compile(r"(?:^|=\s*|\s)([a-z_]+\.[a-z_0-9.]+)\b")
_DEF = re.compile(r"^\s*(%[\w#:, %]+?)\s*=")
_NAME = re.compile(r"%[\w]+")
_FOR = re.compile(r"scf\.for\s+(%\w+)\s*=\s*(%\w+)\s+to\s+(%\w+)\s+step\s+(%\w+)"
                  r"(?:\s*iter_args\((.*?)\))?")
_CONST = re.compile(r"^\s*(%\w+)\s*=\s*arith\.constant\s+(-?\d+)\s*:\s*index")
_ARGS = re.compile(r"func\.func\s+@\w+\((.*?)\)\s*(?:->|\{)", re.S)
_SHAPED = re.compile(r"(?:tensor|memref)<([0-9x]+)x[a-z0-9]+>")
_INS = re.compile(r"ins\((.*?)\s*:\s*(.*?)\)\s*outs")

CONTRACTIONS = ("linalg.matmul",)
UNCOUNTED_CONTRACTIONS = ("linalg.conv", "linalg.batch_matmul", "linalg.matvec")


def _dims(type_text: str) -> list[int]:
    m = _SHAPED.search(type_text)
    return [int(d) for d in m.group(1).split("x")] if m else []


def analyze(text: str) -> dict:
    """Op counts, loop trip counts and per-contraction MACs of one IR module."""
    lines = text.splitlines()
    consts = {m.group(1): int(m.group(2)) for m in map(_CONST.match, lines) if m}
    sig = _ARGS.search(text)
    outside = set(_NAME.findall(sig.group(1))) if sig else set()

    ops: Counter = Counter()
    contractions: list[dict] = []
    unrecognized: Counter = Counter()
    loops: list[dict] = []          # open loops, innermost last
    depth = 0
    for line in lines:
        code = line.split("//", 1)[0]
        if not code.strip():
            continue
        for op in _OP.findall(code):
            if op.split(".", 1)[0] in ("arith", "linalg", "tensor", "memref", "scf",
                                       "snn", "func", "bufferization", "math",
                                       "affine", "llvm", "cf"):
                ops[op] += 1
        m = _FOR.search(code)
        if m:
            iv, lo, hi, step, iters = m.groups()
            trip = None
            if all(v in consts for v in (lo, hi, step)) and consts[step] > 0:
                trip = max(0, -(-(consts[hi] - consts[lo]) // consts[step]))
            inner = {iv} | set(re.findall(r"(%\w+)\s*=", iters or ""))
            result = _DEF.match(code)
            if result:
                (loops[-1]["defined"] if loops else outside).update(_NAME.findall(result.group(1)))
            loops.append({"trip": trip, "open_depth": depth, "defined": inner, "opened": False})
        elif loops and not loops[-1]["opened"]:
            # iter_args continued on the lines before the body's opening brace
            loops[-1]["defined"].update(re.findall(r"(%\w+)\s*=", code))
        else:
            d = _DEF.match(code)
            if d:
                names = set(_NAME.findall(d.group(1)))
                (loops[-1]["defined"] if loops else outside).update(names)

        if any(c in code for c in CONTRACTIONS) and "ins(" in code:
            ins = _INS.search(code)
            if ins:
                operands = _NAME.findall(ins.group(1))
                types = [t.strip() for t in re.split(r",\s*(?=(?:tensor|memref)<)", ins.group(2))]
                a, b = (_dims(t) for t in types[:2])
                macs = a[0] * a[1] * b[1] if len(a) == 2 and len(b) == 2 and a[1] == b[0] else None
                loop_defined = set().union(*(l["defined"] for l in loops)) if loops else set()
                trip = 1
                for l in loops:
                    trip = trip * l["trip"] if (trip is not None and l["trip"] is not None) else None
                contractions.append({
                    "op": "linalg.matmul", "operands": operands,
                    "shape": [a, b], "macs_per_call": macs,
                    "in_loop": bool(loops), "trip": trip,
                    "loop_invariant": bool(loops) and not (set(operands) & loop_defined),
                })
        elif any(u in code for u in UNCOUNTED_CONTRACTIONS):
            unrecognized[next(u for u in UNCOUNTED_CONTRACTIONS if u in code)] += 1

        depth += code.count("{") - code.count("}")
        if loops and depth > loops[-1]["open_depth"]:
            loops[-1]["opened"] = True
        while loops and loops[-1]["opened"] and depth <= loops[-1]["open_depth"]:
            closed = loops.pop()
            (loops[-1]["defined"] if loops else outside).update(closed["defined"])

    executed = [c["macs_per_call"] * c["trip"] for c in contractions
                if c["macs_per_call"] is not None and c["trip"] is not None]
    redundant = [c["macs_per_call"] * (c["trip"] - 1) for c in contractions
                 if c["loop_invariant"] and c["macs_per_call"] is not None and c["trip"]]
    complete = (len(executed) == len(contractions)) and not unrecognized
    return {
        "ops": sum(ops.values()),
        "op_types": dict(ops.most_common()),
        "contractions": contractions,
        "static_macs": sum(executed) if complete else None,
        "loop_invariant_macs": sum(redundant) if complete else None,
        "unrecognized": dict(unrecognized),
    }
