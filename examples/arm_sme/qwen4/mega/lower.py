"""Form straight-line regions from the SME code emitted by TileLang."""

from dataclasses import dataclass
from pathlib import Path
import re

from ..native.abi import signature

ENTRY = '__arm_locally_streaming __arm_new("za", "zt0") int32_t '


@dataclass(frozen=True)
class Stage:
    name: str
    types: tuple
    task: int | None
    source: str
    shared: bool = False
    split_rows: bool = False

    def invoke(self, args, worker="lane"):
        values = [
            worker if i == self.task else f"reinterpret_cast<{t}>({args}[{i}])" if t.endswith("*") else f"int32_t({args}[{i}])"
            for i, t in enumerate(self.types)
        ]
        return f"{self.name}({', '.join(values)})"


def lower_stage(kernel, index, shared=False, split_rows=False):
    # The CPU wrapper restores PrimFunc argument order, including unused buffers
    # and dynamic extents. Keep that order even when codegen prunes parameters.
    source = kernel.get_kernel_source()
    host = kernel.get_kernel_source(False)
    if source.count(ENTRY) != 1 or not host.startswith(source):
        raise ValueError("Expected a single TileLang SME2 entry and its CPU wrapper")
    name, _, definition = source.split(ENTRY)[1].partition("(")
    params, _, body = definition.partition(") {")
    wrapper = re.search(r"int32_t call\(([^)]*)\) \{", host[len(source) :])
    if not name.isidentifier() or not body.rstrip().endswith("}") or not wrapper:
        raise ValueError("Unsupported TileLang SME entry")
    names = [arg.split()[-1] for arg in wrapper[1].split(",")]
    types = signature(kernel)
    if len(names) != len(types) or len(set(names)) != len(names) or not all(n.isidentifier() for n in names):
        raise ValueError("Ambiguous SME wrapper arguments")
    task = getattr(kernel.adapter.prim_func.attrs, "tl.sme_parallel", None)
    task = names.index(str(task)) if task is not None else None
    arguments = [arg.split()[-1] for arg in params.split(",")]
    if not set(arguments).issubset(names) or f"{name}({', '.join(arguments)})" not in host[len(source) :]:
        raise ValueError("Unsupported SME wrapper invocation")
    if task is not None and types[task] != "int32_t":
        raise ValueError("Parallel task index must be int32")
    formal = ", ".join(f"{t} {n}" for t, n in zip(types, names, strict=True))
    symbol = f"stage_{index}"
    # Keep large batched activation workspaces in separate stack frames.
    # Otherwise Clang can reserve every projection's scratch simultaneously
    # and overflow the 512 KiB Darwin worker stack.
    prefix = "static __attribute__((noinline))" if shared else "INLINE"
    code = f"{prefix} int32_t {symbol}({formal}) STREAM {{" + body
    return Stage(symbol, types, task, code, shared, split_rows)


def partition(plan):
    """Each region begins with a fork (except the prologue) and ends before the next fork."""
    stages = {}
    regions = []
    entries = forks = tasks = 0
    for i, owner in enumerate(plan.owners):
        opcode = plan.table[20 * i]
        width = 1
        if opcode < 2:
            stage = ("append", "split")[opcode]
        else:
            kernel = owner[0]
            shared = i in getattr(plan, "shared", ())
            split_rows = i in getattr(plan, "split_rows", ())
            key = (kernel, shared, split_rows)
            if key not in stages:
                stages[key] = lower_stage(kernel, len(stages), shared, split_rows)
            stage = stages[key]
            if stage.task is not None:
                width = plan.table[20 * i + 4 + stage.task]
                if not 1 <= width <= 64:
                    raise ValueError("Unsupported worker count")
            calls = 1 if shared else getattr(plan, "batch", 1)
            tasks += calls * (width - 1)
            if split_rows:
                if width != 1 or shared:
                    raise ValueError("Only independent serial stages can split across rows")
                width = 2
            if opcode == 2:
                entries += calls * plan.table[20 * i + 8]
                stage = ("lookup", stage)
            else:
                entries += calls
        if not regions or width > 1:
            regions.append((width, []))
        regions[-1][1].append(stage)
        forks += int(width > 1)
    layout = {}
    offsets = []
    for width, region in regions:
        key = (width, tuple(region))
        offsets.append(layout.setdefault(key, len(layout)))
    metrics = dict(
        commands=len(plan.labels),
        wrappers=entries,
        entries=entries + tasks,
        forks=forks,
        regions=len(regions),
        region_types=len(layout),
        workers=max(w for w, _ in regions),
    )
    return list(stages.values()), list(layout), offsets, metrics


def emit_region(number, stages, batch=1, stride=0):
    lines = [f"case {number}: {{"]
    for j, stage in enumerate(stages):
        if j:
            lines.append("++i; if (elapsed) start = now();")
        if isinstance(stage, tuple):
            stage = stage[0]
        repeated = batch > 1 and not getattr(stage, "shared", False)
        args = f"calls[i + row * {stride}].a" if repeated else "calls[i].a"
        split = getattr(stage, "split_rows", False)
        expr = stage.invoke(args, "0" if split else "lane") if isinstance(stage, Stage) else f"{stage}({args}, position)"
        if repeated:
            start, step = ("lane", 2) if split else ("0", 1)
            lines.append(f"rc = 0; for (int row = {start}; row < {batch}; row += {step}) rc |= {expr};")
        else:
            lines.append(f"rc = {expr};")
        if not j:
            lines.append("""
            if (lane) {
              sync.done[lane].rc = rc;
              publish(sync.done[lane], epoch);
              break;
            }
            for (int w = 1; w < region.width; ++w) {
              wait_for(sync.done[w], epoch);
              rc |= sync.done[w].rc;
            }
            """)
        lines.append("if (rc) return -2-i; if (elapsed) elapsed[i] = now() - start;")
    return "\n".join(lines + ["break; }"])


def patches(plan):
    # Only RoPE, convolution and live KV lengths vary across steps.
    updates = []
    for i in range(len(plan.labels)):
        pos, length = plan.table[20 * i + 2 : 20 * i + 4]
        if pos:
            updates.append(f"calls[{i}].a[{pos - 1}] = position;")
        if length:
            updates.append(f"calls[{i}].a[{length - 1}] = position + 1;")
    body = "\n".join(updates)
    batch = getattr(plan, "batch", 1)
    if batch == 1:
        return body
    return f"for (int r = 0; r < {batch}; ++r) {{ auto *row = calls + r * {len(plan.labels)};\n" + body.replace("calls[", "row[") + "\n}"


def generate(plan, empty=None):
    stages, layout, offsets, metrics = partition(plan)
    source = Path(__file__).with_name("team.cc").read_text()
    source = source.replace("// PATCHES", patches(plan))
    regions = []
    cursor = 0
    for kind in offsets:
        width, region = layout[kind]
        regions.append(f"{{{kind},{cursor},{width}}}")
        cursor += len(region)
    schedule = f"constexpr int workers = {metrics['workers']};\nconstexpr Region schedule[] = {{" + ", ".join(regions) + "};"
    lookups = {s[1].name for _, region in layout for s in region if isinstance(s, tuple)}
    if len(lookups) > 1:
        raise ValueError("Only one shard lookup specialization supported")
    if lookups:
        source = source.replace("// LOOKUP", f"if ({lookups.pop()}(ids+i, shards[owner], lut, out+i*a[7], owner, 1)) return -1;")
    bodies = [stage.source if empty is None else stage.source.partition("{")[0] + "{" + empty for stage in stages]
    source = source.replace("// SCHEDULE", schedule).replace("// STAGES", "\n".join(bodies))
    cases = "\n".join(emit_region(i, region, getattr(plan, "batch", 1), len(plan.labels)) for i, (_, region) in enumerate(layout))
    return source.replace("// REGIONS", cases), metrics
