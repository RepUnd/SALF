import csv
import json
import math
import re
import sys
from dataclasses import dataclass
from pathlib import Path


DEMAND_MODEL_DIR = Path(__file__).resolve().parents[3]
if str(DEMAND_MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(DEMAND_MODEL_DIR))

from common.feasibility_utils import parse_float_or_none, parse_int_or_none
from common.module_graph_utils import module_type
from common.yolo_profile_utils import (
    detect_raw_head_demand,
    load_json,
    load_json_to_layer_demands,
    top_level_modules,
)


SELECTABLE_STATUSES = {"fusion-capable", "conditional-fusion-capable"}
STRICT_STATUSES = {"fusion-capable"}
BOUNDARY_STATUSES = {"boundary", "structural-boundary"}


@dataclass(frozen=True)
class HardwareConfig:
    name: str
    mac_count: int
    macs_per_cycle_per_unit: float
    freq_mhz: float
    compute_efficiency: float
    dram_bandwidth_GBps: float
    dram_efficiency: float
    target_fps: float

    @property
    def freq_hz(self) -> float:
        return self.freq_mhz * 1_000_000.0

    @property
    def compute_rate_macs_per_s(self) -> float:
        return (
            self.mac_count
            * self.macs_per_cycle_per_unit
            * self.freq_hz
            * self.compute_efficiency
        )

    @property
    def memory_rate_Bps(self) -> float:
        return self.dram_bandwidth_GBps * 1_000_000_000.0 * self.dram_efficiency

    @property
    def frame_budget_ms(self) -> float:
        if self.target_fps <= 0:
            return math.inf
        return 1000.0 / self.target_fps


def load_hardware_config(path: str | Path | HardwareConfig) -> HardwareConfig:
    if isinstance(path, HardwareConfig):
        return path
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    return HardwareConfig(
        name=str(data.get("name", Path(path).stem)),
        mac_count=int(data["mac_count"]),
        macs_per_cycle_per_unit=float(data.get("macs_per_cycle_per_unit", 1.0)),
        freq_mhz=float(data["freq_mhz"]),
        compute_efficiency=float(data.get("compute_efficiency", 1.0)),
        dram_bandwidth_GBps=float(data["dram_bandwidth_GBps"]),
        dram_efficiency=float(data.get("dram_efficiency", 1.0)),
        target_fps=float(data.get("target_fps", 30.0)),
    )


def read_csv_rows(path: str | Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def module_ids_from_text(text: str) -> list[int]:
    module_ids = []
    for part in str(text).split(","):
        part = part.strip()
        if not part or part == "-":
            continue
        if not part.startswith("M"):
            raise ValueError(f"Expected module label like M3, got: {part}")
        module_ids.append(int(part[1:]))
    return module_ids


def module_demands_by_id(
    json_path: str | Path,
    bytes_act: int,
    bytes_w: int,
    count_activation_ops: bool = False,
) -> dict[int, dict]:
    json_to_layer_demands = load_json_to_layer_demands()
    demands: dict[int, dict] = {}

    for row in json_to_layer_demands(
        json_path,
        bytes_act=bytes_act,
        bytes_w=bytes_w,
        count_activation_ops=count_activation_ops,
    ):
        module_id = int(str(row["idx"]).split(".", 1)[0])
        entry = demands.setdefault(
            module_id,
            {
                "module_id": module_id,
                "layers": 0,
                "macs": 0,
                "act_bytes": 0,
                "weight_bytes": 0,
                "total_bytes": 0,
            },
        )
        entry["layers"] += 1
        entry["macs"] += int(row.get("macs", 0))
        entry["act_bytes"] += int(row.get("ema_act_bytes", 0))
        entry["weight_bytes"] += int(row.get("ema_weight_bytes", 0))
        entry["total_bytes"] += int(row.get("ema_total_bytes", 0))

    # Replace the profiler's decoded top-level Detect placeholder (zero MACs,
    # [1,84,N] output) with the actual cv2/cv3 convolution demand ending at
    # the three raw head tensors. DFL/decode/NMS belong to terminal hardware.
    dump = load_json(Path(json_path))
    for item in top_level_modules(dump):
        if module_type(item) != "Detect":
            continue
        module_id = int(item["index"])
        raw = detect_raw_head_demand(
            dump,
            module_id,
            bytes_act=bytes_act,
            bytes_w=bytes_w,
        )
        demands[module_id] = {"module_id": module_id, **raw}
    return demands


def aggregate_module_demands(module_ids: list[int], demands_by_module: dict[int, dict]) -> dict:
    out = {
        "module_count": len(module_ids),
        "layers": 0,
        "macs": 0,
        "act_bytes": 0,
        "weight_bytes": 0,
        "total_bytes": 0,
    }
    for module_id in module_ids:
        demand = demands_by_module.get(module_id, {})
        out["layers"] += int(demand.get("layers", 0))
        out["macs"] += int(demand.get("macs", 0))
        out["act_bytes"] += int(demand.get("act_bytes", 0))
        out["weight_bytes"] += int(demand.get("weight_bytes", 0))
        out["total_bytes"] += int(demand.get("total_bytes", 0))
    return out


def module_label(module_id: int) -> str:
    return f"M{module_id}"


def module_list(module_ids: list[int]) -> str:
    return ",".join(module_label(module_id) for module_id in module_ids) or "-"


def _module_label_to_id(text: str) -> int:
    if not text.startswith("M"):
        raise ValueError(f"Expected module label like M3, got: {text}")
    return int(text[1:])


def execution_module_ids_from_stage2_row(row: dict) -> list[int]:
    """Return modules that are actually executed by the Stage 2 segment.

    Branch candidates list the lateral source in `modules` because it is a
    data dependency, but Stage 3 should not charge its compute twice. For a
    topology such as `M13+M4->M14->M15`, only `M13,M14,M15` are executed by
    that fused segment; `M4` is an already-produced lateral input.
    """

    from common.execution_ownership import explicit_execution_module_ids
    explicit = explicit_execution_module_ids(row)
    if explicit is not None:
        return explicit

    topology = str(row.get("topology", ""))
    segment_type = str(row.get("segment_type", ""))
    if segment_type == "terminal-head":
        return module_ids_from_text(row.get("modules", ""))

    if "branch" not in segment_type and "+" not in topology:
        return module_ids_from_text(row.get("modules", ""))

    if not topology or "->" not in topology:
        return module_ids_from_text(row.get("modules", ""))

    parts = [part.strip() for part in topology.split("->") if part.strip()]
    if not parts:
        return module_ids_from_text(row.get("modules", ""))

    first_sources = [part.strip() for part in parts[0].split("+") if part.strip()]
    if not first_sources:
        return module_ids_from_text(row.get("modules", ""))

    labels = [first_sources[0]]
    labels.extend(parts[1:])

    module_ids = []
    for label in labels:
        match = re.fullmatch(r"M\d+", label)
        if match:
            module_id = _module_label_to_id(label)
            if module_id not in module_ids:
                module_ids.append(module_id)
    return module_ids or module_ids_from_text(row.get("modules", ""))


def select_stage2_segments(rows: list[dict], policy: str = "recommended+conditional") -> list[dict]:
    if policy == "recommended-only":
        allowed = STRICT_STATUSES
    elif policy == "recommended+conditional":
        allowed = SELECTABLE_STATUSES
    elif policy == "all-non-boundary":
        allowed = None
    elif policy == "all":
        return list(rows)
    else:
        raise ValueError(f"Unsupported segment selection policy: {policy}")

    selected = []
    for row in rows:
        status = str(row.get("status", ""))
        if allowed is None:
            if status not in BOUNDARY_STATUSES:
                selected.append(row)
        elif status in allowed:
            selected.append(row)
    return selected


def compute_time_s(macs: int | float, hw: HardwareConfig) -> float:
    rate = hw.compute_rate_macs_per_s
    if rate <= 0:
        return math.inf
    return float(macs) / rate


def memory_time_s(bytes_count: int | float, hw: HardwareConfig) -> float:
    rate = hw.memory_rate_Bps
    if rate <= 0:
        return math.inf
    return float(bytes_count) / rate


def roofline_time_s(macs: int | float, bytes_count: int | float, hw: HardwareConfig) -> tuple[float, float, float, str]:
    compute_s = compute_time_s(macs, hw)
    memory_s = memory_time_s(bytes_count, hw)
    latency_s = max(compute_s, memory_s)
    bottleneck = "compute" if compute_s >= memory_s else "memory"
    return compute_s, memory_s, latency_s, bottleneck


def retime_execution_plan(rows: list[dict], hw: HardwareConfig) -> list[dict]:
    """Recalculate roofline timing after changing the hardware configuration.

    The execution plan, including selected segments and tile-trace DRAM
    traffic, is preserved.  This is useful for bandwidth sweeps where the
    memory model changes but the fusion configuration must remain fixed.
    """

    retimed_rows = []
    for original in rows:
        row = dict(original)
        compute_s, memory_s, latency_s, bottleneck = roofline_time_s(
            row.get("macs", 0),
            row.get("dram_bytes", 0),
            hw,
        )
        row.update(
            {
                "compute_time_s": compute_s,
                "memory_time_s": memory_s,
                "latency_s": latency_s,
                "compute_time_ms": ms(compute_s),
                "memory_time_ms": ms(memory_s),
                "latency_ms": ms(latency_s),
                "bottleneck": bottleneck,
                "fps_if_alone": fps(latency_s),
                "real_time_pass_if_alone": real_time_pass(latency_s, hw),
            }
        )
        retimed_rows.append(row)
    return retimed_rows


def _timed_execution_row(
    *,
    case_type: str,
    unit_type: str,
    unit_id: str,
    modules: list[int],
    execution_modules: list[int],
    macs: int,
    dram_bytes: int,
    act_bytes: int,
    weight_bytes: int,
    hw: HardwareConfig,
    source: str,
    stage2_status: str = "-",
    stage2_segment_type: str = "-",
    dram_model: str = "-",
) -> dict:
    compute_s, memory_s, latency_s, bottleneck = roofline_time_s(macs, dram_bytes, hw)
    return {
        "case_type": case_type,
        "unit_type": unit_type,
        "unit_id": unit_id,
        "source": source,
        "modules": module_list(modules),
        "execution_modules": module_list(execution_modules),
        "module_count": len(execution_modules),
        "stage2_status": stage2_status,
        "stage2_segment_type": stage2_segment_type,
        "dram_model": dram_model,
        "macs": int(macs),
        "dram_bytes": int(dram_bytes),
        "act_bytes": int(act_bytes),
        "weight_bytes": int(weight_bytes),
        "compute_time_s": compute_s,
        "memory_time_s": memory_s,
        "latency_s": latency_s,
        "compute_time_ms": ms(compute_s),
        "memory_time_ms": ms(memory_s),
        "latency_ms": ms(latency_s),
        "bottleneck": bottleneck,
        "fps_if_alone": fps(latency_s),
        "real_time_pass_if_alone": real_time_pass(latency_s, hw),
        "start_module": min(execution_modules) if execution_modules else math.inf,
        "end_module": max(execution_modules) if execution_modules else -1,
    }


def build_baseline_module_rows(
    demands_by_module: dict[int, dict],
    hw: HardwareConfig,
    module_ids: list[int] | None = None,
) -> list[dict]:
    """Build layer-wise/no-fusion execution rows for each top-level module."""

    ids = sorted(demands_by_module) if module_ids is None else sorted(module_ids)
    rows = []
    for module_id in ids:
        demand = aggregate_module_demands([module_id], demands_by_module)
        rows.append(
            _timed_execution_row(
                case_type="baseline",
                unit_type="module",
                unit_id=module_label(module_id),
                modules=[module_id],
                execution_modules=[module_id],
                macs=demand["macs"],
                dram_bytes=demand["total_bytes"],
                act_bytes=demand["act_bytes"],
                weight_bytes=demand["weight_bytes"],
                hw=hw,
                source="profile_layerwise",
                dram_model="layerwise_act_plus_weight",
            )
        )
    return rows


def _segment_sort_key(row: dict) -> tuple:
    execution_modules = execution_module_ids_from_stage2_row(row)
    start = min(execution_modules) if execution_modules else math.inf
    status_rank = {
        "fusion-capable": 0,
        "conditional-fusion-capable": 1,
        "buffer-sensitive": 2,
        "analysis-only": 3,
    }.get(str(row.get("status", "")), 50)
    return (start, status_rank, -len(execution_modules), str(row.get("segment_id", "")))


def select_non_overlapping_stage2_segments(
    rows: list[dict],
    policy: str = "recommended+conditional",
) -> list[dict]:
    """Select Stage 2 segments whose execution modules do not overlap."""

    selected = []
    covered: set[int] = set()
    for row in sorted(select_stage2_segments(rows, policy=policy), key=_segment_sort_key):
        execution_modules = execution_module_ids_from_stage2_row(row)
        if not execution_modules:
            continue
        if any(module_id in covered for module_id in execution_modules):
            continue
        selected.append(row)
        covered.update(execution_modules)
    return selected


def _stage2_fused_act_bytes(row: dict) -> tuple[int | None, str]:
    traced = int_field(row, "trace_activation_ema_B", default=-1)
    if traced >= 0:
        return traced, str(
            row.get(
                "trace_activation_ema_model",
                "strategy_trace_activation_ema",
            )
        )
    direct = int_field(row, "fused_segment_read_write_B", default=-1)
    if direct >= 0:
        return direct, "stage2_fused_segment_read_write_B"

    unique_input_b = int_field(row, "unique_input_B", default=-1)
    output_tile_b = int_field(row, "output_buffer_B", default=-1)
    num_tiles = int_field(row, "num_tiles_total", default=-1)
    if unique_input_b >= 0 and output_tile_b >= 0 and num_tiles > 0:
        return (
            unique_input_b + output_tile_b * num_tiles,
            "stage2_unique_input_plus_tiled_output_approx",
        )

    return None, "baseline_act_fallback"


def build_fused_segment_rows(
    stage2_rows: list[dict],
    demands_by_module: dict[int, dict],
    hw: HardwareConfig,
    selection_policy: str = "recommended+conditional",
    non_overlapping: bool = True,
) -> list[dict]:
    """Build roofline rows for selected Stage 2 fused segments."""

    selected = (
        select_non_overlapping_stage2_segments(stage2_rows, policy=selection_policy)
        if non_overlapping
        else select_stage2_segments(stage2_rows, policy=selection_policy)
    )

    rows = []
    for stage2_row in selected:
        all_modules = module_ids_from_text(stage2_row.get("modules", ""))
        execution_modules = execution_module_ids_from_stage2_row(stage2_row)
        demand = aggregate_module_demands(execution_modules, demands_by_module)
        fused_act_b, fused_act_model = _stage2_fused_act_bytes(stage2_row)
        if fused_act_b is None:
            fused_act_b = demand["act_bytes"]

        dram_b = fused_act_b + demand["weight_bytes"]
        recompute_extra_macs = int_field(
            stage2_row, "recompute_extra_macs", default=0
        )
        timed_row = _timed_execution_row(
                case_type="fusion",
                unit_type="segment",
                unit_id=str(
                    stage2_row.get("configuration_id")
                    or stage2_row.get("segment_id", "")
                ),
                modules=all_modules,
                execution_modules=execution_modules,
                macs=demand["macs"] + max(recompute_extra_macs, 0),
                dram_bytes=dram_b,
                act_bytes=fused_act_b,
                weight_bytes=demand["weight_bytes"],
                hw=hw,
                source="stage2_resource",
                stage2_status=str(stage2_row.get("status", "-")),
                stage2_segment_type=str(stage2_row.get("segment_type", "-")),
                dram_model=fused_act_model + "+weights_once",
            )
        trace_cycles = int_field(stage2_row, "trace_compute_cycles", default=0)
        trace_mac_count = int_field(stage2_row, "trace_mac_count", default=0)
        if (
            trace_cycles > 0
            and trace_mac_count == hw.mac_count
            and hw.macs_per_cycle_per_unit == 1.0
        ):
            compute_s = trace_cycles / (hw.freq_hz * hw.compute_efficiency)
            memory_s = float(timed_row["memory_time_s"])
            latency_s = max(compute_s, memory_s)
            timed_row.update(
                {
                    "compute_time_s": compute_s,
                    "latency_s": latency_s,
                    "compute_time_ms": ms(compute_s),
                    "latency_ms": ms(latency_s),
                    "bottleneck": "compute" if compute_s >= memory_s else "memory",
                    "fps_if_alone": fps(latency_s),
                    "real_time_pass_if_alone": real_time_pass(latency_s, hw),
                    "cycle_model": stage2_row.get("strategy_compute_model", "-"),
                    "trace_compute_cycles": trace_cycles,
                }
            )
        timed_row.update(
            {
                "overlap_policy": stage2_row.get(
                    "selected_overlap_policy",
                    stage2_row.get("overlap_policy", "-"),
                ),
                "overlap_pattern": stage2_row.get("overlap_pattern", "-"),
                "d_ic": stage2_row.get("d_ic", "-"),
                "recompute_extra_macs": max(recompute_extra_macs, 0),
            }
        )
        rows.append(timed_row)
    return rows


def build_mixed_execution_plan(
    stage2_rows: list[dict],
    demands_by_module: dict[int, dict],
    hw: HardwareConfig,
    selection_policy: str = "recommended+conditional",
) -> list[dict]:
    """Build a plan where selected fused segments replace baseline modules."""

    selected_rows = select_non_overlapping_stage2_segments(
        stage2_rows,
        policy=selection_policy,
    )
    return build_execution_plan_from_selected_segments(
        selected_rows,
        demands_by_module=demands_by_module,
        hw=hw,
    )


def build_execution_plan_from_selected_segments(
    selected_stage2_rows: list[dict],
    demands_by_module: dict[int, dict],
    hw: HardwareConfig,
) -> list[dict]:
    """Build a complete execution plan from an explicit segment selection.

    The caller owns the selection policy. Selected fused segments replace the
    top-level modules they execute, and every uncovered module is emitted as a
    singleton execution unit so the resulting plan always covers the model.
    """

    fused_rows = build_fused_segment_rows(
        selected_stage2_rows,
        demands_by_module=demands_by_module,
        hw=hw,
        selection_policy="all",
        non_overlapping=False,
    )
    covered = set()
    for row in fused_rows:
        covered.update(module_ids_from_text(row["execution_modules"]))

    remaining_module_ids = [module_id for module_id in sorted(demands_by_module) if module_id not in covered]
    baseline_rows = build_baseline_module_rows(
        demands_by_module,
        hw=hw,
        module_ids=remaining_module_ids,
    )
    for row in baseline_rows:
        row["case_type"] = "fusion"
        row["source"] = "profile_layerwise_uncovered"

    return sorted([*fused_rows, *baseline_rows], key=lambda row: (row["start_module"], row["end_module"], row["unit_id"]))


def summarize_execution_plan(rows: list[dict], hw: HardwareConfig, case_type: str | None = None) -> dict:
    macs = sum(int(row.get("macs", 0)) for row in rows)
    dram_bytes = sum(int(row.get("dram_bytes", 0)) for row in rows)
    compute_s_total = sum(float(row.get("compute_time_s", 0.0)) for row in rows)
    memory_s_total = sum(float(row.get("memory_time_s", 0.0)) for row in rows)
    latency_s_total = sum(float(row.get("latency_s", 0.0)) for row in rows)
    compute_bound_units = sum(1 for row in rows if row.get("bottleneck") == "compute")
    memory_bound_units = sum(1 for row in rows if row.get("bottleneck") == "memory")
    bottleneck = "compute" if compute_s_total >= memory_s_total else "memory"

    return {
        "case_type": case_type or (str(rows[0].get("case_type", "-")) if rows else "-"),
        "execution_units": len(rows),
        "macs": macs,
        "dram_bytes": dram_bytes,
        "compute_time_s_sum": compute_s_total,
        "memory_time_s_sum": memory_s_total,
        "latency_s": latency_s_total,
        "compute_time_ms_sum": ms(compute_s_total),
        "memory_time_ms_sum": ms(memory_s_total),
        "latency_ms": ms(latency_s_total),
        "fps": fps(latency_s_total),
        "target_fps": hw.target_fps,
        "frame_budget_ms": hw.frame_budget_ms,
        "real_time_pass": real_time_pass(latency_s_total, hw),
        "bottleneck": bottleneck,
        "compute_bound_units": compute_bound_units,
        "memory_bound_units": memory_bound_units,
    }


def compare_baseline_vs_fusion(
    baseline_rows: list[dict],
    fusion_rows: list[dict],
    hw: HardwareConfig,
) -> dict:
    baseline = summarize_execution_plan(baseline_rows, hw, case_type="baseline")
    fusion = summarize_execution_plan(fusion_rows, hw, case_type="fusion")

    baseline_latency = float(baseline["latency_s"])
    fusion_latency = float(fusion["latency_s"])
    baseline_dram = int(baseline["dram_bytes"])
    fusion_dram = int(fusion["dram_bytes"])

    speedup = baseline_latency / fusion_latency if fusion_latency > 0 else math.inf
    latency_reduction = (
        (baseline_latency - fusion_latency) / baseline_latency
        if baseline_latency > 0
        else 0.0
    )
    dram_reduction = (
        (baseline_dram - fusion_dram) / baseline_dram
        if baseline_dram > 0
        else 0.0
    )

    return {
        "baseline_latency_ms": baseline["latency_ms"],
        "fusion_latency_ms": fusion["latency_ms"],
        "speedup": speedup,
        "latency_reduction_ratio": latency_reduction,
        "baseline_dram_bytes": baseline_dram,
        "fusion_dram_bytes": fusion_dram,
        "dram_reduction_ratio": dram_reduction,
        "baseline_fps": baseline["fps"],
        "fusion_fps": fusion["fps"],
        "target_fps": hw.target_fps,
        "baseline_real_time_pass": baseline["real_time_pass"],
        "fusion_real_time_pass": fusion["real_time_pass"],
        "baseline_bottleneck": baseline["bottleneck"],
        "fusion_bottleneck": fusion["bottleneck"],
        "baseline_execution_units": baseline["execution_units"],
        "fusion_execution_units": fusion["execution_units"],
    }


def ms(seconds: float) -> float:
    return seconds * 1000.0


def fps(latency_s: float) -> float:
    if latency_s <= 0:
        return math.inf
    return 1.0 / latency_s


def real_time_pass(latency_s: float, hw: HardwareConfig) -> str:
    return "yes" if ms(latency_s) <= hw.frame_budget_ms else "no"


def int_field(row: dict, key: str, default: int = 0) -> int:
    parsed = parse_int_or_none(row.get(key))
    return default if parsed is None else parsed


def float_field(row: dict, key: str, default: float = 0.0) -> float:
    parsed = parse_float_or_none(row.get(key))
    return default if parsed is None else parsed
