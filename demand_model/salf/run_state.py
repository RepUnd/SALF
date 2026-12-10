"""Fail-closed publication of pipeline summaries, including interrupted reruns."""

import errno
import hashlib
import inspect
import json
import os
import shutil
import uuid
from functools import wraps
from pathlib import Path

from common.sweep_cache import file_sha256, load_json, stable_key, write_json_atomic


# Files emitted by the current pipelines and by the earlier timing pipeline.
# Keep user files and subdirectories in a reused output directory.
RUN_OUTPUT_FILES = (
    "summary.json", "profile.json", "module_screening.json",
    "stage1.json", "stage2.json", "stage3.json", "stage4.json",
    "behavior_validation.json", "cost_contract.json", "detect_region_audit.json",
    "detect_region_changes.csv", "detect_region_reference.json", "detect_region_tile_changes.csv",
    "inter_module_screening.json", "legality_certificates.json", "lifetime_alignment.json",
    "structural_screening_candidates.json", "stage1_stage2_structural_candidates.csv",
    "stage2_strategy_configurations.csv", "stage3_selected_segments.csv",
    "stage3_stage4_cost_reconciliation.csv", "stage3_stage4_cost_reconciliation.json",
    "stage4_event_replay.json", "stage4_execution_plan.json", "stage4_partition_search.json",
)


def buffer_peak_label(summary):
    if summary.get("stage4_schedule") == "prefetch":
        return "Peak concurrent Feature Map reservation (prefetch timing model)"
    if summary.get("stage4_timing_mode"):
        return f"Peak Feature Map reservation (timing model: {summary['stage4_timing_mode']})"
    if summary.get("memory_schedule") == "serial-segments-materialized-boundaries-v1":
        return "Peak reserved Feature Map buffer (serial segment upper bound)"
    if summary.get("model_family") in ("edsr_x2", "local", "resnet50") and "segments" in summary:
        return "Peak reserved Feature Map buffer (largest selected segment reservation)"
    return "Peak Feature Map buffer (schedule unspecified)"


def peak_reserved_buffer_bytes(summary):
    """Read the frame reservation from current or earlier run summaries."""
    if "stage4_peak_reserved_buffer_B" in summary:
        return summary["stage4_peak_reserved_buffer_B"]
    return summary["stage4_peak_live_buffer_B"]


def load_completed_summary(root, *, expected_config_fingerprint=None):
    """Return a verified current summary, or None (including legacy outputs)."""
    root = Path(root)
    try:
        before = (root / 'run_manifest.json').read_bytes()
        manifest = json.loads(before)
        if manifest.get('schema_version') != 1 or manifest.get('status') != 'complete':
            return None
        fingerprint = manifest['config_fingerprint']
        if expected_config_fingerprint is not None and fingerprint != expected_config_fingerprint:
            return None
        if stable_key(manifest['configuration'], length=64) != fingerprint:
            return None
        raw = (root / 'summary.json').read_bytes()
        if hashlib.sha256(raw).hexdigest() != manifest['summary_sha256']:
            return None
        summary = json.loads(raw)
        if (summary.get('run_id') != manifest['run_id'] or
                summary.get('config_fingerprint') != fingerprint):
            return None
        # A writer invalidates the manifest before touching the artifacts.
        if (root / 'run_manifest.json').read_bytes() != before:
            return None
        return summary
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def tracked_run(function):
    """Publish completion last; retain old results as history, never as current."""
    signature = inspect.signature(function)

    @wraps(function)
    def run(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        root = Path(bound.arguments['out_dir'])
        root.mkdir(parents=True, exist_ok=True)
        with (root / '.run.lock').open('a+b') as lock:
            try:
                if os.name == 'nt':
                    import msvcrt
                    # Every writer locks byte zero, even when the file is empty.
                    lock.seek(0)
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                if exc.errno not in (errno.EAGAIN, errno.EACCES, errno.EWOULDBLOCK):
                    raise
                raise RuntimeError(f'Another pipeline run owns {root}') from exc
            run_id = uuid.uuid4().hex
            manifest_path = root / 'run_manifest.json'
            previous = manifest_path.read_bytes() if manifest_path.exists() else None
            manifest = dict(schema_version=1, run_id=run_id, status='running')
            write_json_atomic(manifest_path, manifest)
            try:
                if previous is not None or (root / 'summary.json').is_file() or (root / 'stage4_partition_search.json').is_file():
                    history = root / 'run_history' / run_id
                    history.mkdir(parents=True)
                    if previous is not None:
                        (history / 'run_manifest.json').write_bytes(previous)
                    profile_source = bound.arguments.get('profile_json')
                    for name in RUN_OUTPUT_FILES:
                        artifact = root / name
                        if artifact.is_file():
                            if profile_source is not None and artifact.resolve() == Path(profile_source).resolve():
                                # The evaluator still needs to read this file as input.
                                shutil.copy2(artifact, history / name)
                            else:
                                artifact.replace(history / name)
                config = {k: str(v) if isinstance(v, Path) else v
                          for k, v in bound.arguments.items() if k != 'out_dir'}
                config['input_sha256'] = {
                    k: file_sha256(bound.arguments[k])
                    for k in ('profile_json', 'hardware_config') if k in bound.arguments
                }
                trace_dir = bound.arguments.get('trace_dir')
                if trace_dir is not None and bound.arguments.get('stage4_timing_mode') != 'analytical':
                    config['trace_sha256'] = {
                        str(p.resolve()): file_sha256(p)
                        for p in sorted(Path(trace_dir).glob('yolov8n_*_latency.json'))
                    }
                config['publication_contract'] = 'verified-summary-v1'
                manifest.update(configuration=config,
                                config_fingerprint=stable_key(config, length=64))
                write_json_atomic(manifest_path, manifest)
                result = function(*args, **kwargs)
                summary = result['summary']
                # Existing analysis scripts can still read summaries written by newer pipelines.
                if 'stage4_peak_reserved_buffer_B' in summary:
                    summary['stage4_peak_live_buffer_B'] = summary['stage4_peak_reserved_buffer_B']
                if 'fm_buffer_kib' in summary:
                    summary['fm_buffer_kb'] = summary['fm_buffer_kib']
                summary.update(run_id=run_id, config_fingerprint=manifest['config_fingerprint'])
                write_json_atomic(root / 'summary.json', summary)
                manifest.update(status='complete', summary_sha256=file_sha256(root / 'summary.json'))
                write_json_atomic(manifest_path, manifest)
                return result
            except BaseException as exc:
                manifest.update(status='failed', error_type=type(exc).__name__, error=str(exc))
                write_json_atomic(manifest_path, manifest)
                raise
    return run


def load_sweep_summary(root, *, point_key, analysis_key):
    """Require both sweep provenance and the pipeline's completion certificate."""
    try:
        point = load_json(Path(root) / 'point_manifest.json')
        if any(point.get(k) != v for k, v in dict(
                status='complete', point_key=point_key, analysis_key=analysis_key).items()):
            return None
        summary = load_completed_summary(root)
        if summary is None or point['artifact_sha256']['summary.json'] != file_sha256(
                Path(root) / 'summary.json'):
            return None
        return summary
    except (OSError, ValueError, KeyError, TypeError):
        return None
