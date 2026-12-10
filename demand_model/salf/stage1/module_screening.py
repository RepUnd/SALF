"""Independent, tile-free validation of registered YOLOv8n module templates.

This report does not filter inter-module candidates or certify buffer/RTL
feasibility. Each module is expanded independently using its declared input
ports, so an unsupported module does not hide reports for later modules.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from common.yolo_profile_utils import top_level_modules
from salf.flat_op.attribute_contracts import ModuleContractError, require
from salf.flat_op.profile import ANALYSIS_GRANULARITY, SCHEMA_VERSION, FlatOpGraphView
from salf.flat_op.stage1 import assess_operation_group
from salf.flat_op.yolov8n import _Builder, _shape_list


CONTRACT_ID = 'yolov8n-intra-module-structure-v1'


def assess_yolov8n_module(dump: dict[str, Any], module: dict[str, Any]) -> dict[str, Any]:
    module_id = int(module['index'])
    kind = str(module.get('module_type', ''))
    row = {
        'module_id': f'M{module_id}', 'module_type': kind,
        'registered_model_id': None, 'structural_support': 'unsupported',
        'reason_codes': [], 'reasons': [], 'operation_ids': [], 'operation_paths': [],
        'input_contract': {'shapes': _shape_list(module.get('input_shape'))},
        'output_contract': None,
        'resource_feasibility': 'not-evaluated', 'rtl_validation': 'not-evaluated',
    }
    try:
        paths = [str(x.get('path')) for x in dump.get('layers', [])
                 if x.get('path') == f'model.{module_id}'
                 or str(x.get('path', '')).startswith(f'model.{module_id}.')]
        require(len(paths) == len(set(paths)), 'duplicate-profiler-path',
                f'M{module_id}: duplicate profiler records')
        builder = _Builder(dump, source_path='<module-screening>')
        shapes = row['input_contract']['shapes']
        require(bool(shapes), 'invalid-module-input', 'module has no declared inputs')
        refs = []
        for port, shape in enumerate(shapes):
            op = builder.add(op_type='ExternalInput', path=f'input.{port}', module_id=-1,
                             input_shapes=[shape], output_shapes=[shape], sources=[])
            refs.append((op, 0))
        outputs = builder.expand_module(module, refs)
        ids = [op['id'] for op in builder.operations if op['top_module_id'] == module_id]
        row['operation_ids'] = ids  # IDs are local to this module's report.
        row['operation_paths'] = [op['path'] for op in builder.operations
                                  if op['top_module_id'] == module_id]
        # No operation may silently acquire an extra, undeclared external input.
        require(len(builder.model_inputs) == len(shapes), 'unbound-internal-input',
                'expansion introduced undeclared input ports')
        profile = {
            'schema_version': SCHEMA_VERSION, 'analysis_granularity': ANALYSIS_GRANULARITY,
            'model_family': 'yolov8n', 'operations': builder.operations,
            'dependencies': builder.dependencies, 'model_inputs': builder.model_inputs,
            'model_outputs': [{'operation': op, 'output': port} for op, port in outputs],
        }
        view = FlatOpGraphView(profile)
        assessment = assess_operation_group(
            view, ids, registered_outputs=set(outputs) if kind == 'Detect' else None)
        require(assessment['supported'], assessment['reason_code'],
                f'M{module_id}: {assessment["reason_code"]}')
        row.update(
            structural_support='supported', registered_model_id=f'{CONTRACT_ID}:{kind}',
            reason_codes=['supported-registered-module'],
            output_contract={
                'kind': 'registered-three-raw-heads' if kind == 'Detect' else 'single-feature-map',
                'shapes': [view.operation(op)['output_shapes'][port] for op, port in outputs],
                'tensor_count': len(outputs),
                'excluded': ['DFL', 'decode', 'NMS'] if kind == 'Detect' else [],
            },
            stage2_requirements=assessment['cut_contract']['stage2_requirements'],
        )
    except (ValueError, KeyError, TypeError, IndexError) as error:
        row['reason_codes'] = [error.code if isinstance(error, ModuleContractError)
                               else 'invalid-module-structure']
        row['reasons'] = [str(error)]
    return row


def build_module_screening_report(dump: dict[str, Any], *, source: str = '<memory>') -> dict[str, Any]:
    modules = top_level_modules(dump)
    require(bool(modules), 'empty-module-graph', 'profile has no top-level modules')
    ids = [int(module['index']) for module in modules]
    require(len(ids) == len(set(ids)), 'duplicate-module-id', 'duplicate top-level module ids')
    rows = [assess_yolov8n_module(dump, module) for module in modules]
    supported = sum(row['structural_support'] == 'supported' for row in rows)
    return {
        'schema_version': 1, 'contract_id': CONTRACT_ID, 'source_profile': source,
        'scope': 'registered-template structural validation; no tile, SRAM or RTL admission',
        'operation_id_scope': 'local-to-each-module-report; operation_paths identify source records',
        'module_count': len(rows), 'supported_module_count': supported,
        'unsupported_module_count': len(rows) - supported,
        'all_modules_supported': supported == len(rows), 'modules': rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', type=Path)
    parser.add_argument('--output', type=Path, help='JSON report (stdout if omitted)')
    args = parser.parse_args()
    source_bytes = args.profile.read_bytes()
    report = build_module_screening_report(json.loads(source_bytes), source=str(args.profile.resolve()))
    report['source_sha256'] = hashlib.sha256(source_bytes).hexdigest()
    payload = json.dumps(report, indent=2) + '\n'
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload, encoding='utf-8')
    else:
        print(payload, end='')
    return 0 if report['all_modules_supported'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
