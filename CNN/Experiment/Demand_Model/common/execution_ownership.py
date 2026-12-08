"""Explicit executable membership for candidates with external tensor inputs."""
import re


def explicit_execution_module_ids(row):
    value = row.get('execution_modules')
    if value is None or value == '' or value == '-':
        return None
    if not isinstance(value, str):
        raise ValueError('execution_modules must be comma-separated module labels')
    labels = [part.strip() for part in value.split(',')]
    if not labels or any(not re.fullmatch(r'M\d+', part) for part in labels):
        raise ValueError('invalid explicit execution_modules')
    ids = [int(part[1:]) for part in labels]
    listed = {part.strip() for part in str(row.get('modules', '')).split(',')}
    if len(ids) != len(set(ids)) or not set(labels) <= listed:
        raise ValueError('duplicate or unlisted executable module')
    return ids
