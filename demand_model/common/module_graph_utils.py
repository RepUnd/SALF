from collections.abc import Iterable


def module_type(item: dict) -> str:
    return item.get("module_type") or "Unknown"


def module_label(module_id: int) -> str:
    return f"M{module_id}"


def module_list(values: Iterable[int]) -> str:
    return ",".join(module_label(value) for value in values) or "-"


def module_id_from_label(value: str) -> int:
    text = str(value)
    if text.startswith("M") and text[1:].isdigit():
        return int(text[1:])
    return int(text)


def label_sort_key(value: str, prefix: str) -> tuple[int, str]:
    text = str(value)
    if text.startswith(prefix) and text[len(prefix):].isdigit():
        return int(text[len(prefix):]), text
    return 10**9, text


def spatial_text(spatial: tuple[int, int] | None) -> str:
    if spatial is None:
        return "-"
    w, h = spatial
    return f"{w}x{h}"


def spatial_list_text(spatials: list[tuple[int, int]]) -> str:
    if not spatials:
        return "-"
    return " + ".join(f"{w}x{h}" for w, h in spatials)


def unique_spatials(shapes: list[tuple[int, int, int]]) -> list[tuple[int, int]]:
    seen = []
    for _, h, w in shapes:
        spatial = (w, h)
        if spatial not in seen:
            seen.append(spatial)
    return seen


def iter_edges(module_items: dict[int, dict], sources: dict[int, list[int]]) -> list[tuple[int, int]]:
    edges = []
    for dst_id, src_ids in sorted(sources.items()):
        for src_id in src_ids:
            if src_id in module_items and dst_id in module_items:
                edges.append((src_id, dst_id))
    return edges
