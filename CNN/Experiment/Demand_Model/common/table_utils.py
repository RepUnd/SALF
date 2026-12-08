import csv
from pathlib import Path


def write_csv_rows(path: str | Path, rows: list[dict], fields: list[str]):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fields})


def print_aligned_table(
    rows: list[dict],
    fields: list[str],
    headers: dict[str, str],
    right_align: set[str] | None = None,
):
    right_align = right_align or set()
    table = [[str(row.get(field, "")) for field in fields] for row in rows]
    widths = [len(headers[field]) for field in fields]
    for row in table:
        for index, value in enumerate(row):
            widths[index] = max(widths[index], len(value))

    def fmt(values: list[str]) -> str:
        return "  ".join(
            values[index].rjust(widths[index]) if fields[index] in right_align else values[index].ljust(widths[index])
            for index in range(len(fields))
        )

    print(fmt([headers[field] for field in fields]))
    print(fmt(["-" * width for width in widths]))
    for row in table:
        print(fmt(row))
