import csv


def log_run(csv_path, **fields) -> None:
    """Append a row in CSV header order. Missing fields are blank."""
    with open(csv_path, "r", encoding="utf-8", newline="") as csv_file:
        header = next(csv.reader(csv_file), None)
        if not header:
            raise ValueError("Run log must have a CSV header.")
    with open(csv_path, "a", encoding="utf-8", newline="") as csv_file:
        csv.DictWriter(csv_file, fieldnames=header, lineterminator="\n").writerow(fields)
