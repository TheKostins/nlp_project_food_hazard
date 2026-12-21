"""Strict ordered (hazard, product) pair reading for verification."""

import csv


def read_pairs(path, id_col, hazard_col, product_col, expected_ids):
    """Read pairs in file order, matching raw IDs strictly to str(expected_id).

    Raises ValueError on missing, extra, duplicate, reordered, or wrong IDs,
    malformed rows, or blank labels. Labels are never normalized.
    """
    expected_ids = list(expected_ids)
    if not expected_ids:
        raise ValueError("expected_ids must not be empty")
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("expected_ids contains duplicates")

    pairs = []
    with open(path, newline="", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh, strict=True)
        if reader.fieldnames and len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError(f"{path}: duplicate columns")
        for col in (id_col, hazard_col, product_col):
            if reader.fieldnames is None or col not in reader.fieldnames:
                raise ValueError(f"{path}: missing column {col!r}")
        for row in reader:
            i = len(pairs)
            if i >= len(expected_ids):
                raise ValueError(f"{path}: extra row after {len(expected_ids)} expected IDs")
            if None in row or None in row.values():
                raise ValueError(f"{path}: row {i + 1} has the wrong number of fields")
            raw_id = row.get(id_col)
            if raw_id is None:
                raise ValueError(f"{path}: row {i + 1} has missing fields")
            if raw_id != str(expected_ids[i]):
                raise ValueError(
                    f"{path}: row {i + 1} has ID {raw_id!r}, expected {expected_ids[i]!r}"
                )
            hazard = row.get(hazard_col)
            product = row.get(product_col)
            for col, value in ((hazard_col, hazard), (product_col, product)):
                if value is None:
                    raise ValueError(f"{path}: row {i + 1} is missing {col}")
                if not value.strip():
                    raise ValueError(f"{path}: row {i + 1} has blank {col}")
            pairs.append((hazard, product))
    if len(pairs) != len(expected_ids):
        raise ValueError(f"{path}: missing IDs {expected_ids[len(pairs):]}")
    return pairs
