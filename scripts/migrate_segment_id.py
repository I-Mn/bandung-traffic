
import csv
import json
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"

OLD_ID = "cimahi"
NEW_ID = "amir_machmud"


def migrate_csv(path):
    with open(path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames or "segment_id" not in reader.fieldnames:
            return

        rows = list(reader)
        changed = 0

        for row in rows:
            if row["segment_id"] == OLD_ID:
                row["segment_id"] = NEW_ID
                changed += 1

        if changed == 0:
            return

        shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))

        with open(path, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=reader.fieldnames
            )
            writer.writeheader()
            writer.writerows(rows)

        print(f"{path.name}: migrated {changed} rows")


def migrate_json_value(value):
    if isinstance(value, dict):
        updated = {}

        for key, item in value.items():
            new_key = NEW_ID if key == OLD_ID else key

            if key == "segment_id" and item == OLD_ID:
                item = NEW_ID

            updated[new_key] = migrate_json_value(item)

        return updated

    if isinstance(value, list):
        return [migrate_json_value(item) for item in value]

    return value


def migrate_json(path):
    with open(path, encoding="utf-8") as file:
        original = json.load(file)

    updated = migrate_json_value(original)

    if updated == original:
        return

    shutil.copy2(path, path.with_suffix(path.suffix + ".bak"))

    with open(path, "w", encoding="utf-8") as file:
        json.dump(updated, file, indent=4)

    print(f"{path.name}: migrated JSON identifiers")


def main():
    for path in DATA_DIR.glob("*.csv"):
        migrate_csv(path)

    for path in DATA_DIR.glob("*.json"):
        migrate_json(path)

    print("\nMigration completed.")


if __name__ == "__main__":
    main()
