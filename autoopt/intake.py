"""Read a benchmark contract and resolve its archived evidence before planning."""
import argparse
import json
from pathlib import Path

if __package__:
    from .paths import ROOT, course_root, availability, resolve_task, DISPLAY_NAMES
else:  # python3 autoopt/intake.py
    from paths import ROOT, course_root, availability, resolve_task, DISPLAY_NAMES
CARDS = ROOT / "tasks"


def read_evidence(path, entry):
    if "pointer" in entry:
        value = json.loads(path.read_text())
        for key in entry["pointer"]:
            value = value[key]
        return value
    prefix = entry["line_match"]
    matches = [line.strip() for line in path.read_text().splitlines()
               if line.lstrip().startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"expected one line beginning with {prefix!r}, found {len(matches)}")
    return matches[0]


def intake(task):
    task = resolve_task(task)
    card = json.loads((CARDS / f"{task}.json").read_text())
    course = course_root()
    archive_name = f"runs/paper-exp3-4tasks-audit/{task}/handoff.json"
    archive_path = ROOT / archive_name
    archived = json.loads(archive_path.read_text()).get("historical_evidence", []) if archive_path.is_file() else []
    paths = {key: course / relative for key, relative in card["sources"].items()}
    missing = [key for key, path in paths.items() if not path.is_file()]
    evidence = []
    for entry in card["evidence"]:
        key = entry["source"]
        item = dict(entry, path=card["sources"][key])
        try:
            item["value"] = read_evidence(paths[key], entry)
        except FileNotFoundError:
            prior = next((r for r in archived if r.get("source") == key and r.get("label") == entry["label"] and "value" in r), None)
            if prior:
                item.update(value=prior["value"], archive=archive_name)
            else:
                item["unavailable"] = "External benchmark input unavailable"
        except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
            item["unavailable"] = str(exc)
        evidence.append(item)
    return {**card, "task": task, "course_root": str(course), "evidence": evidence, "execution": availability(task),
            "missing_sources": missing}


def show(card):
    print(f"\n{DISPLAY_NAMES.get(card['task'], card['task'])}  {card['title']}\n{card['goal']}")
    for key, label in [("mutable_layers", "Editable layers"), ("frozen", "Invariants"),
                       ("profile", "Measurements"), ("resources", "Resources")]:
        print(f"  {label}  {' / '.join(card[key])}")
    for level in card["levels"]:
        print(f"  {level['name']}  {level['measure']} → {level['gate']}")
    for entry in card["evidence"]:
        value = entry.get("value", entry.get("unavailable"))
        source = " (archived)" if entry.get("archive") else ""
        print(f"  Evidence  {entry['label']}  {value}{source}")
    if card["missing_sources"]:
        print("  Missing inputs  " + ", ".join(card["missing_sources"]))
    if card["execution"]["hint"]:
        print("  Requirements  " + card["execution"]["hint"])
    print("  Next step  " + card["handoff"])


def main():
    known = sorted(path.stem for path in CARDS.glob("*.json"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", nargs="?", type=resolve_task, choices=known, metavar="TASK", help="Select " + ", ".join(DISPLAY_NAMES.values()) + " or list all by default")
    parser.add_argument("--json", action="store_true", help="Include input locations and evidence details")
    args = parser.parse_args()
    cards = [intake(task) for task in ([args.task] if args.task else known)]
    if args.json:
        print(json.dumps(cards, ensure_ascii=False, indent=2))
    else:
        for card in cards:
            show(card)


if __name__ == "__main__":
    main()
