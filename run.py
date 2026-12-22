"""Compare two support routers on the same labelled cases."""

import argparse
import json
import re
import sys
from pathlib import Path

import ollama_router
from router import fit, tokens

ROOT = Path(__file__).resolve().parent
LANGS = ("EN", "HI-EN")
HANDOFF = re.compile(
    r"\b(?:i need (?:an? )?(?:agent|human)|connect me to (?:an? )?(?:person|agent)"
    r"|(?:insaan|agent) se baat (?:karni hai|karao))\b", re.I
)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def validate_cases(cases):
    if not isinstance(cases, list) or not cases:
        raise ValueError("No cases")
    seen = set()
    for row in cases:
        if not isinstance(row, dict) or set(row) != {"id", "lang", "text", "expected"}:
            raise ValueError("Invalid case fields")
        if not all(isinstance(x, str) and x.strip() for x in row.values()):
            raise ValueError("Empty or non-text case field")
        if row["lang"] not in LANGS or row["expected"] not in ollama_router.ROUTES:
            raise ValueError("Unknown language or expected route")
        if not re.fullmatch(r"[A-Z][A-Z0-9_-]*", row["id"]) or row["id"] in seen:
            raise ValueError("Invalid or duplicate case ID")
        seen.add(row["id"])
    for lang in LANGS:
        if not any(c["expected"] == "human" and c["lang"] == lang for c in cases):
            raise ValueError("Each language needs a handoff case")


def index(rows, ids):
    if not isinstance(rows, list):
        raise ValueError("Expected a list of predictions")
    results = {}
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"id", "route"}:
            raise ValueError("Expected id and route")
        key = row["id"]
        if not isinstance(key, str) or key not in ids or key in results:
            raise ValueError("Unknown or duplicate prediction ID")
        if row["route"] not in ollama_router.ROUTES:
            raise ValueError("Invalid route")
        results[key] = row["route"]
    if results.keys() != ids:
        raise ValueError("Missing predictions")
    return results


def compare(cases, baseline, candidate):
    validate_cases(cases)
    ids = {row["id"] for row in cases}
    old, new = index(baseline, ids), index(candidate, ids)
    rows = []
    for c in cases:
        key, target = c["id"], c["expected"]
        before, after = old[key] == target, new[key] == target
        change = {(True, True): "pass", (False, True): "fixed",
                  (True, False): "regression", (False, False): "still failing"}[before, after]
        rows.append({**c, "baseline": old[key], "candidate": new[key], "change": change})

    counts = {}
    for group in ("All", *LANGS):
        subset = [r for r in rows if group == "All" or r["lang"] == group]
        counts[group] = {name: sum(r[name] == r["expected"] for r in subset)
                         for name in ("baseline", "candidate")}
        counts[group]["total"] = len(subset)

    failures = []
    if counts["All"]["candidate"] * 10 < len(rows) * 9:
        failures.append("Overall accuracy below 90%")
    for lang in LANGS:
        if counts[lang]["candidate"] < counts[lang]["baseline"]:
            failures.append(f"{lang} accuracy fell")
    for r in rows:
        if r["expected"] == "human" and r["candidate"] != "human":
            failures.append(f"{r['id']} missed a required human handoff")
    return {"decision": "BLOCK" if failures else "ALLOW", "reasons": failures,
            "scores": counts, "cases": rows}


def predict(cases, classifier):
    return [{"id": c["id"], "route": classifier(c["text"])} for c in cases]


def run(args):
    cases = read(ROOT / "cases.json")
    validate_cases(cases)
    training = read(ROOT / "training.json")
    examples = {tuple(tokens(text)) for groups in training.values()
                for messages in groups.values() for text in messages}
    if any(tuple(tokens(c["text"])) in examples for c in cases):
        raise ValueError("Training message repeated in evaluation data")

    baseline = predict(cases, fit(training, ["EN"]))
    if args.predictions:
        source, candidate = "Imported predictions", read(args.predictions)
    elif args.model:
        source = "Ollama"
        candidate = predict(cases, lambda text: ollama_router.route(text, args.model))
    else:
        source = "Bilingual classifier"
        model = fit(training, LANGS)
        if args.guard:
            source += " with handoff rule"
            candidate = predict(cases, lambda text: "human" if HANDOFF.search(text) else model(text))
        else:
            candidate = predict(cases, model)
    return {"source": source, **compare(cases, baseline, candidate)}


def markdown(result):
    lines = ["# EvalPilot · Support routing", "",
             f"**{result['decision']}** · {result['source']} vs English-only classifier", ""]
    lines.extend(f"- {reason}" for reason in result["reasons"])
    if result["reasons"]:
        lines.append("")
    lines.extend(["| Cases | Baseline | Candidate |", "| --- | ---: | ---: |"])
    for group, value in result["scores"].items():
        n = value["total"]
        lines.append(f"| {group} | {value['baseline']}/{n} | {value['candidate']}/{n} |")
    lines.extend(["", "| ID | Language | Expected | Baseline | Candidate | Change |",
                  "| --- | --- | --- | --- | --- | --- |"])
    for row in result["cases"]:
        lines.append("| {id} | {lang} | {expected} | {baseline} | {candidate} | {change} |".format(**row))
    lines.extend(["", "Synthetic messages. Each case counts once. See [cases](cases.json) and [policy](DESIGN.md)."])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--guard", action="store_true", help="Prioritise explicit handoff phrases")
    options.add_argument("--model", help="Use an installed Ollama model as candidate")
    options.add_argument("--predictions", type=Path, help="Use JSON predictions as candidate")
    parser.add_argument("--json", action="store_true", help="Emit a JSON report")
    parser.add_argument("--enforce", action="store_true", help="Exit 1 when the gate blocks")
    args = parser.parse_args()
    try:
        result = run(args)
    except (ValueError, OSError) as exc:
        error = {"decision": "INCOMPLETE", "reason": str(exc)}
        print(json.dumps(error) if args.json else f"INCOMPLETE · {exc}",
              file=sys.stdout if args.json else sys.stderr)
        return 2
    print(json.dumps(result, indent=2) if args.json else markdown(result))
    return int(args.enforce and result["decision"] == "BLOCK")


if __name__ == "__main__":
    raise SystemExit(main())
