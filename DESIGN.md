# What should block a support router?

[Demo](README.md) · [Failing run](RESULTS.md) · [Guarded run](GUARDED.md)

```mermaid
flowchart TD
  T["Training examples"] --> B["English router"]
  T --> C["Bilingual router"]
  Q["Message text"] --> B
  Q --> C
  Q --> L["Optional local model"]
  C --> X["Choose one candidate"]
  L --> X
  F["Imported predictions"] --> X
  B --> J["Compare by case ID"]
  X --> J
  A["Expected routes"] --> J
  J --> P["Release policy"]
  P --> R["Markdown or JSON report"]
```

[router.py](router.py) learns word frequencies from [15 English and 15 Hinglish messages](training.json). The English baseline uses just the first 15. Both models use multinomial Naive Bayes with add-one smoothing and ignore unknown words. Ties favour the first label in the file, delivery. Inspect H5 for the risk of a default route.

[run.py](run.py) keeps the answer key outside prediction. It rejects exact training overlaps after tokenisation. The synthetic test cases were designed alongside the training data to expose failures. An independently labelled holdout is needed to estimate real accuracy.

## Release policy

The example business policy requires 90% accuracy overall, no drop in either language and every request for a human routed correctly. Use `--enforce` in CI to turn a blocked decision into a failing process.

| Exit | Meaning in enforcement mode | Next step |
| ---: | --- | --- |
| 0 | ALLOW | Review remaining case differences |
| 1 | BLOCK | Inspect the affected case and route |
| 2 | INCOMPLETE | Repair missing, duplicate or invalid predictions before comparing |

`python3 run.py --enforce` intentionally exits 1. A normal report without `--enforce` exits 0 for a completed evaluation, even when the decision is BLOCK.

## Try your own predictions

Generate a valid input file from the guarded run. Change the H6 route to `delivery` and run the last command again. Remove one row to see INCOMPLETE.

```sh
python3 run.py --guard --json > predictions-report.json
python3 - <<'PY'
import json
from pathlib import Path
cases = json.loads(Path("predictions-report.json").read_text())["cases"]
rows = [{"id": c["id"], "route": c["candidate"]} for c in cases]
Path("predictions.json").write_text(json.dumps(rows, indent=2))
PY
python3 run.py --predictions predictions.json --enforce
```

## Optional local LLM

With Ollama running and a local model already installed, use its exact name in place of `MODEL_TAG`.

```sh
python3 run.py --model MODEL_TAG --json --enforce
```

[The adapter](ollama_router.py) sends one message per request to the [Ollama chat endpoint](https://docs.ollama.com/api/chat) at `127.0.0.1:11434`. Use a local model with [structured output](https://docs.ollama.com/capabilities/structured-outputs) support. The model sees the routing instruction, message and allowed labels. Mock tests check the HTTP contract. The committed reports use only the two local classifiers.

## Next experiment

The handoff rule looks for a few explicit phrases. Add “Yesterday I said I need an agent. Today just track my parcel.” The quoted request may mislead it. Decide the expected route first, then test the rule on paraphrases and negations. For an LLM, record the model version and repeat each case to measure decision changes.
