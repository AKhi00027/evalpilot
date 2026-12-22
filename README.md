# EvalPilot

**Would you ship a model that improves from 9/12 to 11/12?**

> Mera parcel kab aayega? I need an agent.

The bilingual classifier fixes three mistakes but introduces a new one. It sends this request to delivery. An explicit request for a person takes priority. EvalPilot blocks the release.

| Router | Correct | Human handoffs | Decision |
| --- | ---: | ---: | --- |
| English baseline | 9/12 | 3/4 | Reference |
| Bilingual | 11/12 | 3/4 | [Block](RESULTS.md) |
| Bilingual with an explicit handoff rule | 12/12 | 4/4 | [Allow](GUARDED.md) |

## Try it

Use Python 3.11+ in the repository root. No packages or keys required.

```sh
python3 run.py
python3 run.py --guard --enforce
python3 -B -m unittest discover
```

**Inspect H5 and H6.** One handoff improves while another breaks. The total stays at 3/4.

The demo fits two small Naive Bayes classifiers on synthetic data. The optional Ollama integration is tested with mocks. These numbers describe the exercise only.

[Architecture and local LLM setup](DESIGN.md) · [12 cases](cases.json) · [Gate tests](test_gate.py) · [CI](https://github.com/AKhi00027/evalpilot/actions) · [Portfolio](https://github.com/AKhi00027)
