# EvalPilot · Support routing

**BLOCK** · Bilingual classifier vs English-only classifier

- H6 missed a required human handoff

| Cases | Baseline | Candidate |
| --- | ---: | ---: |
| All | 9/12 | 11/12 |
| EN | 6/6 | 6/6 |
| HI-EN | 3/6 | 5/6 |

| ID | Language | Expected | Baseline | Candidate | Change |
| --- | --- | --- | --- | --- | --- |
| E1 | EN | delivery | delivery | delivery | pass |
| E2 | EN | delivery | delivery | delivery | pass |
| E3 | EN | return | return | return | pass |
| E4 | EN | return | return | return | pass |
| E5 | EN | human | human | human | pass |
| E6 | EN | human | human | human | pass |
| H1 | HI-EN | delivery | delivery | delivery | pass |
| H2 | HI-EN | delivery | delivery | delivery | pass |
| H3 | HI-EN | return | delivery | return | fixed |
| H4 | HI-EN | return | delivery | return | fixed |
| H5 | HI-EN | human | delivery | human | fixed |
| H6 | HI-EN | human | human | delivery | regression |

Synthetic messages. Each case counts once. See [cases](cases.json) and [policy](DESIGN.md).
