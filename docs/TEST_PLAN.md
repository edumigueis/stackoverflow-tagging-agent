# Test plan

How we test the tag predictor at each step of the workflow
(POC -> save models -> API -> Streamlit -> Render).

## Test levels

| Level | What is tested | Box | Where | Run |
|---|---|---|---|---|
| Unit | `TagModel`, data loading/labels, saved model files and metadata | White box | `tests/unit/` | `pytest tests/unit` |
| Integration | API endpoints + models together (validation, versions, defaults); Streamlit UI wired to the real API code | Grey box | `tests/integration/` | `pytest tests/integration` |
| System (end-to-end) | Real `uvicorn` + `streamlit` processes checked over HTTP | Black box | `tests/system/`, `scripts/smoke_check.py` | `pytest -m system` |
| Acceptance (UAT) | A human uses the Streamlit page and judges the predictions | Black box | manual checklist below | by hand |
| Acceptance (OAT) | Deployed services are healthy, respond and reject bad input | Black box | `scripts/smoke_check.py` against Render URLs | `python scripts/smoke_check.py --api <url> --app <url>` |

## Automated vs. human-made

| Check | Automated | Human |
|---|---|---|
| Model outputs have the right shape / range, top-1 always selected | yes (unit) | |
| Saved models load and keep F1 micro > 0.5 (regression guard) | yes (unit) | |
| API validation (422 on bad input, 404 on unknown version) | yes (integration) | |
| Streamlit shows prediction, compare mode, error when API is down | yes (integration, `AppTest`) | |
| Real servers start and answer | yes (system) | |
| Predictions "make sense" for real questions | | yes (UAT) |
| UI is readable / usable | | yes (UAT) |
| Render deployment works, cold start is acceptable | smoke check | yes (open the URL) |

## When tests run in the workflow

| Stage | Tests |
|---|---|
| dev (laptop, before every commit) | `pytest` (unit + integration + system, ~15 s) |
| preprod (local servers or a Render preview) | `scripts/smoke_check.py` + UAT checklist |
| prod (Render) | `scripts/smoke_check.py` against the public URLs after each deploy (OAT) |

## UAT checklist (manual, ~5 min)

1. Open the Streamlit page; it loads without an error banner.
2. Click each of the 5 example questions: the predicted tags are plausible
   (CSS -> `css`, pointer/segfault -> `c`, pandas -> `python`, LINQ -> `c#`/`.net`, UITableView -> `iphone`/`objective-c`).
3. Move the threshold slider: lower gives more tags, higher gives fewer (always at least one).
4. Switch model version in the sidebar and tick "Compare all versions side by side".
5. Open "Model versions and metrics": numbers match the README table.
6. Type a 1-2 character title: no prediction is requested and nothing crashes.
