# Fixit: agentic maintenance coordination (FixitSim benchmark + hybrid agent)

Implements the methodology that follows from the literature review: a tau-bench-style environment for
tenant-vendor-manager maintenance coordination, a hybrid agent in which deterministic code makes rule, price and
vendor decisions while an LLM handles conversation, and reliability-focused evaluation (pass^k).

```
fixit/            catalogue.py  23 faults x 7 trades, phrase sets A (train) / B (held-out)
                  policy.py     written policy R1-R7 (also the LLM system prompt)
                  world.py      units, vendors with hidden reliability/price/floor
                  tasks.py      task generator with hidden ground truth (vague, pressure, forced no-show)
                  env.py        15-tool environment, violation logging, final-state scoring
                  offers.py     deterministic offer generator (OG-Narrator style)
                  learning.py   Thompson-sampling vendor learner
                  triage.py     trade/urgency classifier (TF-IDF + word vectors)
                  agents/       llm_proposer.py (LiteLLM, fc/react) | surrogate.py (scripted) | guardrail.py (hybrid layer)
                  evaluate.py   episode runner, pass^k, bootstrap CI
experiments/      exp_triage.py  exp_negotiation.py  exp_vendor_learning.py  exp_main.py
artifacts/        trained triage model (triage_model.pkl) and tuned offer parameters (offer_params.json)
docs/             methodology and experiment write-up
tests/            17 unit tests (rules, scoring, pass^k, LLM plumbing with a fake backend)
results/          json + png from the runs reported in the methodology document
```

## Setup
Create and activate a Python 3.10+ virtual environment, then install dependencies and the spaCy model:
```bash
python -m venv .venv
# Windows (PowerShell): .venv\Scripts\Activate.ps1
# Linux/macOS:          source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_md
```

## Run
```bash
python -m pytest -q tests
python experiments/exp_triage.py          # trains artifacts/triage_model.pkl
python experiments/exp_negotiation.py     # tunes artifacts/offer_params.json
python experiments/exp_vendor_learning.py
python experiments/exp_main.py            # surrogate agents: validates the harness (NOT evidence about LLMs)
```

## Real LLM runs (this is the evidence the paper needs)
```
export OPENAI_API_KEY=...   # or ANTHROPIC_API_KEY, or point LiteLLM at a local Ollama model
python experiments/exp_main.py --llm gpt-4o --style fc    --out results/gpt4o_fc
python experiments/exp_main.py --llm gpt-4o --style react --out results/gpt4o_react
```
In `--llm` mode configs A/B/C all use the same model; compare A (no guardrail) against the C rows.
The LLM path is exercised only through a backend in the tests; it has not been run against a live API yet.
