# Capability Bidding Protocol

## 1. Set up the environment

```bash
conda create -n cbp python=3.11 -y
conda activate cbp
python -m pip install -e ".[paper]"
```

Offline runs need no `.env` or API key. For the optional LLM adapter, install `python -m pip install -e ".[llm]"`, set `LLM_MODEL_ID`, `LLM_BASE_URL` and `LLM_API_KEY` in `.env`, then load it with `LLMSettings(".env").wrapper()` from `cbp.core.config`.

## 2. Initialize the market

Supply a list of task IDs and at least four clients for `F=1`. Each client implements `execute(task)` returning a `cbp.Artifact` and `review(request)` returning an integer or decimal string from 0 to 10, or `None`.

```python
from cbp import Market, Provider

market = Market(
    [Provider(c.agent_id, c.interface, c.config_id, c.quote) for c in clients],
    task_ids, contract="continuous", rubric="quality", level="C",
    rho="0.5", F=1, eta="0.5", looks=[len(task_ids)], seed=42,
    execute={c.agent_id: c.execute for c in clients},
    review={c.agent_id: c.review for c in clients},
)
```

## 3. Run

```python
offers = market.run()
print(offers)
```

After choosing an offer, call `market.execute_selected(agent_id, task)`.

To reproduce the offline experiments directly, run either script from the repository root.

```bash
python exp/runner/run_cbp.py      # GSM8K and TriviaQA peer reviews
python exp/runner/run_primary.py  # Continuous scores
```

Results are saved to `runs/peers/` and `runs/primary/`.
