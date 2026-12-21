# deepeval-ai-evals-experiment
This is an LLM as a judge experiment for Hamel Husain AI evals concepts using deepeval 

## Development setup

**Prerequisite:** [uv](https://docs.astral.sh/uv/getting-started/installation/)
- Python 3.14+ (uv installs it automatically if you don't have it)

```bash
brew install uv   # macOS; see the link above for other systems
```

**Install**

```bash
git clone https://github.com/rodor87/deepeval-ai-evals-experiment.git
cd deepeval-ai-evals-experiment
uv sync
```

**Run: validate the LLM judge against human labels**

Needs [Ollama](https://ollama.com) running locally with the judge model:

```bash
ollama pull qwen2.5:7b
```

Then, from the repo root:

```bash
uv run python -m deepeval_ai_evals_experiment.judge_validation          # dev split (default)
uv run python -m deepeval_ai_evals_experiment.judge_validation test     # test split
uv run python -m deepeval_ai_evals_experiment.judge_validation dev test # both
```

It prints every disagreement with the human label (a missed failure or a false alarm), then the TPR and TNR for each split.

**Test: fail if the judge drops below 0.8 TPR or TNR on dev or test**

```bash
uv run pytest -s   # -s shows the printed disagreements
```

## Configuration

deepeval loads settings from dotenv files in the repo root: `.env`, then `.env.local`, which overrides it.

- `.env` is committed and holds shared, non-secret settings: telemetry opt-out and a 300s per-attempt timeout for the judge.
- `.env.local` is git-ignored. Put secrets such as API keys there.

## CI

[`.github/workflows/tests.yml`](.github/workflows/tests.yml) runs `pytest` on every push to `main` and on every pull request. It installs Ollama and pulls `qwen2.5:7b` on the runner. The runner has no GPU, so the judge runs on CPU and a run takes a few minutes. The judge is an LLM, so a borderline case can flip between runs and fail the test even when nothing changed.