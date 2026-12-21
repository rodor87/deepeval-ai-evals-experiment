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

**Run**

```bash
uv run main.py
```