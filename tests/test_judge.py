import pytest
from deepeval_ai_evals_experiment.judge_validation import validate

@pytest.mark.parametrize("split", ["dev", "test"])
def test_judge_agrees_with_humans(split):
    tpr, tnr = validate(split)
    assert tpr >= 0.8, f"{split}: judge missed failures (TPR={tpr:.2f})"
    assert tnr >= 0.8, f"{split}: judge raised false alarms (TNR={tnr:.2f})"
