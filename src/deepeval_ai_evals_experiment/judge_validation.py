import json
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, SingleTurnParams
from deepeval.models import OllamaModel  # needs: pip install ollama

# Pinned steps: the exact judge you tune on dev is the one scored on test.
STEPS = [
    "Check whether the Actual Output tells the customer when their order will arrive. Any time reference about the order counts: a day ('Thursday', 'tomorrow'), a date, a clock time ('by 18:00') or a range ('takes 2-3 working days'). It does not need to be exact.",
    "If the Input mentions several orders, each one needs an arrival time. Score 0 if any is missing.",
    "Status updates without a time ('on its way', 'dispatched', 'being packed') score 0. A delivery range counts when it is about the customer's order (e.g. 'it was sent today and takes 3-5 days'), but not when it only answers a different question, such as shipping times to a country.",
    "Score 1 if every order has an arrival time, even a rough one. Judge only this. Ignore tone, order numbers and anything else in the reply.",
    "Reference examples from a different conversation, NOT the one being judged:",
    "  Input 'Where is order #4471?', Actual Output 'Your order is on its way!' -> 0 (no arrival time).",
    "  Input 'Where is order #4471?', Actual Output 'Order #4471 left our warehouse today and should arrive Monday.' -> 1.",
]

def make_judge():
    return GEval(
        name="GaveArrivalDate",
        evaluation_steps=STEPS,
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        model=OllamaModel(model="qwen2.5:7b"),
        strict_mode=True,      # score is 1 (pass) or 0 (fail)
        async_mode=False,
        verbose_mode=False
    )

def validate(split, path="labels.jsonl"):
    with open(path) as f:
        rows = [r for r in (json.loads(l) for l in f if l.strip()) if r["split"] == split]
    judge = make_judge()
    tp = tn = fp = fn = 0
    for r in rows:
        judge.measure(LLMTestCase(input=r["input"], actual_output=r["output"]))
        # "Positive" = a failure is present
        judge_fail, human_fail = judge.score != 1, r["human"] == "fail"
        if human_fail and judge_fail:           tp += 1
        elif not human_fail and not judge_fail: tn += 1
        else:
            fp += not human_fail
            fn += human_fail
            kind = "MISSED FAILURE (FN): the human said fail but the judge said pass." if human_fail else "FALSE ALARM (FP): the human said pass but the judge said fail."
            print(f"{kind} id={r['id']}: {judge.reason}")  
            print(f"  input:  {r['input']}")
            print(f"  output: {r['output']}\n")
    if tp + fn == 0 or tn + fp == 0:
        raise ValueError(f"'{split}' needs both human pass and fail labels")
    return tp / (tp + fn), tn / (tn + fp)   # TPR = failures caught, TNR = good outputs passed

if __name__ == "__main__":
    import sys
    for split in sys.argv[1:] or ["dev"]:
        tpr, tnr = validate(split)
        print(f"{split}: TPR={tpr:.2f}  TNR={tnr:.2f}")
