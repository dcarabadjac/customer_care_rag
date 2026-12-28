from unittest import TestCase

from retriever_eval.factual_judge import FactualJudgment, calculate


class FactualJudgeTest(TestCase):
    def test_markdown_and_romanian_variants_match(self):
        judgment = FactualJudgment(
            required_facts=[dict(fact="Fee", covered=True,
                                 answer_quote="Până la 1 000 EUR inclusiv: 2 EUR", reason="Direct")],
            answer_claims=[dict(claim="Fee", verdict="supported",
                                evidence_quote="taxă de 2 EUR", reason="Direct")])
        result = calculate(judgment, "**Până la 1 000 EUR inclusiv:** 2 EUR [1].",
                           "Se aplică o taxă de 2 EUR.", [])
        self.assertEqual(result["f1"], 1)

    def test_scores_use_verified_quotes(self):
        judgment = FactualJudgment(
            required_facts=[
                dict(fact="Fee", covered=True, answer_quote="Fee is 2 EUR", reason="Direct"),
                dict(fact="Limit", covered=True, answer_quote="Invented limit", reason="Invalid quote"),
            ],
            answer_claims=[
                dict(claim="Fee", verdict="supported", evidence_quote="Fee is 2 EUR", reason="Direct"),
                dict(claim="Limit", verdict="supported", evidence_quote="Invented limit", reason="No evidence"),
            ],
        )
        result = calculate(judgment, "Fee is 2 EUR.", "Fee is 2 EUR.", [])
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["f1"], 0.5)

    def test_context_supports_extra_claims(self):
        judgment = FactualJudgment(
            required_facts=[dict(fact="Fee", covered=True, answer_quote="Fee is 2 EUR", reason="Direct")],
            answer_claims=[
                dict(claim="Fee", verdict="supported", evidence_quote="Fee is 2 EUR", reason="Reference"),
                dict(claim="Limit", verdict="supported", evidence_quote="Limit is 100", reason="Context"),
            ],
        )
        result = calculate(judgment, "Fee is 2 EUR. Limit is 100.", "Fee is 2 EUR.",
                           [{"text": "Limit is 100."}])
        self.assertEqual(result["f1"], 1)
