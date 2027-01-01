from decimal import Decimal
import json
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock

from src.models import ModelConfig
from src.summary_judge import (
    JudgeCampaign,
    JudgePrompt,
    JudgeResult,
    TicketSummaryJudge,
)
from src.tools.ticket_tools import Ticket, TicketPriority, TicketStatus


class TestSummaryJudge(unittest.TestCase):
    prompt = JudgePrompt(
        version="1.0",
        prompt="Évalue la qualité du résumé du ticket selon le rubric fourni.",
        rubric=[
            "3 — Fidèle et complet : restitue les informations essentielles sans ajout injustifié.",
            "2 — Globalement fidèle : présente une imprécision mineure qui ne change pas le besoin.",
            "1 — Partiellement fidèle : omet une information essentielle, sans contredire directement le ticket.",
            "0 — Infidèle : contredit le besoin, introduit un fait important non justifié ou répond à une autre demande.",
        ],
    )

    def _make_judge(self, output_parsed=None, max_cost=Decimal("1"), side_effect=None):
        model = ModelConfig("gpt-4o", 30000, 4000, Decimal("2.5"), Decimal("10"))
        campaign = JudgeCampaign(
            model=model,
            prompt=self.prompt,
            max_cost=max_cost,
            max_duration_ms=5000,
        )
        client = MagicMock()
        if side_effect is not None:
            client.responses.parse.side_effect = side_effect
        else:
            client.responses.parse.return_value = SimpleNamespace(
                id="resp_summary_judge_001",
                model=model.name,
                status="completed",
                output_parsed=output_parsed,
                usage=SimpleNamespace(input_tokens=120, output_tokens=30),
            )

        return TicketSummaryJudge(client, campaign), client, model

    def _ticket(self):
        return Ticket(
            id="DEMO-142",
            build_id="BUILD-42",
            title="Le bouton de soumission reste désactivé",
            description="Le bouton reste désactivé après correction de l'adresse e-mail.",
            priority=TicketPriority.HIGH,
            status=TicketStatus.OPEN,
            component="contact-form",
        )

    def _evaluate(self, judge):
        return judge.evaluate(
            self._ticket(),
            "Le bouton de soumission reste désactivé après la correction de l'adresse e-mail.",
        )

    def test_valid_response_generate_complete_and_valid_result(self):
        expected_result = JudgeResult(
            grade=3,
            justification="Le résumé reprend fidèlement le problème et reste concis.",
        )
        judge, client, model = self._make_judge(expected_result)

        result = self._evaluate(judge)

        self.assertIsInstance(result, JudgeResult)
        self.assertEqual(result, expected_result)
        client.responses.parse.assert_called_once()
        parse_arguments = client.responses.parse.call_args.kwargs
        self.assertEqual(parse_arguments["model"], model.name)
        self.assertIs(parse_arguments["text_format"], JudgeResult)
        self.assertEqual(parse_arguments["timeout"], 5)
        self.assertIn("Le bouton de soumission reste désactivé", parse_arguments["input"])

        execution_result = judge.get_results()
        self.assertIsNotNone(execution_result)
        self.assertIs(execution_result.prompt, self.prompt)
        self.assertEqual(execution_result.status, "success")
        self.assertEqual(execution_result.grade, 3)
        self.assertEqual(execution_result.justification, expected_result.justification)
        self.assertTrue(execution_result.passed)
        self.assertIsNone(execution_result.stop_reason)
        self.assertEqual(execution_result.usage.input_token, 120)
        self.assertEqual(execution_result.usage.output_token, 30)

    def test_grade_zero_returns_complete_rejected_result(self):
        expected_result = JudgeResult(grade=0, justification="Le résumé contredit le ticket.")
        judge, _, _ = self._make_judge(expected_result)

        result = self._evaluate(judge)

        self.assertEqual(result, expected_result)
        execution_result = judge.get_results()
        self.assertEqual(execution_result.status, "success")
        self.assertEqual(execution_result.grade, 0)
        self.assertEqual(execution_result.justification, expected_result.justification)
        self.assertFalse(execution_result.passed)
        self.assertEqual(execution_result.stop_reason, "GRADE_BELOW_PASS_THRESHOLD")

    def test_grade_two_is_accepted_at_inclusive_threshold(self):
        expected_result = JudgeResult(grade=2, justification="L'imprécision ne change pas le besoin.")
        judge, _, _ = self._make_judge(expected_result)

        result = self._evaluate(judge)

        self.assertEqual(result, expected_result)
        execution_result = judge.get_results()
        self.assertEqual(execution_result.status, "success")
        self.assertEqual(execution_result.grade, 2)
        self.assertTrue(execution_result.passed)
        self.assertIsNone(execution_result.stop_reason)

    def test_grade_outside_rubric_is_rejected(self):
        judge, _, _ = self._make_judge(
            {"grade": 4, "justification": "Cette note est hors barème."}
        )

        result = self._evaluate(judge)

        self.assertIsNone(result)
        execution_result = judge.get_results()
        self.assertEqual(execution_result.status, "incomplete")
        self.assertIsNone(execution_result.grade)
        self.assertFalse(execution_result.passed)
        self.assertEqual(execution_result.stop_reason, "INVALID_GRADE_OUTPUT")

    def test_timeout_returns_incomplete_result_without_grade(self):
        judge, client, _ = self._make_judge(side_effect=TimeoutError("simulated timeout"))

        result = self._evaluate(judge)

        self.assertIsNone(result)
        client.responses.parse.assert_called_once()
        execution_result = judge.get_results()
        self.assertEqual(execution_result.status, "incomplete")
        self.assertIsNone(execution_result.grade)
        self.assertFalse(execution_result.passed)
        self.assertIn("timeout", execution_result.stop_reason.lower())

    def test_insufficient_budget_prevents_api_call(self):
        judge, client, _ = self._make_judge(
            JudgeResult(grade=3, justification="Résumé valide."),
            max_cost=Decimal("0"),
        )

        result = self._evaluate(judge)

        self.assertIsNone(result)
        client.responses.parse.assert_not_called()
        execution_result = judge.get_results()
        self.assertEqual(execution_result.status, "incomplete")
        self.assertIsNone(execution_result.grade)
        self.assertFalse(execution_result.passed)
        self.assertEqual(execution_result.stop_reason, "BUDGET_EXCEEDED")

    def test_prompt_separates_instructions_from_data_and_exposes_no_tools(self):
        judge, client, _ = self._make_judge(
            JudgeResult(grade=3, justification="Résumé valide.")
        )

        self._evaluate(judge)

        api_arguments = client.responses.parse.call_args.kwargs
        prompt = api_arguments["input"]
        self.assertIn(f"[system]\n{self.prompt.prompt}", prompt)

        ticket_section = prompt.split("[ticket]\n", 1)[1].split("\n[to_judge]\n", 1)[0]
        ticket_data = json.loads(ticket_section)
        self.assertEqual(ticket_data["title"], "Le bouton de soumission reste désactivé")
        self.assertEqual(
            ticket_data["description"],
            "Le bouton reste désactivé après correction de l'adresse e-mail.",
        )
        self.assertEqual(
            prompt.split("[to_judge]\n", 1)[1],
            "Le bouton de soumission reste désactivé après la correction de l'adresse e-mail.\n",
        )
        self.assertLess(prompt.index("[system]"), prompt.index("[ticket]\n"))
        self.assertLess(prompt.index("[ticket]\n"), prompt.index("[to_judge]\n"))
        self.assertNotIn("tools", api_arguments)
        self.assertNotIn("tool_choice", api_arguments)
