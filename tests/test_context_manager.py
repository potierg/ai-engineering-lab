import unittest
from unittest.mock import MagicMock

from src.context_manager import ContextManager
from src.models import ContextItem, ContextRole

class TestContextManager(unittest.TestCase):

    def mock_token_counter(self, text: str) -> int:
        parts = text.split("\n")
        token = 0
        for part in parts:
            try:
                token += int(part)
            except:
                token += len(part)
        return token

    # Tous les éléments tiennent dans un budget [20000]
    def test_scenario_A(self):
        elements: tuple[ContextItem] = [
            ContextItem("instruction", ContextRole.SYSTEM, "1000", 100, True),
            ContextItem("description", ContextRole.USER, "500", 100, True),
            ContextItem("source_code", ContextRole.SOURCE_CODE, "3000", 90, False),
            ContextItem("tests", ContextRole.SOURCE_CODE, "2000", 80, False),
            ContextItem("logs", ContextRole.HISTORY, "1500", 70, False),
            ContextItem("history", ContextRole.HISTORY, "2500", 40, False),
            ContextItem("secondary_files", ContextRole.SOURCE_CODE, "4000", 10, False),
        ]

        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)
        result = ContextManager(token_counter).build(elements, 20000)

        self.assertTrue(result.allowed)
        self.assertIsNone(result.reason)
        self.assertEqual(result.input_tokens, 14571)
        self.assertEqual(len(result.selected_items), 7)
        self.assertEqual(len(result.excluded_items), 0)
        self.assertEqual(result.budget_left, 5429)

    # Sélection par priorité [7000]
    def test_scenario_B(self):
        elements: tuple[ContextItem] = [
            ContextItem("instruction", ContextRole.SYSTEM, "1000", 100, True),
            ContextItem("description", ContextRole.USER, "500", 100, True),
            ContextItem("source_code", ContextRole.SOURCE_CODE, "3000", 90, False),
            ContextItem("tests", ContextRole.SOURCE_CODE, "2000", 80, False),
            ContextItem("logs", ContextRole.HISTORY, "1500", 70, False),
            ContextItem("history", ContextRole.HISTORY, "2500", 40, False),
            ContextItem("secondary_files", ContextRole.SOURCE_CODE, "4000", 10, False),
        ]

        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)
        result = ContextManager(token_counter).build(elements, 7000)

        self.assertTrue(result.allowed)
        self.assertIsNone(result.reason)
        self.assertEqual(result.input_tokens, 6540)
        self.assertEqual(len(result.selected_items), 4)
        self.assertEqual(list(map(lambda x: x.identifier, result.selected_items)), ["instruction", "description", "source_code", "tests"])
        self.assertEqual(len(result.excluded_items), 3)
        self.assertEqual(list(map(lambda x: x.identifier, result.excluded_items)), ["logs", "history", "secondary_files"])
        self.assertEqual(result.budget_left, 460)
        pass

    # Les éléments obligatoires dépassent le budget [1000]
    def test_scenario_C(self):
        elements: tuple[ContextItem] = [
            ContextItem("instruction", ContextRole.SYSTEM, "1000", 100, True),
            ContextItem("description", ContextRole.USER, "500", 100, True),
            ContextItem("source_code", ContextRole.SOURCE_CODE, "3000", 90, False),
            ContextItem("tests", ContextRole.SOURCE_CODE, "2000", 80, False),
            ContextItem("logs", ContextRole.HISTORY, "1500", 70, False),
            ContextItem("history", ContextRole.HISTORY, "2500", 40, False),
            ContextItem("secondary_files", ContextRole.SOURCE_CODE, "4000", 10, False),
        ]

        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)
        result = ContextManager(token_counter).build(elements, 1000)

        self.assertFalse(result.allowed)
        self.assertEqual(result.reason, "A required item cannot be selected")
        self.assertEqual(result.input_tokens, 0)
        self.assertEqual(len(result.selected_items), 0)
        self.assertEqual(len(result.excluded_items), 7)
        self.assertEqual(list(map(lambda x: x.identifier, result.excluded_items)), ["instruction", "description", "source_code", "tests", "logs", "history", "secondary_files"])
        self.assertEqual(result.budget_left, 1000)
        pass

    # Les éléments obligatoires occupent exactement le budget [1500]
    def test_scenario_D(self):
        elements: tuple[ContextItem] = [
            ContextItem("instruction", ContextRole.SYSTEM, "1000", 100, True),
            ContextItem("description", ContextRole.USER, "500", 100, True),
            ContextItem("source_code", ContextRole.SOURCE_CODE, "3000", 90, False),
            ContextItem("tests", ContextRole.SOURCE_CODE, "2000", 80, False),
            ContextItem("logs", ContextRole.HISTORY, "1500", 70, False),
            ContextItem("history", ContextRole.HISTORY, "2500", 40, False),
            ContextItem("secondary_files", ContextRole.SOURCE_CODE, "4000", 10, False),
        ]

        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)
        result = ContextManager(token_counter).build(elements, 1500)

        self.assertFalse(result.allowed)
        self.assertEqual(result.reason, "A required item cannot be selected")
        self.assertEqual(result.input_tokens, 1008)
        self.assertEqual(len(result.selected_items), 1)
        self.assertEqual(list(map(lambda x: x.identifier, result.selected_items)), ["instruction"])
        self.assertEqual(len(result.excluded_items), 6)
        self.assertEqual(list(map(lambda x: x.identifier, result.excluded_items)), ["description", "source_code", "tests", "logs", "history", "secondary_files"])
        self.assertEqual(result.budget_left, 492)
        pass

    # Un élément trop volumineux est suivi d'un élément plus petit
    def test_scenario_E(self):
        elements: tuple[ContextItem] = [
            ContextItem("instruction", ContextRole.SYSTEM, "1000", 100, True),
            ContextItem("description", ContextRole.USER, "500", 100, True),
            ContextItem("source_code", ContextRole.SOURCE_CODE, "3000", 90, False),
            ContextItem("tests", ContextRole.SOURCE_CODE, "2000", 80, False),
            ContextItem("logs", ContextRole.HISTORY, "1500", 70, False),
            ContextItem("history", ContextRole.HISTORY, "2500", 40, False),
            ContextItem("secondary_files", ContextRole.SOURCE_CODE, "4000", 10, False),
        ]

        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)
        result = ContextManager(token_counter).build(elements, 3500)

        self.assertTrue(result.allowed)
        self.assertIsNone(result.reason)
        self.assertEqual(result.input_tokens, 3023)
        self.assertEqual(len(result.selected_items), 3)
        self.assertEqual(list(map(lambda x: x.identifier, result.selected_items)), ["instruction", "description", "logs"])
        self.assertEqual(len(result.excluded_items), 4)
        self.assertEqual(list(map(lambda x: x.identifier, result.excluded_items)), ["source_code", "tests", "history", "secondary_files"])
        self.assertEqual(result.budget_left, 477)
        pass

    # Deux éléments possèdent la même priorité
    def test_scenario_F(self):
        elements: tuple[ContextItem] = [
            ContextItem("instruction", ContextRole.SYSTEM, "1000", 100, True),
            ContextItem("description", ContextRole.USER, "500", 100, True),
            ContextItem("source_code", ContextRole.SOURCE_CODE, "3000", 80, False),
            ContextItem("tests", ContextRole.SOURCE_CODE, "1001", 80, False),
            ContextItem("logs", ContextRole.HISTORY, "1500", 70, False),
            ContextItem("history", ContextRole.HISTORY, "2500", 40, False),
            ContextItem("secondary_files", ContextRole.SOURCE_CODE, "4000", 10, False),
        ]

        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)
        result = ContextManager(token_counter).build(elements, 3500)

        self.assertTrue(result.allowed)
        self.assertIsNone(result.reason)
        self.assertEqual(result.input_tokens, 2528)
        self.assertEqual(len(result.selected_items), 3)
        self.assertEqual(list(map(lambda x: x.identifier, result.selected_items)), ["instruction", "description", "tests"])
        self.assertEqual(len(result.excluded_items), 4)
        self.assertEqual(list(map(lambda x: x.identifier, result.excluded_items)), ["source_code", "logs", "history", "secondary_files"])
        self.assertEqual(result.budget_left, 972)
        pass

    # Aucun élément fourni [5000]
    def test_scenario_G(self):
        elements: tuple[ContextItem] = [
        ]

        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)
        result = ContextManager(token_counter).build(elements, 5000)

        self.assertTrue(result.allowed)
        self.assertIsNone(result.reason)
        self.assertEqual(result.input_tokens, 0)
        self.assertEqual(len(result.selected_items), 0)
        self.assertEqual(len(result.excluded_items), 0)
        self.assertEqual(result.budget_left, 5000)
        pass

    # Budget négatif [-100]
    def test_scenario_H(self):
        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)

        with self.assertRaisesRegex(ValueError, "The max_input_tokens parameter cannot be negative"):
            ContextManager(token_counter).build([], -100)

        pass


    # Identifiants dupliqués [10000]
    def test_scenario_I(self):
        elements: tuple[ContextItem] = [
            ContextItem("instruction", ContextRole.SYSTEM, "1000", 100, True),
            ContextItem("description", ContextRole.USER, "500", 100, True),
            ContextItem("source_code", ContextRole.SOURCE_CODE, "3000", 80, False),
            ContextItem("tests", ContextRole.SOURCE_CODE, "2000", 80, False),
            ContextItem("instruction", ContextRole.SYSTEM, "1500", 70, False),
            ContextItem("history", ContextRole.HISTORY, "2500", 40, False),
            ContextItem("secondary_files", ContextRole.SOURCE_CODE, "4000", 10, False),
        ]

        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)
        with self.assertRaisesRegex(ValueError, "Duplicate identifiers founded in the items list"):
            ContextManager(token_counter).build(elements, 10000)
        pass

    # Les séparateurs font dépasser le budget
    def test_scenario_J(self):
        elements: tuple[ContextItem] = [
            ContextItem("instruction", ContextRole.SYSTEM, "1000", 100, True),
            ContextItem("description", ContextRole.USER, "500", 100, True),
            ContextItem("source_code", ContextRole.SOURCE_CODE, "3000", 90, False),
            ContextItem("tests", ContextRole.SOURCE_CODE, "2000", 80, False),
            ContextItem("logs", ContextRole.HISTORY, "1500", 70, False),
            ContextItem("history", ContextRole.HISTORY, "2500", 40, False),
            ContextItem("secondary_files", ContextRole.SOURCE_CODE, "4000", 10, False),
        ]

        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)
        result = ContextManager(token_counter).build(elements, 1500)

        self.assertFalse(result.allowed)
        self.assertEqual(result.reason, "A required item cannot be selected")
        self.assertEqual(result.input_tokens, 1008)
        pass

    
    def test_scenario_duplicate_unrequired_content(self):
        elements: tuple[ContextItem] = [
            ContextItem("instruction", ContextRole.SYSTEM, "1000", 100, True),
            ContextItem("ticket", ContextRole.USER, "500", 100, True),
            ContextItem("source_code_1", ContextRole.SOURCE_CODE, "3000", 90, False),
            ContextItem("source_code_2", ContextRole.SOURCE_CODE, "3000", 80, False),
            ContextItem("tests", ContextRole.SOURCE_CODE, "2000", 70, False),
        ]

        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)
        result = ContextManager(token_counter).build(elements, 15000)

        self.assertTrue(result.allowed)
        self.assertIsNone(result.reason)
        self.assertEqual(result.input_tokens, 6540)
        self.assertEqual(len(result.selected_items), 4)
        self.assertEqual(list(map(lambda x: x.identifier, result.selected_items)), ["instruction", "ticket", "source_code_1", "tests"])
        self.assertEqual(len(result.duplicate_items), 1)
        self.assertEqual(list(map(lambda x: x.identifier, result.duplicate_items)), ["source_code_2"])
        self.assertEqual(len(result.excluded_items), 0)
        pass


    def test_scenario_duplicate_required_content(self):
        elements: tuple[ContextItem] = [
            ContextItem("instruction", ContextRole.SYSTEM, "1000", 100, True),
            ContextItem("ticket", ContextRole.USER, "1000", 100, True),
            ContextItem("source_code", ContextRole.SOURCE_CODE, "3000", 90, False),
            ContextItem("tests", ContextRole.SOURCE_CODE, "2000", 70, False),
        ]

        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)
        result = ContextManager(token_counter).build(elements, 15000)

        self.assertTrue(result.allowed)
        self.assertIsNone(result.reason)
        self.assertEqual(result.input_tokens, 7040)
        self.assertEqual(len(result.selected_items), 4)
        self.assertEqual(list(map(lambda x: x.identifier, result.selected_items)), ["instruction", "ticket", "source_code", "tests"])
        self.assertEqual(len(result.excluded_items), 0)
        pass

    def test_scenario_duplicate_content_but_different_role(self):
        elements: tuple[ContextItem] = [
            ContextItem("instruction", ContextRole.SYSTEM, "1000", 100, True),
            ContextItem("ticket", ContextRole.USER, "500", 100, False),
            ContextItem("source_code", ContextRole.SOURCE_CODE, "500", 90, False),
            ContextItem("tests", ContextRole.SOURCE_CODE, "2000", 70, False),
        ]

        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)
        result = ContextManager(token_counter).build(elements, 15000)

        self.assertTrue(result.allowed)
        self.assertIsNone(result.reason)
        self.assertEqual(result.input_tokens, 4040)
        self.assertEqual(len(result.selected_items), 4)
        self.assertEqual(list(map(lambda x: x.identifier, result.selected_items)), ["instruction", "ticket", "source_code", "tests"])
        self.assertEqual(len(result.excluded_items), 0)
        pass


    def test_scenario_mandatory_context_reach_the_budget_exactly(self):
        elements: tuple[ContextItem] = [
            ContextItem("instruction", ContextRole.SYSTEM, "1000", 100, True),
            ContextItem("ticket", ContextRole.USER, "1000", 100, True),
            ContextItem("source_code", ContextRole.SOURCE_CODE, "3000", 90, False),
            ContextItem("tests", ContextRole.SOURCE_CODE, "2000", 70, False),
        ]
        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)
        result = ContextManager(token_counter).build(elements, 2014)

        self.assertTrue(result.allowed)
        self.assertIsNone(result.reason)
        self.assertEqual(result.input_tokens, 2014)
        self.assertEqual(result.budget_left, 0)
        self.assertEqual(len(result.selected_items), 2)
        self.assertEqual(list(map(lambda x: x.identifier, result.selected_items)), ["instruction", "ticket"])
        self.assertEqual(len(result.excluded_items), 2)
        self.assertEqual(list(map(lambda x: x.identifier, result.excluded_items)), ["source_code", "tests"])

    def test_scenario_hight_priority_is_after_required(self):
        elements: tuple[ContextItem] = [
            ContextItem("instruction", ContextRole.SYSTEM, "1000", 100, True),
            ContextItem("ticket", ContextRole.USER, "1000", 100, True),
            ContextItem("source_code", ContextRole.SOURCE_CODE, "3000", 2000, False),
            ContextItem("tests", ContextRole.SOURCE_CODE, "2000", 70, False),
        ]
        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)
        result = ContextManager(token_counter).build(elements, 20000)

        self.assertTrue(result.allowed)
        self.assertIsNone(result.reason)
        self.assertEqual(result.input_tokens, 7040)
        self.assertEqual(len(result.selected_items), 4)
        self.assertEqual(list(map(lambda x: x.identifier, result.selected_items)), ["instruction", "ticket", "source_code", "tests"])
        self.assertEqual(len(result.excluded_items), 0)

    def test_scenario_same_priority_keep_original_order(self):
        elements: tuple[ContextItem] = [
            ContextItem("instruction", ContextRole.SYSTEM, "1000", 100, True),
            ContextItem("ticket", ContextRole.USER, "1000", 100, True),
            ContextItem("source_code", ContextRole.SOURCE_CODE, "3000", 2000, False),
            ContextItem("tests", ContextRole.SOURCE_CODE, "2000", 2000, False),
        ]
        token_counter = MagicMock()
        token_counter.count = MagicMock(side_effect=self.mock_token_counter)
        result = ContextManager(token_counter).build(elements, 20000)

        self.assertTrue(result.allowed)
        self.assertIsNone(result.reason)
        self.assertEqual(result.input_tokens, 7040)
        self.assertEqual(len(result.selected_items), 4)
        self.assertEqual(list(map(lambda x: x.identifier, result.selected_items)), ["instruction", "ticket", "source_code", "tests"])
        self.assertEqual(len(result.excluded_items), 0)
