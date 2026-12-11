import unittest
from pydantic import ValidationError

from src.models import Category, TicketClassification

class TestTicketModel(unittest.TestCase):
    def test_scenario_A(self):
        TicketClassification.model_validate({'ticket_id':"DEMO-001", 'category':"bug", 'confidence':0.95, 'summary':"Invalid form validation"})
        pass

    def test_scenario_B(self):
        with self.assertRaises(ValidationError):
            TicketClassification(
                ticket_id="DEMO-002",
                category="unknown",
                confidence=0.8,
                summary="Unknown category"
            )
            TicketClassification.model_validate({
                'ticket_id': "DEMO-002",
                'category': "unknown",
                'confidence': 0.8,
                'summary': "Unknown category",
            }, strict=True)


        with self.assertRaises(ValidationError):
            TicketClassification.model_validate({
                'ticket_id': "DEMO-002",
                'category': "unknown",
                'confidence': 0.8,
                'summary': "Unknown category",
            }, strict=True)

    def test_scenario_C(self):
        with self.assertRaises(ValidationError):
            TicketClassification.model_validate({
                'ticket_id': "DEMO-003",
                'category': Category.feature,
                'confidence': 1.5,
                'summary': "Add a dashboard",
            }, strict=True)

    def test_scenario_D(self):
        with self.assertRaises(ValidationError):
            TicketClassification.model_validate({
                'ticket_id': "DEMO-004",
                'category': Category.maintenance,
                'confidence': "0.85",
                'summary': "Upgrade dependencies",
            }, strict=True)
    
