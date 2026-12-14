import unittest

from src.main import TICKETS
from src.models import Ticket, TicketPriority, TicketStatus
from src.ticket_tools import TicketTools

class TestTicketTools(unittest.TestCase):
    def test_fetch_ticket_142(self):
        ticket_tools = TicketTools(TICKETS)

        ticket: Ticket = ticket_tools.get_ticket("DEMO-142")
        self.assertEqual(ticket, TICKETS.get("DEMO-142"))

    def test_fetch_ticket_143(self):
        ticket_tools = TicketTools(TICKETS)

        ticket: Ticket = ticket_tools.get_ticket("DEMO-143")
        self.assertEqual(ticket, TICKETS.get("DEMO-143"))

    def test_fetch_ticket_999(self):
        ticket_tools = TicketTools(TICKETS)

        with self.assertRaisesRegex(Exception, "Ticket DEMO-999 introuvable"):
            ticket_tools.get_ticket("DEMO-999")