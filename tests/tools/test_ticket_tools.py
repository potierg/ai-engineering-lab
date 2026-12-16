import unittest

from src.tools.ticket_tools import TICKETS, GetTicketArguments, TicketTools, Ticket

class TestTicketTools(unittest.TestCase):
    def test_fetch_ticket_142(self):
        ticket_tools = TicketTools()

        ticket: Ticket = ticket_tools.get_ticket(GetTicketArguments(ticket_id="DEMO-142"))
        self.assertEqual(ticket, TICKETS.get("DEMO-142"))

    def test_fetch_ticket_143(self):
        ticket_tools = TicketTools()

        ticket: Ticket = ticket_tools.get_ticket(GetTicketArguments(ticket_id="DEMO-143"))
        self.assertEqual(ticket, TICKETS.get("DEMO-143"))

    def test_fetch_ticket_999(self):
        ticket_tools = TicketTools()

        with self.assertRaisesRegex(Exception, "Ticket DEMO-999 introuvable"):
            ticket_tools.get_ticket(GetTicketArguments(ticket_id="DEMO-999"))
