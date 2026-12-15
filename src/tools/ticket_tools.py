from src.models import Ticket, TicketPriority, TicketStatus, ToolDefinition


TICKETS: dict[str, Ticket] = {
    "DEMO-142": Ticket("DEMO-142", "Submit button remains disabled", ("The submit button remains disabled", "after correcting an invalid email."), TicketPriority.HIGH, TicketStatus.OPEN, "contact-form"),
    "DEMO-143": Ticket("DEMO-143", "Incorrect dashboard label", "A dashboard label contains a typo.", TicketPriority.LOW, TicketStatus.OPEN, "dashboard"),
}

class TicketNotFound(Exception):
    pass

class TicketTools:
    tickets_list: dict[str, Ticket] = TICKETS

    def get_ticket(self, ticket_id: str) -> Ticket:
        if isinstance(ticket_id, str) == False:
            raise TypeError()

        ticket = self.tickets_list.get(ticket_id)
        if (ticket == None):
            raise TicketNotFound("Ticket " + ticket_id + " introuvable")

        return ticket

    def get_ticket_definition(self) -> ToolDefinition:
        return ToolDefinition("get_ticket", {
            "type": "function",
            "name": "get_ticket",
            "strict": True,
            "description": "Get a ticket from the ticket app using is ticket id",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "type": "string",
                        "description": "The unique identifier of the ticket",
                    },
                },
                "required": ["ticket_id"],
                "additionalProperties": False,
            },
        }, self.get_ticket)