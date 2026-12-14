from src.models import Ticket

class TicketNotFound(Exception):
    pass

class TicketTools:
    tickets_list: dict[str, Ticket]

    def __init__(self, tickets: dict):
        self.tickets_list = tickets

    def get_ticket(self, ticket_id: str) -> Ticket:
        ticket = self.tickets_list.get(ticket_id)
        if (ticket == None):
            raise TicketNotFound("Ticket " + ticket_id + " introuvable")

        return ticket

    def get_tools_schema(self) -> object:
        return [
            {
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
            },
        ]