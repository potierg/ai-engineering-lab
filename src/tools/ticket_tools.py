from enum import Enum

from pydantic import BaseModel, ConfigDict, Field
from pydantic.dataclasses import dataclass

from src.tools.tools_registry import ToolDefinition, ToolEntity

class TicketPriority(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"

class TicketStatus(str, Enum):
    OPEN = "open"
    CLOSE = "close"

@dataclass
class Ticket(ToolEntity):
    id: str
    build_id: str | None
    title: str
    description: str | list
    priority: TicketPriority
    status: TicketStatus
    component: str


TICKETS: dict[str, Ticket] = {
    "DEMO-142": Ticket("DEMO-142", "BUILD-42", "Submit button remains disabled", ("The submit button remains disabled", "after correcting an invalid email."), TicketPriority.HIGH, TicketStatus.OPEN, "contact-form"),
    "DEMO-143": Ticket("DEMO-143", None, "Incorrect dashboard label", "A dashboard label contains a typo.", TicketPriority.LOW, TicketStatus.OPEN, "dashboard"),
}

class TicketNotFound(Exception):
    pass

class GetTicketArguments(BaseModel):
    ticket_id: str = Field(min_length=1, description="The unique identifier of the ticket")

    model_config = ConfigDict(strict=True, extra="forbid")

class TicketTools:
    tickets_list: dict[str, Ticket] = TICKETS

    def get_ticket(self, args: GetTicketArguments) -> Ticket:
        ticket = self.tickets_list.get(args.ticket_id)
        if (ticket == None):
            raise TicketNotFound("Ticket " + args.ticket_id + " introuvable")

        return ticket

    def get_ticket_definition(self) -> ToolDefinition:
        return ToolDefinition(name="get_ticket", definition={
            "type": "function",
            "name": "get_ticket",
            "strict": True,
            "description": "Get a ticket from the ticket app using is ticket id"
        }, function=self.get_ticket, args_type=GetTicketArguments)
