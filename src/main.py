from decimal import Decimal
import json
import logging
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

from src.budget_manager import BudgetManager
from src.models import CodeReviewResult, ContextItem, ContextRole, ModelConfig, TicketAnalysis
from src.runner import Runner

load_dotenv()

logger = logging.getLogger(__name__)
budgetManager = BudgetManager()

class App:
    runner: Runner

    def __init__(self, runner: Runner):
        self.runner = runner
        pass

    def execute_prompt(self, prompt: str) -> int :
        result = self.runner.execute_prompt(prompt)
        sys.stdout.write(self.runner.get_results().to_json())
        return result

    def execute_ticket_analysis(self, context_items: tuple[ContextItem]) -> int :
        result = self.runner.execute_context(context_items, TicketAnalysis)

        sys.stdout.write(self.runner.get_results().to_json())
        return result

    def execute_code_review(self, context_items: tuple[ContextItem]) -> int :
        result = self.runner.execute_context(context_items, CodeReviewResult)

        sys.stdout.write(self.runner.get_results().to_json())
        return result

if __name__ == "__main__":
    key = os.getenv("OPENAI_API_KEY")
    if (key == None) :
        logger.exception("The OPENAI_API_KEY is not set in env vars")
        sys.exit(1)

    client = OpenAI(api_key=key, timeout=20.0, max_retries=2)

    model = os.getenv("MODEL")

    if (model == None) :
        logger.exception("The MODEL is not set in env vars")
        sys.exit(1)

    app = App(client, Runner(client,
            ModelConfig(model, 32000, 8000, Decimal("2"), Decimal("10")),
            2000,
            Decimal("0.10"),
            24000)
        )

    if (len(sys.argv) <= 1):
        ticket_payload_string = json.dumps({
            "title": "Submit button remains disabled after form correction",
            "description": "Un utilisateur remplit un formulaire Angular. Après avoir corrigé une adresse email invalide, le bouton de soumission reste désactivé malgré un formulaire apparemment valide.",
            "files": [
                "src/app/contact/contact-form.component.ts",
                "src/app/contact/contact-form.component.html",
                "src/app/contact/contact-form.component.spec.ts",
            ],
            "acceptance_criterion": "le bouton doit être activé lorsque tous les champs sont valides.",
        }, ensure_ascii=False)

        result = app.execute_ticket_analysis(tuple([
            ContextItem("instruction", ContextRole.SYSTEM, "Retourne une analyse structuré du ticket suivant", 100, True),
            ContextItem("context", ContextRole.TICKET, ticket_payload_string, 100, True),
            ContextItem("request", ContextRole.USER, "Aucune modification de code n'est demandée. Analyse uniquement le ticket.", 100, True)
        ]))

    else:
        prompt = sys.argv[1];
        result = app.execute_prompt(prompt)

    sys.exit(result)
