from dataclasses import dataclass
import dataclasses
from decimal import Decimal
import json
import sys
from time import perf_counter

from openai import OpenAI

from src.batch_evaluator import Dataset
from src.evaluation_pipeline import EvaluationPipeline, EvaluationPipelineResult
from src.fixture_loader import Fixture, FixtureLoader
from src.llm_runner import LLMRunner
from src.models import ModelConfig, TicketAnalysis, _json_default
from src.ticket_orchestrator import AgentConfig, TicketOrchestrator
from src.tools.ticket_tools import Ticket, TicketPriority, TicketStatus, TicketTools
from src.tools.tools_registry import ToolsRegistry

@dataclass
class LiveEvaluationRunInput:
    baseline_prompt: dict[str, str]
    candidate_prompt: dict[str, str]
    output_dir_path: str

@dataclass
class LiveEvaluationReport:
    prompt_id: str = ""
    prompt: str = ""
    tokens: int = 0
    usd_cost: Decimal = Decimal("0")
    duration_ms: int = 0
    status: str = "incomplete"
    llm_calls: int = 0
    stop_reason: str | None = None

@dataclass
class LiveEvaluationCampaign:
    model: ModelConfig
    dataset: Dataset
    max_cost: int
    max_llm_call: int
    max_duration_sec: int

@dataclass
class LiveEvaluationCampaignOutput:
    model: str
    report: LiveEvaluationReport
    results: EvaluationPipelineResult

    tokens: int = 0
    usd_cost: Decimal = Decimal("0")
    duration_ms: int = 0
    llm_calls: int = 0

    def to_json(self, indent: bool = False):
        return json.dumps(dataclasses.asdict(self), indent=4 if indent else 0, ensure_ascii=False, default=_json_default)

class LiveEvaluationRunner:
    client: OpenAI
    ticket_orchestrator: TicketOrchestrator

    def __init__(self, client: OpenAI, ):
        self.client = client
        pass

    def _init_tickets_list(self, dataset: Dataset) -> dict[str, Ticket]:
        tickets: dict[str, Ticket] = {}
        for one_case in dataset.cases:
            tickets[one_case.id] = Ticket(one_case.id, None, one_case.input['title'], one_case.input['description'], TicketPriority.LOW, TicketStatus.OPEN, "")
        return tickets

    def _init_runner(self, campaign: LiveEvaluationCampaign, input: LiveEvaluationRunInput):
        runner = LLMRunner(self.client, campaign.model,
            2000,
            Decimal("0.10"),
            24000
        )
        tool_registry = ToolsRegistry()
        ticket_tools = TicketTools()
        ticket_tools.tickets_list = self._init_tickets_list(campaign.dataset)

        tool_registry.register(ticket_tools.get_ticket_definition())
        self.ticket_orchestrator = TicketOrchestrator(runner, tool_registry)

    def start_campaign(self, campaign: LiveEvaluationCampaign, input: LiveEvaluationRunInput) -> LiveEvaluationCampaignOutput:
        start = perf_counter()

        self._init_runner(campaign, input)

        budget_remaining: Decimal = campaign.max_cost
        llm_call_remaining: int = campaign.max_llm_call
        time_sec_remaining: int = campaign.max_duration_sec

        baseline, baseline_report = self._generate_fixture(
            dataset=campaign.dataset,
            prompt_id=input.baseline_prompt["id"],
            prompt=input.baseline_prompt["prompt"],
            output_file=input.output_dir_path + "/baseline.json",
            budget_remaining=budget_remaining,
            llm_call_remaining=llm_call_remaining,
            time_sec_remaining=time_sec_remaining
        )

        if baseline_report.status != "completed":
            raise Exception("An error happened, the baseline analysis cannot be completed")


        budget_remaining -= baseline_report.usd_cost
        llm_call_remaining -= baseline_report.llm_calls
        time_sec_remaining -= int(baseline_report.duration_ms / 1000)

        candidate, candidate_report = self._generate_fixture(
            dataset=campaign.dataset,
            prompt_id=input.candidate_prompt["id"],
            prompt=input.candidate_prompt["prompt"],
            output_file=input.output_dir_path + "/candidate.json",
            budget_remaining=budget_remaining,
            llm_call_remaining=llm_call_remaining,
            time_sec_remaining=time_sec_remaining
        )

        if candidate_report.status != "completed":
            raise Exception("An error happened, the candidate analysis cannot be completed")

        end = perf_counter()

        campaign_output = LiveEvaluationCampaignOutput(
            model=campaign.model.name,
            report=[
                baseline_report,
                candidate_report
            ],
            usd_cost=baseline_report.usd_cost + candidate_report.usd_cost,
            duration_ms=(end - start) * 1000,
            tokens=baseline_report.tokens + candidate_report.tokens,
            llm_calls=baseline_report.llm_calls + candidate_report.llm_calls,
            results=EvaluationPipeline().eval(campaign.dataset, baseline, candidate)
        )

        with open(input.output_dir_path + "/campaign.json", "w", encoding="utf-8") as json_file:
            json_file.write(campaign_output.to_json(indent=True))
            json_file.write("\n")

        return campaign_output

    def _generate_fixture(self, dataset: Dataset, prompt_id: str, prompt: str, output_file: str, budget_remaining: Decimal, llm_call_remaining: int, time_sec_remaining: int) -> tuple[Fixture, LiveEvaluationReport]:
        live_eval_results: Fixture = Fixture(version=prompt_id, dataset_version=dataset.version, results={})
        total_cost: Decimal = Decimal("0")
        tokens: int = 0
        llm_calls: int = 0
        status: str = "completed"
        stop_reason: str | None = None

        start = perf_counter()

        for one_data in dataset.cases:
            if (llm_call_remaining <= 0 or budget_remaining <= Decimal("0") or time_sec_remaining <= 0):
                stop_reason = "exceeded_limits"
                status = "incomplete"
                break;

            responseCode = self.ticket_orchestrator.run_loop_analysis(
                ticket_id=one_data.id,
                allowed_tools=["get_ticket"],
                agent_config=AgentConfig(budget_remaining, llm_call_remaining, 2, time_sec_remaining),
                prompt=prompt
            )

            ticket_analysis_result = self.ticket_orchestrator.get_results()

            if (ticket_analysis_result != None):
                budget_remaining -= ticket_analysis_result.usage.usd_cost
                llm_call_remaining -= ticket_analysis_result.execution_metrics.llm_calls
                time_sec_remaining -= int((ticket_analysis_result.duration_ms / 1000))

                total_cost += ticket_analysis_result.usage.usd_cost
                tokens += ticket_analysis_result.usage.total_token
                llm_calls += ticket_analysis_result.execution_metrics.llm_calls

                live_eval_results.results[one_data.id] = ticket_analysis_result.structured_object

            if (responseCode != 0):
                stop_reason = self.ticket_orchestrator.get_results().error.cause
                status = "incomplete"
                break

            if (ticket_analysis_result.structured_object == None):
                stop_reason = "structured_object_null"
                status = "incomplete"
                break

            if (isinstance(ticket_analysis_result.structured_object, TicketAnalysis) == False):
                stop_reason = "structured_object_invalid"
                status = "incomplete"
                break

        if status == "incomplete":
            live_eval_results.results = None

        end = perf_counter()

        FixtureLoader().save(live_eval_results, output_file)
        return (live_eval_results, LiveEvaluationReport(
            tokens=tokens,
            duration_ms=(end - start) * 1000,
            usd_cost=total_cost,
            prompt_id=prompt_id,
            prompt=prompt,
            llm_calls=llm_calls,
            status=status,
            stop_reason=stop_reason
        ))