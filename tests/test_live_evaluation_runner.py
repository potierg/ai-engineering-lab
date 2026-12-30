from dataclasses import dataclass
from decimal import Decimal
from types import SimpleNamespace

import pytest

from src.batch_evaluator import Dataset, DatasetCase
from src.fixture_loader import FixtureLoader
from src.live_evaluation_runner import (
    LiveEvaluationCampaign,
    LiveEvaluationRunInput,
    LiveEvaluationRunner,
)
from src.models import (
    ContextBuildMetrics,
    ContextRole,
    LLMResult,
    LLMResultCostUsage,
    LLMResultUsage,
    ModelConfig,
    TicketAnalysis,
    TicketAnalysisCategory,
    TicketAnalysisComplexity,
)
from src.ticket_orchestrator import AgentConfig, TicketOrchestrator


def analysis(summary: str = "Une analyse sans annotation") -> TicketAnalysis:
    return TicketAnalysis(
        category=TicketAnalysisCategory.BUG,
        complexity=TicketAnalysisComplexity.LOW,
        summary=summary,
        affected_files=["src/form.py"],
        requires_human=False,
        reason="Le ticket décrit un dysfonctionnement.",
    )


def make_dataset(case_ids=("T-1", "T-2")) -> Dataset:
    return Dataset(
        name="tickets",
        version="dataset-1",
        description="Dataset de test",
        cases=[
            DatasetCase(
                id=case_id,
                input={"title": f"Titre {case_id}", "description": f"Description {case_id}"},
                expected=analysis(f"Annotation attendue {case_id}"),
                tags=[],
            )
            for case_id in case_ids
        ],
    )


def make_campaign(dataset: Dataset, *, max_cost=Decimal("10"), max_calls=20, max_duration=60):
    return LiveEvaluationCampaign(
        model=ModelConfig("gpt-4o-mini", 32000, 8000, Decimal("1"), Decimal("2")),
        dataset=dataset,
        max_cost=max_cost,
        max_llm_call=max_calls,
        max_duration_sec=max_duration,
    )


def make_input(output_dir, baseline="prompt-a", candidate="prompt-b"):
    return LiveEvaluationRunInput(
        baseline_prompt={"id": baseline, "prompt": f"Texte {baseline}"},
        candidate_prompt={"id": candidate, "prompt": f"Texte {candidate}"},
        output_dir_path=str(output_dir),
    )


@dataclass
class AgentResponse:
    structured_object: TicketAnalysis | None = None
    llm_calls: int = 1
    tokens: int = 12
    cost: Decimal = Decimal("0.01")
    duration_ms: float = 0
    response_code: int = 0
    error_cause: str | None = None
    elapsed_sec: float = 0


class SimulatedAgent:
    """Agent sans réseau dont chaque exécution consomme une réponse prédéfinie."""

    def __init__(self, responses, clock=None):
        self.responses = list(responses)
        self.clock = clock
        self.calls = []
        self.llm_calls_started = 0
        self._results = None

    def run_loop_analysis(self, *, ticket_id, allowed_tools, agent_config: AgentConfig, prompt):
        self.calls.append((ticket_id, prompt, agent_config))
        response = self.responses[0]
        if agent_config.max_execution_seconds <= 0:
            self._results = SimpleNamespace(
                usage=SimpleNamespace(usd_cost=Decimal("0"), total_token=0),
                execution_metrics=SimpleNamespace(llm_calls=0),
                duration_ms=0,
                structured_object=None,
                error=SimpleNamespace(cause="deadline exceeded"),
            )
            return 1
        if response.cost > agent_config.global_budget:
            self._results = SimpleNamespace(
                usage=SimpleNamespace(usd_cost=Decimal("0"), total_token=0),
                execution_metrics=SimpleNamespace(llm_calls=0),
                duration_ms=0,
                structured_object=None,
                error=SimpleNamespace(cause="insufficient budget"),
            )
            return 1

        response = self.responses.pop(0)
        self.llm_calls_started += response.llm_calls
        self._results = SimpleNamespace(
            usage=SimpleNamespace(usd_cost=response.cost, total_token=response.tokens),
            execution_metrics=SimpleNamespace(llm_calls=response.llm_calls),
            duration_ms=response.duration_ms,
            structured_object=response.structured_object,
            error=SimpleNamespace(cause=response.error_cause) if response.error_cause else None,
        )
        if self.clock is not None:
            elapsed_sec = response.elapsed_sec or response.duration_ms / 1000
            self.clock.advance(elapsed_sec)
        return response.response_code

    def get_results(self):
        return self._results


class ControlledClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def runner_with_agent(monkeypatch, responses, clock=None):
    agent = SimulatedAgent(responses, clock)
    runner = LiveEvaluationRunner(client=object())
    runner.ticket_orchestrator = agent
    monkeypatch.setattr(runner, "_init_runner", lambda *_: setattr(runner, "ticket_orchestrator", agent))
    return runner, agent


def attempt_campaign(runner, campaign, run_input):
    try:
        runner.start_campaign(campaign, run_input)
    except Exception as exc:
        return exc
    return None


def test_nominal_campaign_aggregates_both_versions_and_saves_reloadable_fixtures(monkeypatch, tmp_path):
    dataset = make_dataset()
    responses = [
        AgentResponse(analysis("baseline 1"), llm_calls=2, tokens=20, cost=Decimal("0.02"), duration_ms=10),
        AgentResponse(analysis("baseline 2"), llm_calls=2, tokens=21, cost=Decimal("0.03"), duration_ms=20),
        AgentResponse(analysis("candidate 1"), llm_calls=2, tokens=22, cost=Decimal("0.04"), duration_ms=30),
        AgentResponse(analysis("candidate 2"), llm_calls=2, tokens=23, cost=Decimal("0.05"), duration_ms=40),
    ]
    clock = ControlledClock()
    monkeypatch.setattr("src.live_evaluation_runner.perf_counter", clock)
    runner, agent = runner_with_agent(monkeypatch, responses, clock)

    output = runner.start_campaign(make_campaign(dataset), make_input(tmp_path))

    assert [report.status for report in output.report] == ["completed", "completed"]
    assert [report.llm_calls for report in output.report] == [4, 4]
    assert [report.tokens for report in output.report] == [41, 45]
    assert [report.usd_cost for report in output.report] == [Decimal("0.05"), Decimal("0.09")]
    assert output.llm_calls == 8
    assert output.tokens == 86
    assert output.usd_cost == Decimal("0.14")
    assert [report.duration_ms for report in output.report] == [30, 70]
    assert output.duration_ms == 100
    assert output.results.baseline.total_cases == output.results.candidate.total_cases == 2
    assert len(agent.calls) == 4

    loader = FixtureLoader()
    baseline = loader.load_file(str(tmp_path / "baseline.json"))
    candidate = loader.load_file(str(tmp_path / "candidate.json"))
    assert baseline.version == "prompt-a"
    assert candidate.version == "prompt-b"
    assert set(baseline.results) == set(candidate.results) == {"T-1", "T-2"}
    assert (tmp_path / "campaign.json").is_file()


def test_agent_tickets_contain_only_input_fields_and_no_ground_truth(monkeypatch):
    dataset = make_dataset(("PRIVATE-ID",))
    runner = LiveEvaluationRunner(client=object())
    runner._init_runner(make_campaign(dataset), make_input("unused"))

    ticket_tools = runner.ticket_orchestrator.tool_registry.definitions["get_ticket"].function.__self__
    ticket = ticket_tools.tickets_list["PRIVATE-ID"]
    assert ticket.title == "Titre PRIVATE-ID"
    assert ticket.description == "Description PRIVATE-ID"
    assert "expected" not in vars(ticket)
    assert "Annotation attendue" not in repr(ticket)


def test_selected_prompt_is_part_of_the_context_passed_to_the_llm():
    selected_prompt = "PROMPT UNIQUE À INJECTER"
    response = LLMResult(
        id="response-1",
        model="fake-model",
        structured_object=analysis(),
        usage=LLMResultUsage(),
        cost_usage=LLMResultCostUsage(Decimal("0"), Decimal("0")),
        status="success",
        metrics=ContextBuildMetrics(1, 1, 0),
        llm_api_called=True,
    )

    class SimulatedLLM:
        def __init__(self):
            self.contexts = []
            self.model_config = ModelConfig("gpt-4o-mini", 32000, 8000, Decimal("1"), Decimal("2"))

        def execute(self, parameters):
            self.contexts.append(parameters.context_items)
            self.result = response
            return 0

        def get_results(self):
            return self.result

    simulated_llm = SimulatedLLM()
    orchestrator = TicketOrchestrator(simulated_llm, SimpleNamespace(get_schemas=lambda _tools: []))

    assert orchestrator.run_loop_analysis(
        ticket_id="T-1",
        allowed_tools=["get_ticket"],
        agent_config=AgentConfig(Decimal("1"), 1, 0, 30),
        prompt=selected_prompt,
    ) == 0

    sent_context = simulated_llm.contexts[0]
    assert any(item.content == selected_prompt and item.role == ContextRole.SYSTEM for item in sent_context)


@pytest.mark.parametrize(
    "response",
    [
        AgentResponse(structured_object=None, response_code=1, error_cause="missing structured output"),
        AgentResponse(structured_object=None, response_code=0),
        AgentResponse(structured_object="not a TicketAnalysis", response_code=0),
    ],
    ids=["absent-after-agent-failure", "absent-with-success-status", "invalid-structured-object"],
)
def test_missing_structured_response_never_becomes_a_verdict(monkeypatch, tmp_path, response):
    runner, _ = runner_with_agent(monkeypatch, [response])
    dataset = make_dataset(("T-1",))

    fixture, report = runner._generate_fixture(
        dataset, "prompt-a", "prompt", str(tmp_path / "fixture.json"), Decimal("1"), 4, 30
    )

    assert report.status == "incomplete"
    assert fixture.results is None


def test_agent_failure_keeps_resource_usage_consumed_before_failure(monkeypatch, tmp_path):
    runner, _ = runner_with_agent(
        monkeypatch,
        [AgentResponse(response_code=1, error_cause="provider failure", llm_calls=2, tokens=31, cost=Decimal("0.07"))],
    )

    fixture, report = runner._generate_fixture(
        make_dataset(("T-1",)), "prompt-a", "prompt", str(tmp_path / "fixture.json"), Decimal("1"), 4, 30
    )

    assert report.status == "incomplete"
    assert report.stop_reason == "provider failure"
    assert report.llm_calls == 2
    assert report.tokens == 31
    assert report.usd_cost == Decimal("0.07")
    # L'échec a consommé des ressources, mais la fixture reste sans verdict.
    assert fixture.results is None


def test_global_financial_limit_prevents_agent_start_when_remaining_budget_is_insufficient(monkeypatch, tmp_path):
    dataset = make_dataset(("T-1", "T-2"))
    # Le budget restant couvre le premier ticket candidate, mais pas un appel de plus.
    runner, agent = runner_with_agent(
        monkeypatch,
        [
            AgentResponse(analysis(), cost=Decimal("0.45")),
            AgentResponse(analysis(), cost=Decimal("0.45")),
            AgentResponse(analysis(), cost=Decimal("0.10")),
            AgentResponse(analysis(), cost=Decimal("0.10")),
        ],
    )

    error = attempt_campaign(
        runner,
        make_campaign(dataset, max_cost=Decimal("1.05")),
        make_input(tmp_path),
    )

    assert agent.llm_calls_started == 3
    assert isinstance(error, Exception)


def test_global_llm_call_limit_does_not_start_fourth_agent_run(monkeypatch, tmp_path):
    dataset = make_dataset(("T-1", "T-2"))
    runner, agent = runner_with_agent(
        monkeypatch,
        [
            AgentResponse(analysis("baseline 1"), llm_calls=2),
            AgentResponse(analysis("baseline 2"), llm_calls=2),
            AgentResponse(analysis("candidate 1"), llm_calls=2),
            # Réponse sentinelle: le quatrième agent n'a pas le droit de la consommer.
            AgentResponse(analysis("interdit"), llm_calls=1),
        ],
    )

    error = attempt_campaign(runner, make_campaign(dataset, max_calls=6), make_input(tmp_path))

    assert len(agent.calls) == 3
    assert [ticket_id for ticket_id, _prompt, _config in agent.calls] == ["T-1", "T-2", "T-1"]
    assert isinstance(error, Exception)


def test_global_deadline_prevents_new_agent_run_after_expiration(monkeypatch, tmp_path):
    import src.live_evaluation_runner as live_runner_module

    clock = ControlledClock()
    monkeypatch.setattr(live_runner_module, "perf_counter", clock)
    dataset = make_dataset(("T-1",))
    runner, agent = runner_with_agent(
        monkeypatch,
        [
            # Le résultat et l'horloge contrôlée reflètent la même durée consommée.
            AgentResponse(analysis("baseline"), duration_ms=2_000, elapsed_sec=2),
            AgentResponse(analysis("candidate")),
        ],
        clock,
    )

    error = attempt_campaign(runner, make_campaign(dataset, max_duration=1), make_input(tmp_path))

    assert [prompt for _ticket_id, prompt, _config in agent.calls] == ["Texte prompt-a"]
    assert agent.llm_calls_started == 1
    assert clock.now == 2
    assert isinstance(error, Exception)
    assert isinstance(error, Exception)


@pytest.mark.parametrize(
    ("outcome", "expected_code"),
    [("passed", 0), ("regressed", 1), ("error", 2)],
)
def test_cli_exit_codes_are_distinct_without_network(monkeypatch, capsys, outcome, expected_code):
    import src.live_evaluation_cli as cli

    calls = []

    class FakeReport:
        def __init__(self, passed):
            self.results = SimpleNamespace(regression=SimpleNamespace(passed=passed))

        def to_json(self):
            return '{"simulated": true}'

    def simulated_run(*_args, **_kwargs):
        calls.append("run")
        if outcome == "error":
            raise RuntimeError("agent failed")
        return FakeReport(passed=outcome == "passed")

    monkeypatch.setattr(cli, "run", simulated_run)
    code = cli.main([
        "--dataset", "unused.json",
        "--baseline", "prompt-v1",
        "--candidate", "prompt-v2",
        "--output-dir", "unused-output",
        "--max-cost", "1.00",
    ])

    assert code == expected_code
    assert calls == ["run"]
    assert capsys.readouterr().out in ('{"simulated": true}', "")

