import argparse
from dataclasses import asdict
from decimal import Decimal
import json
import logging
import os
import sys

from dotenv import load_dotenv
from openai import OpenAI

from src.batch_evaluator import Dataset
from src.dataset_loader import DatasetLoader
from src.evaluation_pipeline import EvaluationPipeline, EvaluationPipelineResult
from src.fixture_loader import Fixture, FixtureLoader
from src.live_evaluation_runner import LiveEvaluationCampaign, LiveEvaluationCampaignOutput, LiveEvaluationReport, LiveEvaluationRunInput, LiveEvaluationRunner
from src.models import ModelConfig

load_dotenv()

PROMPTS = {
    "prompt-v1": """Analyse le ticket et détermine s’il décrit un bug, une nouvelle fonctionnalité ou un travail de maintenance. Évalue la complexité du changement, résume le besoin, indique les fichiers concernés uniquement s’ils sont identifiables à partir du ticket, puis explique brièvement ton évaluation. Signale si une clarification ou une décision humaine est nécessaire. N’invente aucune information.""",
    "prompt-v2": """Évalue ce ticket avant son implémentation. Repère le résultat attendu, les contraintes ou dépendances mentionnées et les informations manquantes. Classe le ticket comme bug, feature ou maintenance, estime la complexité selon l’ampleur du travail, résume le changement et relève les fichiers concernés lorsqu’ils sont explicitement cités ou clairement identifiables. Indique si le ticket peut être traité sans clarification humaine et justifie ton analyse sans supposer de détails absents."""
}
logger = logging.getLogger(__name__)

def run(dataset_path: str, baseline_prompt_id: str, candidate_prompt_id: str, output_dir_path: str, max_cost: Decimal) -> LiveEvaluationCampaignOutput:
    dataset: Dataset = DatasetLoader().load_file(dataset_path)

    if (baseline_prompt_id not in PROMPTS):
        sys.stderr.write("Invalid Baseline prompt ID: " + baseline_prompt_id)
    baseline_prompt = PROMPTS[baseline_prompt_id]

    if (candidate_prompt_id not in PROMPTS):
        sys.stderr.write("Invalid Candidate prompt ID: " + candidate_prompt_id)
    candidate_prompt = PROMPTS[candidate_prompt_id]

    key = os.getenv("OPENAI_API_KEY")
    if (key == None) :
        logger.exception("The OPENAI_API_KEY is not set in env vars")
        sys.exit(1)

    client = OpenAI(api_key=key, timeout=20.0, max_retries=2)
    live_evaluator = LiveEvaluationRunner(client)

    model = os.getenv("MODEL")

    if (model == None) :
        logger.exception("The MODEL is not set in env vars")
        sys.exit(1)

    report = live_evaluator.start_campaign(
        LiveEvaluationCampaign(
            model=ModelConfig(model, 32000, 8000, Decimal("2"), Decimal("10")),
            dataset=dataset,
            max_cost=max_cost,
            max_llm_call=36,
            max_duration_sec=180
        ),
        LiveEvaluationRunInput(
            baseline_prompt={
                "id": baseline_prompt_id,
                "prompt": baseline_prompt
            },
            candidate_prompt={
                "id": candidate_prompt_id,
                "prompt": candidate_prompt
            },
            output_dir_path=output_dir_path,
        )
    )
    return report

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live Evaluation of a dataset comparing two prompts")
    parser.add_argument("--dataset", required=True, help="JSON ticket evaluation dataset")
    parser.add_argument("--baseline", required=True, help="baseline prompt ID")
    parser.add_argument("--candidate", required=True, help="candidate prompt ID")
    parser.add_argument("--output-dir", required=True, help="directory where artifacts will be saved")
    parser.add_argument("--max-cost", required=True, help="max cost in USD of the live evaluation")
    args = parser.parse_args(argv)

    try:
        report = run(args.dataset, args.baseline, args.candidate, args.__getattribute__("output_dir"), Decimal(args.__getattribute__("max_cost")))
    except Exception as exc:
        print(f"live evaluation error: {exc}", file=sys.stderr)
        return 2

    sys.stdout.write(report.to_json())
    return 0 if report.results.regression.passed else 1

if __name__ == "__main__":
    sys.exit(main())
