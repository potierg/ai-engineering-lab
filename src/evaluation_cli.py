import argparse
from dataclasses import asdict
import json
import sys

from src.batch_evaluator import Dataset
from src.dataset_loader import DatasetLoader
from src.evaluation_pipeline import EvaluationPipeline, EvaluationPipelineResult
from src.fixture_loader import Fixture, FixtureLoader

def run(dataset_path: str, baseline_path: str, candidate_path: str) -> EvaluationPipelineResult:
    dataset: list[Dataset] = DatasetLoader().load_file(dataset_path)
    baseline: Fixture = FixtureLoader().load_file(baseline_path)
    candidate: Fixture = FixtureLoader().load_file(candidate_path)

    return EvaluationPipeline().eval(dataset, baseline, candidate)

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate baseline and candidate ticket analyses")
    parser.add_argument("--dataset", required=True, help="JSON ticket evaluation dataset")
    parser.add_argument("--baseline", required=True, help="JSON baseline predictions")
    parser.add_argument("--candidate", required=True, help="JSON candidate predictions")
    args = parser.parse_args(argv)

    try:
        report = run(args.dataset, args.baseline, args.candidate)
    except Exception as exc:
        print(f"evaluation error: {exc}", file=sys.stderr)
        return 2

    sys.stdout.write(report.to_json())
    return 0 if report.regression.passed else 1


if __name__ == "__main__":
    sys.exit(main())
