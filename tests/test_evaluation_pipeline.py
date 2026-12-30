import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.batch_evaluator import Dataset, DatasetCase
from src.evaluation_pipeline import EvaluationPipeline
from src.fixture_loader import Fixture, FixtureLoader
from src.models import TicketAnalysis, TicketAnalysisCategory, TicketAnalysisComplexity
from src.regression_evaluator import RegressionPolicy


class TestEvaluationPipeline(unittest.TestCase):
    def setUp(self):
        self.dataset = Dataset(
            name="ticket-evaluation",
            version="ticket-evaluation-v1",
            description="Dataset pour les tests du pipeline",
            cases=[
                DatasetCase(
                    id="EVAL-001",
                    input={"title": "Options title", "description": "Make the options title bold"},
                    expected=TicketAnalysis(
                        category=TicketAnalysisCategory.BUG,
                        complexity=TicketAnalysisComplexity.LOW,
                        requires_human=True,
                        affected_files=["options.component.html", "options.component.scss"],
                        summary="Expected summary",
                        reason="Expected reason",
                    ),
                    tags=[],
                )
            ],
        )
        self.baseline_result = TicketAnalysis(
            category=TicketAnalysisCategory.BUG,
            complexity=TicketAnalysisComplexity.LOW,
            requires_human=True,
            affected_files=["options.component.html", "options.component.scss"],
            summary="Baseline summary",
            reason="Baseline reason",
        )
        self.bad_candidate_result = TicketAnalysis(
            category=TicketAnalysisCategory.FEATURE,
            complexity=TicketAnalysisComplexity.HIGH,
            requires_human=False,
            affected_files=["other.component.ts"],
            summary="Candidate summary",
            reason="Candidate reason",
        )
        self.baseline = Fixture(
            version="prompt-v1",
            dataset_version="ticket-evaluation-v1",
            results={"EVAL-001": self.baseline_result},
        )

    @staticmethod
    def _fixture_dict(version, result):
        return {
            "version": version,
            "dataset_version": "ticket-evaluation-v1",
            "results": {
                "EVAL-001": {
                    "category": result.category.value,
                    "complexity": result.complexity.value,
                    "requires_human": result.requires_human,
                    "affected_files": result.affected_files,
                    "summary": result.summary,
                    "reason": result.reason,
                }
            },
        }

    @staticmethod
    def _dataset_dict():
        return {
            "name": "ticket-evaluation",
            "version": "ticket-evaluation-v1",
            "description": "Dataset pour les tests du pipeline",
            "cases": [
                {
                    "id": "EVAL-001",
                    "input": {"title": "Options title", "description": "Make the options title bold"},
                    "expected": {
                        "category": "bug",
                        "complexity": "low",
                        "requires_human": True,
                        "affected_files": ["options.component.html", "options.component.scss"],
                    },
                    "tags": ["nominal"],
                }
            ],
        }

    @staticmethod
    def _write_json(path: Path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    def _write_cli_inputs(self, directory: Path, candidate_result):
        dataset_path = directory / "dataset.json"
        baseline_path = directory / "baseline.json"
        candidate_path = directory / "candidate.json"
        self._write_json(dataset_path, self._dataset_dict())
        self._write_json(baseline_path, self._fixture_dict("prompt-v1", self.baseline_result))
        self._write_json(candidate_path, self._fixture_dict("prompt-v2", candidate_result))
        return dataset_path, baseline_path, candidate_path

    @staticmethod
    def _run_cli(dataset_path: Path, baseline_path: Path, candidate_path: Path):
        project_root = Path(__file__).resolve().parents[1]
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "src.evaluation_cli",
                "--dataset", str(dataset_path),
                "--baseline", str(baseline_path),
                "--candidate", str(candidate_path),
            ],
            cwd=project_root,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_pipeline_success(self):
        report = EvaluationPipeline().eval(
            self.dataset,
            self.baseline,
            Fixture(
                version="prompt-v2",
                dataset_version="ticket-evaluation-v1",
                results={"EVAL-001": self.baseline_result},
            ),
        )

        self.assertEqual(report.baseline_version, "prompt-v1")
        self.assertEqual(report.candidate_version, "prompt-v2")
        self.assertEqual(report.dataset_version, "ticket-evaluation-v1")
        self.assertEqual(report.baseline.total_cases, 1)
        self.assertEqual(report.baseline.mean_score, 1)
        self.assertEqual(report.candidate.total_cases, 1)
        self.assertEqual(report.candidate.acceptance_rate, 1)
        self.assertTrue(report.regression.passed)
        self.assertEqual(report.regression.violations, [])

    def test_pipeline_regression(self):
        report = EvaluationPipeline().eval(
            self.dataset,
            self.baseline,
            Fixture(
                version="prompt-v2",
                dataset_version="ticket-evaluation-v1",
                results={"EVAL-001": self.bad_candidate_result},
            ),
        )

        self.assertEqual(report.candidate.acceptance_rate, 0)
        self.assertFalse(report.regression.passed)
        self.assertEqual(report.regression.regressed_cases, ["EVAL-001"])
        self.assertTrue(report.regression.violations)

    def test_dataset_version_mismatch(self):
        candidate = Fixture(
            version="prompt-v2",
            dataset_version="ticket-evaluation-v2",
            results={"EVAL-001": self.baseline_result},
        )

        with self.assertRaisesRegex(Exception, "dataset version doesn't match"):
            EvaluationPipeline().eval(self.dataset, self.baseline, candidate)

    def test_invalid_fixture_rejected(self):
        raw_fixture = self._fixture_dict("prompt-v1", self.baseline_result)
        raw_fixture["results"]["EVAL-001"]["summary"] = ""

        with self.assertRaisesRegex(ValueError, "Invalid fixture result 'EVAL-001'"):
            FixtureLoader().load(raw_fixture)

    def test_custom_regression_policy_is_used(self):
        custom_policy = RegressionPolicy(
            max_mean_score_drop=1.0,
            max_acceptance_rate_drop=1.0,
            max_critical_failures=1,
            max_regressed_cases=1,
        )
        pipeline = EvaluationPipeline()
        pipeline.set_policy(custom_policy)

        report = pipeline.eval(
            self.dataset,
            self.baseline,
            Fixture(
                version="prompt-v2",
                dataset_version="ticket-evaluation-v1",
                results={"EVAL-001": self.bad_candidate_result},
            ),
        )

        self.assertEqual(report.policy, custom_policy)
        self.assertTrue(report.regression.passed)
        self.assertEqual(report.regression.violations, [])

    def test_cli_success(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path, baseline_path, candidate_path = self._write_cli_inputs(
                Path(temp_dir), self.baseline_result
            )
            process = self._run_cli(dataset_path, baseline_path, candidate_path)

        self.assertEqual(process.returncode, 0, process.stderr)
        report = json.loads(process.stdout)
        self.assertTrue(report["regression"]["passed"])
        self.assertEqual(report["candidate_version"], "prompt-v2")

    def test_cli_quality_failure(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            dataset_path, baseline_path, candidate_path = self._write_cli_inputs(
                Path(temp_dir), self.bad_candidate_result
            )
            process = self._run_cli(dataset_path, baseline_path, candidate_path)

        self.assertEqual(process.returncode, 1, process.stderr)
        report = json.loads(process.stdout)
        self.assertFalse(report["regression"]["passed"])
        self.assertTrue(report["regression"]["violations"])

    def test_cli_execution_error(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            missing_dataset = Path(temp_dir) / "missing-dataset.json"
            baseline_path = Path(temp_dir) / "baseline.json"
            candidate_path = Path(temp_dir) / "candidate.json"
            self._write_json(baseline_path, self._fixture_dict("prompt-v1", self.baseline_result))
            self._write_json(candidate_path, self._fixture_dict("prompt-v2", self.baseline_result))

            process = self._run_cli(missing_dataset, baseline_path, candidate_path)

        self.assertEqual(process.returncode, 2)
        self.assertEqual(process.stdout, "")
        self.assertIn("evaluation error:", process.stderr)
        self.assertIn("Json file unvalid", process.stderr)
