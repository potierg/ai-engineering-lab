import json
from dataclasses import dataclass

from pydantic import ValidationError

from src.models import TicketAnalysis

@dataclass
class Fixture:
    version: str
    dataset_version: str
    results: dict[str, TicketAnalysis]

class FixtureLoader:

    def load_file(self, filename: str) -> Fixture:
        try:
            with open(filename) as json_file:
                json_data = json.load(json_file)
        except:
            raise Exception("Json file unvalid")

        return self.load(json_data)

    def load(self, raw_fixture: dict) -> Fixture:
        if not isinstance(raw_fixture, dict):
            raise ValueError("Fixture must be a JSON object")

        for field_name in ("version", "dataset_version"):
            value = raw_fixture.get(field_name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Fixture must contain a non-empty '{field_name}' string")

        raw_results = raw_fixture.get("results")
        if not isinstance(raw_results, dict) or not raw_results:
            raise ValueError("Fixture must contain a non-empty 'results' object")

        results: dict[str, TicketAnalysis] = {}
        for result_id, raw_result in raw_results.items():
            if not isinstance(result_id, str) or not result_id.strip():
                raise ValueError("Fixture result IDs must be non-empty strings")
            if not isinstance(raw_result, dict):
                raise ValueError(f"Fixture result '{result_id}' must be a JSON object")

            # Summary and reason are not part of the evaluation score. Fixtures
            # may leave them empty, while TicketAnalysis requires non-empty text.
            summary = raw_result.get("summary")
            reason = raw_result.get("reason")
            if not isinstance(summary, str) or not isinstance(reason, str):
                raise ValueError(f"Fixture result '{result_id}' must contain string summary and reason fields")

            validated_data = {**raw_result, "summary": summary or "not evaluated", "reason": reason or "not evaluated"}
            try:
                analysis = TicketAnalysis.model_validate(validated_data)
            except ValidationError as exc:
                raise ValueError(f"Invalid fixture result '{result_id}': {exc}") from exc

            if not summary or not reason:
                analysis = analysis.model_copy(update={"summary": summary, "reason": reason})
            results[result_id] = analysis

        return Fixture(
            version=raw_fixture["version"],
            dataset_version=raw_fixture["dataset_version"],
            results=results,
        )
