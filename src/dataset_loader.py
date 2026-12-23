from src.batch_evaluator import Dataset, DatasetTag
import json

from src.models import TicketAnalysis, TicketAnalysisCategory, TicketAnalysisComplexity

class DatasetLoader:

    def load_file(self, filename: str) -> list[Dataset]:
        try:
            with open(filename) as json_file:
                json_data = json.load(json_file)
        except:
            raise Exception("Json file unvalid")

        return self.load(json_data)

    def load(self, raw_dataset):
        uniq_ids = list([])
        dataset: list[Dataset] = list([])

        if (len(raw_dataset) == 0):
            raise Exception("Dataset cannot be empty")

        for data in raw_dataset:
            if ("id" not in data.keys()):
                raise Exception("Missing attribute id")

            if ("input" not in data.keys()):
                raise Exception("Missing attribute input")

            if ("expected" not in data.keys()):
                raise Exception("Missing attribute expected")

            if ("tags" not in data.keys()):
                raise Exception("Missing attribute tags")

            if data['id'] in uniq_ids:
                raise Exception("Duplicate identifier")

            uniq_ids.append(data["id"])

            data_expected = data["expected"]
            if (len(data_expected.keys()) == 0):
                raise Exception("Expected cannot be empty")
            try:
                expected = TicketAnalysis(category=TicketAnalysisCategory(data_expected["category"]), 
                                            complexity=TicketAnalysisComplexity(data_expected["complexity"]), 
                                            requires_human=data_expected["requires_human"], 
                                            affected_files=data_expected["affected_files"],
                                            summary="sum",
                                            reason="rea"
                                        )
            except Exception as e:
                raise Exception("Invalid expected format")

            tags = []
            for tag in data["tags"]:
                tags.append(DatasetTag(tag))

            one_data_set = Dataset(id=data["id"], input={
                "title": data["input"]["title"],
                "description": data["input"]["description"]
            }, expected=expected, tags=tags)

            dataset.append(one_data_set)

        return dataset
    pass