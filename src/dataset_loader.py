from src.batch_evaluator import Dataset, DatasetCase, DatasetTag
import json

from src.models import TicketAnalysis, TicketAnalysisCategory, TicketAnalysisComplexity

class DatasetLoader:

    def load_file(self, filename: str) -> Dataset:
        try:
            with open(filename) as json_file:
                json_data = json.load(json_file)
        except:
            raise Exception("Json file unvalid")

        return self.load(json_data)

    def load(self, raw_dataset):
        uniq_ids = list([])

        if ("name" not in raw_dataset):
            raise Exception("Missing attribute name")

        if ("version" not in raw_dataset):
            raise Exception("Missing attribute version")

        if ("description" not in raw_dataset):
            raise Exception("Missing attribute description")

        if ("cases" not in raw_dataset):
            raise Exception("Missing attribute cases")

        dataset = Dataset(raw_dataset['name'], raw_dataset["version"], raw_dataset["description"], [])
        raw_cases = raw_dataset["cases"]

        if (len(raw_cases) == 0):
            raise Exception("Dataset cases cannot be empty")

        for data in raw_cases:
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

            one_data_set = DatasetCase(id=data["id"], input={
                "title": data["input"]["title"],
                "description": data["input"]["description"]
            }, expected=expected, tags=tags)

            dataset.cases.append(one_data_set)

        return dataset
    pass