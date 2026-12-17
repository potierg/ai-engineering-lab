import dataclasses
import json
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, ValidationError
from pydantic.dataclasses import dataclass

from src.models import _json_default

class ToolFormat(Exception):
    pass

class ToolConflict(Exception):
    pass

class InvalidTool(Exception):
    pass

class InvalidToolArguments(Exception):
    pass

class ToolExecutionError(Exception):
    pass

class ToolEntity:
    def to_json(self):
        return json.dumps(dataclasses.asdict(self), ensure_ascii=False, default=_json_default)

class ToolDefinition(BaseModel):
    name: str
    definition: dict[str, Any]
    function: Callable[..., Any]
    args_type: type[BaseModel]

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

class ToolsRegistry:
    definitions: dict[str, ToolDefinition] = dict([])

    def __init__(self):
        self.definitions: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition):
        if self.contains(tool.name):
            raise ToolConflict("The definition is already registered")

        json_schema = tool.definition
        if json_schema['name'] != tool.name:
            raise ToolFormat("The tool name doesn't match the name in the definition")

        tool.definition['parameters'] = tool.args_type.model_json_schema()

        self.definitions[tool.name] = tool
        return True

    def get(self, name: str) -> ToolDefinition:
        if self.contains(name) == False:
            raise InvalidTool("The definition is not registered")

        return self.definitions[name]

    def get_schemas(self, names: list[str]) -> list[dict[str, Any]]:
        schemas = list([])

        for name in names:
            schema = self.get(name).definition
            schemas.append(schema)

        return schemas

    def contains(self, name: str) -> bool:
        if name in self.definitions:
            return True
        return False

    def validate_parameters(self, name: str, parameters: Any) -> BaseModel:
        try:
            definition = self.get(name)
            args =  definition.args_type.model_validate(parameters)
            return args
        except ValidationError as e:
            raise InvalidToolArguments(str(e)) from e


    def resolve(self, name: str, parameters: Any):
        definition = self.get(name)
        args = self.validate_parameters(name, parameters)

        try:
            return definition.function(args)
        except Exception as e:
            raise ToolExecutionError(e)