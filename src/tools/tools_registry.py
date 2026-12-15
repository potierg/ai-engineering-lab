from typing import Any

from src.models import ToolDefinition

class ToolConflict(Exception):
    pass

class InvalidTool(Exception):
    pass

class ToolsRegistry:
    definitions: dict[str, ToolDefinition] = dict([])

    def __init__(self):
        self.definitions: dict[str, ToolDefinition] = {}

    def register(self, tool: ToolDefinition):
        if self.contains(tool.name):
            raise ToolConflict("The definition is already registered")

        self.definitions[tool.name] = tool
        return True

    def get(self, name: str) -> ToolDefinition:
        if self.contains(name) == False:
            raise InvalidTool("The definition is not registered")

        return self.definitions[name]

    def get_schemas(self, names: list[str]) -> list[str]:
        schemas = list([])

        for name in names:
            try:
                schema = self.get(name).definition
                schemas.append(schema)
            except:
                raise InvalidTool("The definition of " + name + " is not registered")

        return schemas

    def contains(self, name: str) -> bool:
        if name in self.definitions:
            return True
        return False

    def resolve(self, name: str, parameters: Any):
        definition = self.get(name)
        return definition.function(**parameters)