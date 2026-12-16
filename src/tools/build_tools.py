from enum import Enum

from pydantic import BaseModel, ConfigDict, Field
from pydantic.dataclasses import dataclass

from src.tools.tools_registry import ToolDefinition, ToolEntity

class BuildStatus(str, Enum):
    SUCCESS = "success"
    FAILED = "failed"

@dataclass
class Build(ToolEntity):
    id: str
    status: BuildStatus
    branch: str
    failed_tests: int

BUILDS = {
    "BUILD-42": Build("BUILD-42", BuildStatus.FAILED, "feature/contact-form", 2),
    "BUILD-43": Build("BUILD-43", BuildStatus.SUCCESS, "main", 0)
}

class BuildNotFound(Exception):
    pass

class GetBuildStatusArguments(BaseModel):
    build_id: str = Field(min_length=1, description="The unique identifier of the build")

    model_config = ConfigDict(strict=True, extra="forbid")

class BuildTools:
    builds_list: dict[str, Build] = BUILDS

    def get_build_status(self, args: GetBuildStatusArguments) -> Build:
        ticket = self.builds_list.get(args.build_id)
        if (ticket == None):
            raise BuildNotFound("Build " + args.build_id + " introuvable")

        return ticket

    def get_build_status_definition(self) -> ToolDefinition:
        return ToolDefinition(name="get_build_status", definition={
            "type": "function",
            "name": "get_build_status",
            "strict": True,
            "description": "Get a build status from the build list using is build id"
        }, function=self.get_build_status, args_type=GetBuildStatusArguments)
