from src.models import Build, BuildStatus, ToolDefinition

BUILDS = {
    "BUILD-42": {
        "id": "BUILD-42",
        "status": "failed",
        "branch": "feature/contact-form",
        "failed_tests": 2
    },
    "BUILD-43": {
        "id": "BUILD-43",
        "status": "success",
        "branch": "main",
        "failed_tests": 0
    }
}

class BuildNotFound(Exception):
    pass

class BuildTools:
    builds_list: dict[str, Build] = BUILDS

    def get_build_status(self, build_id: str) -> Build:
        if isinstance(build_id, str) == False:
            raise TypeError()

        ticket = self.builds_list.get(build_id)
        if (ticket == None):
            raise BuildNotFound("Build " + build_id + " introuvable")

        return ticket

    def get_build_status_definition(self) -> ToolDefinition:
        return ToolDefinition("get_build_status", {
            "type": "function",
            "name": "get_build_status",
            "strict": True,
            "description": "Get a build status from the build list using is build id",
            "parameters": {
                "type": "object",
                "properties": {
                    "build_id": {
                        "type": "string",
                        "description": "The unique identifier of the build",
                    },
                },
                "required": ["build_id"],
                "additionalProperties": False,
            },
        }, self.get_build_status)