
import unittest

from src.models import ToolDefinition
from src.tools.tools_registry import InvalidTool, ToolConflict, ToolsRegistry
from src.tools.build_tools import BuildTools, BUILDS
from src.tools.ticket_tools import TicketTools, TICKETS


class TestTicketTools(unittest.TestCase):


    def test_register_and_get_tool(self):
        tool_registry: ToolsRegistry = ToolsRegistry()
        tool_registry.register(TicketTools().get_ticket_definition())

        self.assertEqual(len(tool_registry.definitions), 1)
        self.assertAlmostEqual(tool_registry.definitions['get_ticket'].name, "get_ticket")

        get_ticket_definition = tool_registry.get("get_ticket")
        self.assertEqual(get_ticket_definition.name, "get_ticket")

        pass

    def test_duplicate_tool_refused(self):
        tool_registry: ToolsRegistry = ToolsRegistry()
        tool_registry.register(TicketTools().get_ticket_definition())

        def test():
            pass

        with self.assertRaisesRegex(ToolConflict, "The definition is already registered"):
            tool_registry.register(ToolDefinition("get_ticket", "", test))

        self.assertEqual(len(tool_registry.definitions), 1)
        self.assertAlmostEqual(tool_registry.definitions['get_ticket'].name, "get_ticket")

        pass

    def test_unknown_tool_refused(self):
        tool_registry: ToolsRegistry = ToolsRegistry()

        with self.assertRaisesRegex(InvalidTool, "The definition is not registered"):
            tool_registry.get("get_ticket")

        with self.assertRaisesRegex(InvalidTool, "The definition is not registered"):
            tool_registry.resolve("get_ticket", {"ticket_id": "DEMO-142"})

        pass

    def test_selected_schemas(self):
        tool_registry: ToolsRegistry = ToolsRegistry()

        tool_registry.register(TicketTools().get_ticket_definition())
        tool_registry.register(BuildTools().get_build_status_definition())

        schemas = tool_registry.get_schemas(['get_build_status'])

        self.assertEqual(len(schemas), 1)
        self.assertEqual(schemas[0]['name'], "get_build_status")

        pass

    def test_execute_registered_handler(self):
        tool_registry: ToolsRegistry = ToolsRegistry()
        tool_registry.register(TicketTools().get_ticket_definition())
        tool_registry.register(BuildTools().get_build_status_definition())

        self.assertEqual(len(tool_registry.definitions), 2)

        ticket = tool_registry.resolve("get_ticket", {"ticket_id": "DEMO-142"})
        self.assertEqual(ticket, TICKETS["DEMO-142"])

        build = tool_registry.resolve("get_build_status", {"build_id": "BUILD-42"})
        self.assertEqual(build, BUILDS["BUILD-42"])

        pass