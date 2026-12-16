
import unittest
from unittest.mock import MagicMock

from src.tools.tools_registry import InvalidTool, InvalidToolArguments, ToolConflict, ToolDefinition, ToolExecutionError, ToolsRegistry
from src.tools.build_tools import BuildTools, BUILDS, GetBuildStatusArguments
from src.tools.ticket_tools import GetTicketArguments, TicketTools, TICKETS


class TestToolRegistry(unittest.TestCase):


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

        save_def = tool_registry.definitions
        save_tool = tool_registry.definitions['get_ticket']

        def test():
            pass

        with self.assertRaisesRegex(ToolConflict, "The definition is already registered"):
            tool_registry.register(ToolDefinition(
                name="get_ticket",
                definition={"name": "get_ticket"},
                function=test,
                args_type=GetTicketArguments,
            ))

        self.assertEqual(len(tool_registry.definitions), 1)
        self.assertIs(save_def, tool_registry.definitions)
        self.assertIs(save_tool, tool_registry.definitions['get_ticket'])

        pass

    def test_unknown_tool_refused(self):
        tool_registry: ToolsRegistry = ToolsRegistry()

        with self.assertRaisesRegex(InvalidTool, "The definition is not registered"):
            tool_registry.get("get_ticket")

        with self.assertRaisesRegex(InvalidTool, "The definition is not registered"):
            tool_registry.resolve("get_ticket", {"ticket_id": "DEMO-142"})

        self.assertEqual(len(tool_registry.definitions), 0)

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

    def test_valid_arguments_execute_handler(self):
        tool_registry: ToolsRegistry = ToolsRegistry()
        tool_registry.register(TicketTools().get_ticket_definition())

        tool_registry.definitions['get_ticket'].function = MagicMock(return_value=TICKETS["DEMO-142"])

        ticket = tool_registry.resolve("get_ticket", {"ticket_id": "DEMO-142"})
        self.assertEqual(ticket, TICKETS["DEMO-142"])

        tool_registry.definitions['get_ticket'].function.assert_called_once_with(GetTicketArguments(ticket_id="DEMO-142"))

    def test_invalid_argument_type_refused(self):
        tool_registry: ToolsRegistry = ToolsRegistry()
        tool_registry.register(TicketTools().get_ticket_definition())

        tool_registry.definitions['get_ticket'].function = MagicMock(return_value=TICKETS["DEMO-142"])

        with self.assertRaisesRegex(InvalidToolArguments, "1 validation error for GetTicketArguments"):
            tool_registry.resolve("get_ticket", {"ticket_id": 142})

        tool_registry.definitions['get_ticket'].function.assert_not_called()

    def test_missing_required_argument_refused(self):
        tool_registry: ToolsRegistry = ToolsRegistry()
        tool_registry.register(TicketTools().get_ticket_definition())

        tool_registry.definitions['get_ticket'].function = MagicMock(return_value=TICKETS["DEMO-142"])

        with self.assertRaisesRegex(InvalidToolArguments, "1 validation error for GetTicketArguments"):
           tool_registry.resolve("get_ticket", {})

        tool_registry.definitions['get_ticket'].function.assert_not_called()

    def test_extra_argument_refused(self):
        tool_registry: ToolsRegistry = ToolsRegistry()
        tool_registry.register(TicketTools().get_ticket_definition())

        tool_registry.definitions['get_ticket'].function = MagicMock(return_value=TICKETS["DEMO-142"])

        with self.assertRaisesRegex(InvalidToolArguments, "1 validation error for GetTicketArguments"):
            tool_registry.resolve("get_ticket", {"ticket_id": "DEMO-142", "build_id": "test"})

        tool_registry.definitions['get_ticket'].function.assert_not_called()

    def test_empty_argument_refused(self):
        tool_registry: ToolsRegistry = ToolsRegistry()
        tool_registry.register(TicketTools().get_ticket_definition())

        tool_registry.definitions['get_ticket'].function = MagicMock(return_value=TICKETS["DEMO-142"])

        with self.assertRaisesRegex(InvalidToolArguments, "1 validation error for GetTicketArguments"):
            tool_registry.resolve("get_ticket", {"ticket_id": ""})

        tool_registry.definitions['get_ticket'].function.assert_not_called()

    def test_second_tool_arguments_validated(self):
        tool_registry: ToolsRegistry = ToolsRegistry()
        tool_registry.register(BuildTools().get_build_status_definition())

        tool_registry.definitions['get_build_status'].function = MagicMock(return_value=BUILDS["BUILD-42"])

        ticket = tool_registry.resolve("get_build_status", {"build_id": "BUILD-42"})
        self.assertEqual(ticket, BUILDS["BUILD-42"])

        tool_registry.definitions['get_build_status'].function.assert_called_once_with(GetBuildStatusArguments(build_id="BUILD-42"))

    def test_second_tool_arguments_invalid(self):
        tool_registry: ToolsRegistry = ToolsRegistry()
        tool_registry.register(BuildTools().get_build_status_definition())

        tool_registry.definitions['get_build_status'].function = MagicMock(return_value=BUILDS["BUILD-42"])

        with self.assertRaisesRegex(InvalidToolArguments, "1 validation error for GetBuildStatusArguments"):
            tool_registry.resolve("get_build_status", {"build_id": 42})

        tool_registry.definitions['get_build_status'].function.assert_not_called()

    def test_handler_exception_is_execution_error(self):
        tool_registry: ToolsRegistry = ToolsRegistry()
        tool_registry.register(TicketTools().get_ticket_definition())

        print(tool_registry.definitions['get_ticket'].definition)

        tool_registry.definitions['get_ticket'].function = MagicMock(side_effect=Exception("Internal Error"))

        with self.assertRaisesRegex(ToolExecutionError, "Internal Error"):
            tool_registry.resolve("get_ticket", {"ticket_id": "DEMO-142"})

        tool_registry.definitions['get_ticket'].function.assert_called_once_with(GetTicketArguments(ticket_id="DEMO-142"))
