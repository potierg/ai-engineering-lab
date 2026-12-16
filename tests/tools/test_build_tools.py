import unittest

from src.tools.build_tools import BUILDS, Build, BuildTools, BuildNotFound, GetBuildStatusArguments

class TestBuildTools(unittest.TestCase):
    def test_fetch_build_142(self):
        build_tools = BuildTools()

        build: Build = build_tools.get_build_status(GetBuildStatusArguments(build_id="BUILD-42"))
        self.assertEqual(build, BUILDS.get("BUILD-42"))

    def test_fetch_build_143(self):
        build_tools = BuildTools()

        build: Build = build_tools.get_build_status(GetBuildStatusArguments(build_id="BUILD-43"))
        self.assertEqual(build, BUILDS.get("BUILD-43"))

    def test_fetch_build_999(self):
        build_tools = BuildTools()

        with self.assertRaisesRegex(BuildNotFound, "Build BUILD-999 introuvable"):
            build_tools.get_build_status(GetBuildStatusArguments(build_id="BUILD-999"))