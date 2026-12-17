"""Load pinned upstream Retail/PaperSearch tools into an isolated local SDK Session."""

import asyncio
import functools
import inspect
import json
import os
import sys
import types
from pathlib import Path

from atsuite.tracing.core import json_value


def source_imports(directory: Path) -> None:
    """Use experiment-local dependencies and official domain code without voice-runner imports."""
    sys.path[:0] = [str(directory / "deps"), str(directory / "sources/paper-search-mcp")]
    os.environ["TAU2_DATA_DIR"] = str(directory / "sources/tau2-bench/data")
    os.environ["PAPER_SEARCH_MCP_SEARCH_CACHE_ENABLED"] = "false"
    package = types.ModuleType("tau2")
    package.__path__ = [str(directory / "sources/tau2-bench/src/tau2")]
    sys.modules["tau2"] = package


class RetailState:
    """Expose the complete domain database to the existing JSON state observer."""

    def __init__(self, toolkit):
        self._toolkit = toolkit
        self.db = toolkit.db.model_dump(mode="json")

    def refresh(self) -> None:
        """Keep the observed state equal to the database used by the official tools."""
        self.db = self._toolkit.db.model_dump(mode="json")


def register_tools(directory: Path, workload: str) -> tuple[list[dict], dict, object]:
    """Wrap upstream functions without replacing their business implementation."""
    from atsuite_sdk.abstract import registry
    from atsuite_sdk.state import register_state_object

    source_imports(directory)
    state = None
    if workload == "Retail":
        from tau2.domains.retail.data_model import RetailDB
        from tau2.domains.retail.tools import RetailTools

        path = directory / "sources/tau2-bench/data/tau2/domains/retail/db.json"
        toolkit = RetailTools(RetailDB.load(str(path)))
        state = register_state_object("retail_database", RetailState(toolkit), session_scoped=True)
        functions = toolkit.tools
        schemas = {name: tool.openai_schema["function"] for name, tool in toolkit.get_tools().items()}
        access = {
            name: "rw" if getattr(function, "__mutates_state__", False) else "r"
            for name, function in functions.items()
        }
        access["calculate"] = access["transfer_to_human_agents"] = "stateless"
    elif workload == "PaperSearch":
        import paper_search_mcp.server as server

        names = [
            "search_arxiv", "search_pubmed", "search_biorxiv", "search_medrxiv",
            "search_google_scholar", "search_semantic", "search_crossref",
            "download_arxiv", "read_arxiv_paper", "download_biorxiv", "read_biorxiv_paper",
            "download_medrxiv", "read_medrxiv_paper", "download_pubmed", "read_pubmed_paper",
        ]
        functions = {name: getattr(server, name) for name in names}
        schemas = {}
        access = {name: "stateless" if name.startswith("search_") else "rw" for name in names}
    else:
        raise ValueError("Unknown pilot workload")

    def wrap(function):
        @functools.wraps(function)
        def invoke(**arguments):
            if "save_path" in inspect.signature(function).parameters:
                from atsuite_sdk.state import session_path

                root = Path(session_path("downloads")).resolve()
                requested = Path(arguments.get("save_path", "downloads")).resolve()
                if not requested.is_relative_to(root):
                    raise ValueError("Downloads must stay in this request's downloads directory")
                arguments["save_path"] = str(requested)
            try:
                result = function(**arguments)
                if inspect.isawaitable(result):
                    result = asyncio.run(result)
                return json_value(result)
            finally:
                if state is not None:
                    state.refresh()

        return invoke

    definitions = []
    for name, function in functions.items():
        tool = registry.tool(name, access=access[name])(wrap(function))
        schema = schemas.get(name) or {
            "name": name, "description": tool.docstring, "parameters": tool.parameters_schema,
        }
        schema = json.loads(json.dumps(schema))
        schema["parameters"].get("properties", {}).pop("uid", None)
        if "required" in schema["parameters"]:
            schema["parameters"]["required"] = [n for n in schema["parameters"]["required"] if n != "uid"]
        definitions.append(schema)
    return definitions, access, state
