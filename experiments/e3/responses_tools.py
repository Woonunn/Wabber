"""Translate declared Responses tool namespaces for providers with flat function catalogs."""

import re


class FlatTools:
    """Use a bijection; never repair generated tool names or tool arguments."""

    def __init__(self, payload: dict):
        self.names = {}
        tools, seen = [], set()
        for tool in payload.get("tools", []):
            namespace = tool.get("name") if tool.get("type") == "namespace" else None
            children = tool["tools"] if namespace else [tool]
            for child in children:
                if namespace and child.get("type") != "function":
                    raise ValueError("Only function tools can be flattened")
                if child.get("type") != "function":
                    tools.append(child)
                    continue
                name = child["name"]
                flat = f"{namespace}__{name}" if namespace else name
                if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", flat) or flat in seen:
                    raise ValueError("Invalid or colliding flat function name")
                seen.add(flat)
                self.names[flat] = (namespace, name)
                if namespace and tool.get("description"):
                    child = {**child, "description": tool["description"] + "\n\n" + child.get("description", "")}
                tools.append({**child, "name": flat})
        payload["tools"] = tools
        reverse = {value: key for key, value in self.names.items()}

        def flatten(call):
            namespace = call.get("namespace")
            if namespace == "functions":
                namespace = None
            key = (namespace, call["name"])
            if key not in reverse:
                raise ValueError("Tool reference absent from declared catalog")
            call["name"] = reverse[key]
            call.pop("namespace", None)

        if isinstance(payload.get("input"), list):
            for item in payload["input"]:
                if item.get("type") == "function_call":
                    flatten(item)
        choice = payload.get("tool_choice")
        if isinstance(choice, dict):
            if choice.get("type") == "function":
                flatten(choice)
            elif choice.get("type") == "allowed_tools":
                for tool in choice["tools"]:
                    if tool.get("type") == "function":
                        flatten(tool)

    def restore(self, event):
        """Restore item events and completed outputs, leaving unknown names visibly invalid."""
        if isinstance(event, list):
            for item in event:
                self.restore(item)
        elif isinstance(event, dict):
            if (event.get("type") == "function_call" and event.get("name") in self.names
                    and event.get("namespace") in (None, "functions")):
                namespace, name = self.names[event["name"]]
                event["name"] = name
                event.pop("namespace", None)
                if namespace:
                    event["namespace"] = namespace
            for value in event.values():
                if isinstance(value, (dict, list)):
                    self.restore(value)
