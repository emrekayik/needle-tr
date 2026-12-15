"""Needle 3 Türkçe Araç (Tool) tanımları ve şema yardımcıları."""

from __future__ import annotations

from copy import deepcopy
import ast
import math
import operator
import inspect
import re
from typing import Any, Callable, Dict, List, Optional


def get_weather(city: str) -> Dict[str, Any]:
    """Get the current weather for a city."""
    return {"city": city, "temp_c": 27, "sky": "açık"}


def send_message(recipient: str, message: str) -> Dict[str, Any]:
    """Send a text message to a recipient."""
    return {"recipient": recipient, "message": message, "status": "iletildi"}


def set_alarm(time: str, label: str = "Alarm") -> Dict[str, Any]:
    """Set an alarm for a time."""
    return {"time": time, "label": label, "status": "kuruldu"}


_OPERATIONS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}


def _arithmetic(node):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        result = node.value
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _arithmetic(node.operand)
        result = -value if isinstance(node.op, ast.USub) else value
    elif isinstance(node, ast.BinOp) and type(node.op) in _OPERATIONS:
        left, right = _arithmetic(node.left), _arithmetic(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent too large")
        result = _OPERATIONS[type(node.op)](left, right)
    else:
        raise ValueError("Unsupported expression")
    if isinstance(result, complex) or not math.isfinite(result) or abs(result) > 1e100:
        raise ValueError("Out of range")
    return result


def calculate(expression: str) -> Dict[str, Any]:
    """Calculate a mathematical expression."""
    if len(expression) > 256:
        return {"expression": expression, "result": None}
    expression = re.sub(r"\s*(?:hesapla|hesaplayabilir misin|kaç eder)\s*[?.!]*$", "", expression.strip(), flags=re.IGNORECASE)
    try:
        result = _arithmetic(ast.parse(expression, mode="eval").body)
    except (ArithmeticError, SyntaxError, ValueError, RecursionError):
        result = None
    return {"expression": expression, "result": result}


ACTIVE_TOOLS: List[Callable[..., Any]] = [
    get_weather,
    send_message,
    set_alarm,
    calculate,
]


def tool(fn=None, *, name=None, description=None, triggers=None):
    """Expose a synchronous function to Needle without registering it globally."""
    def decorate(target):
        import needle

        if inspect.iscoroutinefunction(target):
            raise TypeError("Needle araçları senkron olmalıdır.")
        if any(p.kind == p.POSITIONAL_ONLY for p in inspect.signature(target).parameters.values()):
            raise TypeError("Araç parametreleri isimle çağrılabilmelidir.")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError("Araç adı boş olamaz.")
        if description is not None and (not isinstance(description, str) or not description.strip()):
            raise ValueError("Araç açıklaması boş olamaz.")
        if triggers is not None and (
            not isinstance(triggers, (list, tuple))
            or any(not isinstance(t, str) or not t.strip() for t in triggers)
        ):
            raise ValueError("triggers metinlerden oluşan bir liste olmalıdır.")
        needle.tool(target, triggers=triggers)
        if name is not None:
            target._needle_tool["name"] = name.strip()
        if description is not None:
            target._needle_tool["description"] = description.strip()
        return target

    return decorate if fn is None else decorate(fn)


def get_needle_tools_schema(tools: Optional[List[Callable[..., Any]]] = None) -> List[Dict[str, Any]]:
    """Needle 3 modelinin doğrudan kabul ettiği araç şemalarını üretir."""
    target_tools = tools if tools is not None else ACTIVE_TOOLS
    try:
        import needle
        return [
            deepcopy(getattr(fn, "_needle_tool", None)) or needle.build_schema(fn)
            for fn in target_tools
        ]
    except Exception:
        # needle yüklü değilse fallback şema oluşturucu
        type_map = {
            str: "string",
            int: "integer",
            float: "number",
            bool: "boolean",
        }
        schemas = []
        for fn in target_tools:
            sig = inspect.signature(fn)
            props: Dict[str, Any] = {}
            required: List[str] = []
            for name, param in sig.parameters.items():
                param_type = type_map.get(param.annotation, "string")
                props[name] = {"type": param_type}
                if param.default is inspect.Parameter.empty:
                    required.append(name)
            schemas.append({
                "name": fn.__name__,
                "description": (fn.__doc__ or "").strip(),
                "parameters": {
                    "type": "object",
                    "properties": props,
                    "required": required,
                },
            })
        return schemas


def get_tools_schema(
    tools: Optional[List[Callable[..., Any]]] = None,
    format: str = "needle",
) -> List[Dict[str, Any]]:
    """Tüm aktif araçların şemalarını üretir (Needle veya OpenAI formatında)."""
    needle_schemas = get_needle_tools_schema(tools)
    if format == "openai":
        return [
            {
                "type": "function",
                "function": {k: v for k, v in s.items() if k != "triggers"},
            }
            for s in needle_schemas
        ]
    return needle_schemas
