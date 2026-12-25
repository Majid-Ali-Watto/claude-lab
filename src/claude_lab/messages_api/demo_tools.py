"""Small tools for the demos and tests: a safe calculator, note search and a write tool."""

import ast
import operator
from collections.abc import Callable
from typing import Any

from pydantic import BaseModel, Field

from claude_lab.messages_api.tools import Tool

_OPS: dict[type[ast.AST], Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}


def safe_eval(expression: str) -> float:
    """Arithmetic only. Never eval() model-written text: parse it and allow a fixed set of nodes."""

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left, right = walk(node.left), walk(node.right)
            # Both are capped: nested powers such as ((9**99)**99)**99 would never finish.
            if isinstance(node.op, ast.Pow) and (right > 100 or abs(left) > 1_000_000):
                raise ValueError("power too large")
            return _OPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](walk(node.operand))
        raise ValueError("only numbers and + - * / ** are allowed")

    return walk(ast.parse(expression, mode="eval"))


class CalcInput(BaseModel):
    expression: str = Field(description="Arithmetic such as '(2 + 3) * 4'.")


class SearchInput(BaseModel):
    query: str = Field(description="A word to look for in the notes.")


class SaveInput(BaseModel):
    title: str
    body: str


def build_demo_tools(notes: dict[str, str] | None = None) -> list[Tool]:
    store = notes if notes is not None else {}

    def save(a: SaveInput) -> str:
        store[a.title] = a.body
        return "saved"

    return [
        Tool("calculator", "Evaluate an arithmetic expression.", CalcInput, lambda a: str(safe_eval(a.expression))),
        Tool(
            "search_notes",
            "Find notes whose text contains the query.",
            SearchInput,
            lambda a: [t for t, b in store.items() if a.query.lower() in (t + b).lower()],
        ),
        Tool(
            "save_note",
            "Save a note. Changes data, so it needs approval.",
            SaveInput,
            save,
            read_only=False,
        ),
    ]
