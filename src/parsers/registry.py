from typing import Any, Dict, Type
from src.parsers.base import BaseParser
from src.parsers.simple_system_independent import SimpleSystemIndependentParser

PARSER_REGISTRY: Dict[int, Dict[str, Any]] = {
    1: {
        "name": "simple_system_independent",
        "description": "LogDLR-style parser: lowercase + non-alphabetic removal",
        "parser_cls": SimpleSystemIndependentParser,
    },
}


def get_parser(parser_id: int) -> BaseParser:
    """
    Factory function to instantiate a BaseParser given a numeric CLI identifier.
    """
    if parser_id not in PARSER_REGISTRY:
        supported = ", ".join([f"{k} ({v['name']})" for k, v in PARSER_REGISTRY.items()])
        raise ValueError(
            f"Invalid parser ID '{parser_id}'. Supported parser IDs: {supported}"
        )

    info = PARSER_REGISTRY[parser_id]
    parser_cls: Type[BaseParser] = info["parser_cls"]
    return parser_cls()
