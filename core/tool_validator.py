"""Validação de definições e parâmetros de ferramentas externas."""

from dataclasses import dataclass
from typing import Any, Dict, Set

# NEXUS_EXTRACTED_CORE_MODULE


@dataclass
class ToolDefinition:
    """Definição de uma ferramenta externa"""
    name: str
    description: str
    parameters: Dict[str, Dict[str, Any]]  # {param_name: {type, required, description}}
    returns: Dict[str, Any]  # {type, description}
    requires_permission: bool = False
    permission_level: str = "read"  # read, write, admin
    timeout_seconds: int = 30
    cacheable: bool = True
    cache_ttl: int = 1800  # 30 minutes


class ToolValidator:
    """
    Valida execução de ferramentas respeitando P6.

    PERMITIDO:
    ✅ APIs externas seguras (weather, search, data APIs)
    ✅ Funções puras (math, string manipulation)
    ✅ Leitura de dados públicos

    PROIBIDO (P6):
    ❌ Execução de código arbitrário (eval, exec)
    ❌ Acesso a filesystem sem permissão
    ❌ Modificação de sistema operacional
    ❌ Execução de comandos shell arbitrários
    """

    # Resolve built-in schema names to real classes; unknown names retain the
    # legacy exact-class-name contract below.
    _PARAMETER_TYPE_CLASSES = {
        "bool": bool,
        "bytearray": bytearray,
        "bytes": bytes,
        "complex": complex,
        "dict": dict,
        "float": float,
        "frozenset": frozenset,
        "int": int,
        "list": list,
        "NoneType": type(None),
        "range": range,
        "set": set,
        "str": str,
        "tuple": tuple,
    }

    @classmethod
    def _matches_parameter_type(cls, expected_type: Any, value: Any) -> bool:
        actual_type = type(value)
        expected_class = (
            cls._PARAMETER_TYPE_CLASSES.get(expected_type)
            if isinstance(expected_type, str)
            else None
        )
        if expected_class is None:
            return expected_type == actual_type.__name__
        # bool subclasses int in Python, but is not a valid integer parameter.
        if expected_type == "int" and actual_type is bool:
            return False
        return issubclass(actual_type, expected_class)

    def __init__(self, constitutional_log):
        self.log = constitutional_log
        self._permission_required: Set[str] = set()
        # Forbidden patterns - using word boundaries to avoid false positives
        self.forbidden_words = {
            "eval", "exec", "compile", "__import__",
            "system", "popen", "subprocess", "shell"
        }

        # Forbidden commands (with space boundaries)
        self.forbidden_commands = {
            " rm ", " delete ", " drop ", " truncate "
        }

        # Permission levels
        self.permission_hierarchy = {
            "read": 1,
            "write": 2,
            "admin": 3
        }

    def _contains_forbidden(self, text: str) -> bool:
        """Check if text contains forbidden patterns"""
        text_lower = text.lower()

        # Check forbidden words
        for word in self.forbidden_words:
            if word in text_lower:
                return True

        # Check forbidden commands (with spaces)
        text_with_spaces = f" {text_lower} "
        for cmd in self.forbidden_commands:
            if cmd in text_with_spaces:
                return True

        return False

    def validate_timeout_seconds(self, tool: ToolDefinition) -> bool:
        """Validar que o orçamento declarado é um inteiro entre 1 e 60 s."""
        timeout = tool.timeout_seconds
        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, int)
            or not 1 <= timeout <= 60
        ):
            self.log.log_event("TOOL_VALIDATION_FAILED", {
                "tool": tool.name,
                "reason": "timeout_seconds must be an integer from 1 to 60",
                "timeout_type": type(timeout).__name__,
            })
            return False
        return True

    def validate_tool_definition(self, tool: ToolDefinition) -> bool:
        """Validar que definição de ferramenta é segura"""

        # 1. Verificar nome não contém padrões proibidos
        if self._contains_forbidden(tool.name):
            self.log.log_event("TOOL_VALIDATION_FAILED", {
                "tool": tool.name,
                "reason": "Forbidden pattern in name",
                "principle": "P6"
            })
            return False
        # 2. Verificar descrição não contém instruções maliciosas
        if self._contains_forbidden(tool.description):
            self.log.log_event("TOOL_VALIDATION_FAILED", {
                "tool": tool.name,
                "reason": "Forbidden pattern in description",
                "principle": "P6"
            })
            return False
        if not self.validate_timeout_seconds(tool):
            return False
        # Resolve through the legacy facade at call time so callers that patch
        # core.constitutional_brain._validate_permission_policy keep working.
        from core.constitutional_brain import _validate_permission_policy

        policy_valid, requires_permission = _validate_permission_policy(self.log, tool, self._permission_required, tool.name)
        if not policy_valid or (tool.name in self._permission_required and not requires_permission):
            return False

        return True

    def validate_parameters(self, tool: ToolDefinition, params: Dict[str, Any]) -> bool:
        """Validar parâmetros de execução"""

        if not isinstance(params, dict):
            self.log.log_event("TOOL_PARAM_TYPE_MISMATCH", {
                "tool": tool.name,
                "parameter": "params",
                "expected": "dict",
                "actual": type(params).__name__,
            })
            return False
        # 1. Verificar parâmetros obrigatórios
        for param_name, param_def in tool.parameters.items():
            if param_def.get("required", False) and param_name not in params:
                self.log.log_event("TOOL_PARAM_MISSING", {
                    "tool": tool.name,
                    "parameter": param_name
                })
                return False

        # 2. Verificar tipos
        for param_name, param_value in params.items():
            if param_name not in tool.parameters:
                continue

            expected_type = tool.parameters[param_name].get("type", "any")

            if expected_type != "any" and expected_type != "object":
                actual_type = type(param_value).__name__
                if not self._matches_parameter_type(expected_type, param_value):
                    self.log.log_event("TOOL_PARAM_TYPE_MISMATCH", {
                        "tool": tool.name,
                        "parameter": param_name,
                        "expected": expected_type,
                        "actual": actual_type
                    })
                    return False

        # 3. Verificar strings não contêm padrões proibidos
        for param_value in params.values():
            if isinstance(param_value, str):
                if self._contains_forbidden(param_value):
                    self.log.log_event("TOOL_PARAM_FORBIDDEN", {
                        "tool": tool.name,
                        "reason": "Forbidden pattern in parameter"
                    })
                    return False

        return True
