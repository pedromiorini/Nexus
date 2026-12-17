"""Nomes de exceção seguros para diagnósticos sem mensagens arbitrárias."""


_SAFE_EXCEPTION_TYPES = (
    TimeoutError,
    ConnectionError,
    PermissionError,
    FileNotFoundError,
    OSError,
    RuntimeError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    AttributeError,
    AssertionError,
    ModuleNotFoundError,
    ImportError,
    LookupError,
    ArithmeticError,
)


def safe_exception_type_name(exception: Exception) -> str:
    """Return a fixed built-in label, never a dynamic exception class or message."""
    for exception_type in _SAFE_EXCEPTION_TYPES:
        if isinstance(exception, exception_type):
            return exception_type.__name__
    return "Exception"
