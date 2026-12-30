"""Learn local, guarded programs from pure functions described in prose."""

from .engine import Function, Trace, compile
from .errors import AuditError, EvidenceError, GraceError, InputError, OfflineMiss, TeacherError
from .learn import Limits
from .policy import Policy
from .prompt import Prompt, prompt
from .providers import Contract, Fixture, OpenAICompatible, Provider
from .training import Event

__all__ = [
    "AuditError",
    "Contract",
    "Event",
    "EvidenceError",
    "Fixture",
    "Function",
    "GraceError",
    "InputError",
    "Limits",
    "OfflineMiss",
    "OpenAICompatible",
    "Policy",
    "Prompt",
    "Provider",
    "TeacherError",
    "Trace",
    "compile",
    "prompt",
]
