class GraceError(Exception):
    """A safe, public diagnostic. Messages must exclude payloads and secrets."""


class AuditError(GraceError):
    """The optional teacher comparison could not confirm a local result."""


class InputError(GraceError):
    """The request violates the declared parameter contract."""


class OfflineMiss(GraceError):
    """No safe local result and no teacher configured."""


class TeacherError(GraceError):
    """Provider failed, rejected the input, or returned an invalid answer."""


class EvidenceError(GraceError):
    """The proposed evidence cannot be used in this role."""
