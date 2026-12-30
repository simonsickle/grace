"""A callable parameterized directly by a prompt and two schemas."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .declaration import Declaration
from .engine import _DEFAULT_POLICY, Function
from .policy import Policy
from .portable import Document
from .providers import Provider
from .store import DEFAULT_DB


class Prompt(Function[Document, Any]):
    """Use named parameters or the equivalent single JSON object."""

    def __call__(self, /, *args: Document, **kwargs: Any) -> Any:
        if len(args) > 1 or (args and kwargs):
            raise TypeError("supply either one parameter object or named parameters")
        return super().__call__(args[0] if args else kwargs)


def prompt(
    instructions: str,
    *,
    name: str,
    inputs: Document,
    output: Any,
    db: str | Path = DEFAULT_DB,
    provider: Provider | None = None,
    match: tuple[str, ...] = (),
    policy: Policy = _DEFAULT_POLICY,
    revision: str = "",
    retries: int = 1,
    audit_every: int = 0,
) -> Prompt:
    """Declare a prompt-first function. A bare dict input allows evolving row layouts."""
    return Prompt(
        Declaration.create(instructions, name, inputs, output),
        db=db,
        provider=provider,
        match=match,
        policy=policy,
        revision=revision,
        retries=retries,
        audit_every=audit_every,
    )
