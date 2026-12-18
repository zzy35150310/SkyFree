"""4096-entry action codebook (opcode 4 bits, target 4 bits, param 4 bits).

code = (opcode << 8) | (target << 4) | param  -> 0..4095
A code can be rendered as 1-3 short tokens (opcode, target, param) so the
planner pays almost no tokens per action.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Iterable

CODEBOOK_SIZE = 4096
BITS_PER_FIELD = 4
FIELD_MASK = 0xF


class Opcode(IntEnum):
    NOOP = 0
    MOVE = 1
    CLICK = 2
    DOUBLE_CLICK = 3
    RIGHT_CLICK = 4
    SCROLL = 5
    TYPE = 6
    KEY = 7
    DRAG = 8
    WAIT = 9
    CONFIRM = 10
    CANCEL = 11
    FOCUS = 12
    SELECT = 13
    PASTE = 14
    DONE = 15


class Target(IntEnum):
    SELF = 0          # current cursor / focused control
    SCREEN_CENTER = 1
    FOCUSED_WINDOW = 2
    LAST_REGION = 3
    # 4..15 map to region slots 0..11 (see TARGET_REGION_BASE)


TARGET_REGION_BASE = 4
MAX_REGION_SLOTS = 12


@dataclass(frozen=True, slots=True)
class ActionCode:
    opcode: Opcode
    target: int
    param: int

    @property
    def code(self) -> int:
        return encode(self.opcode, self.target, self.param)

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "opcode": self.opcode.name.lower(),
            "target": self.target,
            "param": self.param,
        }

    def tokens(self) -> list[str]:
        """Compact 1-3 token representation for LLM prompts/outputs."""
        out = [self.opcode.name.lower()]
        if self.target:
            out.append(f"t{self.target}")
        if self.param:
            out.append(f"p{self.param}")
        return out


def encode(opcode: Opcode | int | str, target: int = 0, param: int = 0) -> int:
    op = _coerce_opcode(opcode)
    _check_field("target", target)
    _check_field("param", param)
    return (int(op) << 8) | (target << 4) | param


def decode(code: int) -> ActionCode:
    if not isinstance(code, int) or isinstance(code, bool):
        raise TypeError("code must be int")
    if not 0 <= code < CODEBOOK_SIZE:
        raise ValueError(f"code out of range 0..{CODEBOOK_SIZE - 1}: {code}")
    opcode = Opcode((code >> 8) & FIELD_MASK)
    target = (code >> 4) & FIELD_MASK
    param = code & FIELD_MASK
    return ActionCode(opcode=opcode, target=target, param=param)


def decode_tokens(tokens: Iterable[str]) -> ActionCode:
    """Decode tokens produced by ActionCode.tokens()."""
    parts = list(tokens)
    if not parts:
        raise ValueError("empty action tokens")
    try:
        opcode = Opcode[parts[0].upper()]
    except KeyError as exc:
        raise ValueError(f"unknown opcode token: {parts[0]!r}") from exc
    target = 0
    param = 0
    for part in parts[1:]:
        if part.startswith("t"):
            target = int(part[1:])
        elif part.startswith("p"):
            param = int(part[1:])
        else:
            raise ValueError(f"unknown action token: {part!r}")
    _check_field("target", target)
    _check_field("param", param)
    return ActionCode(opcode=opcode, target=target, param=param)


def codebook_table() -> list[dict]:
    """Full 4096-entry table (for prompt tooling / inspection)."""
    return [decode(i).to_dict() for i in range(CODEBOOK_SIZE)]


def _coerce_opcode(opcode: Opcode | int | str) -> Opcode:
    if isinstance(opcode, Opcode):
        return opcode
    if isinstance(opcode, str):
        try:
            return Opcode[opcode.upper()]
        except KeyError as exc:
            raise ValueError(f"unknown opcode: {opcode!r}") from exc
    return Opcode(opcode)


def _check_field(name: str, value: int) -> None:
    if not isinstance(value, int) or isinstance(value, bool):
        raise TypeError(f"{name} must be int")
    if not 0 <= value <= FIELD_MASK:
        raise ValueError(f"{name} out of range 0..{FIELD_MASK}: {value}")
