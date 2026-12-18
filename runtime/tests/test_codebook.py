import json
from pathlib import Path

from packages.protocol.codebook import (
    CODEBOOK_SIZE,
    ActionCode,
    Opcode,
    codebook_table,
    decode,
    decode_tokens,
    encode,
)
from packages.protocol.models import Action, Confirm, Event, Observation, Region

SCHEMA_DIR = Path(__file__).resolve().parents[2] / "packages" / "protocol"


def test_codebook_roundtrip_all_4096():
    for code in range(CODEBOOK_SIZE):
        action = decode(code)
        assert action.code == code
        assert encode(action.opcode, action.target, action.param) == code
        assert decode_tokens(action.tokens()) == action


def test_codebook_fields_and_errors():
    code = encode(Opcode.CLICK, 4, 3)
    assert code == (2 << 8) | (4 << 4) | 3
    a = decode(code)
    assert a.opcode is Opcode.CLICK and a.target == 4 and a.param == 3
    assert a.to_dict()["opcode"] == "click"
    assert encode("move", 0, 0) == encode(Opcode.MOVE, 0, 0)
    for bad in (-1, 4096):
        try:
            decode(bad)
        except ValueError:
            pass
        else:
            raise AssertionError("expected range error")
    try:
        encode(Opcode.MOVE, 16, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("expected field range error")
    try:
        decode_tokens(["nope"])
    except ValueError:
        pass
    else:
        raise AssertionError("expected unknown token error")


def test_codebook_table_has_4096_entries():
    table = codebook_table()
    assert len(table) == CODEBOOK_SIZE
    assert table[0]["opcode"] == "noop"


def test_schema_files_valid_and_have_required_fields():
    expected = {
        "observation.schema.json": {"frame_id", "timestamp_ms", "width", "height", "regions"},
        "action.schema.json": {"action_id", "code"},
        "event.schema.json": {"event_id", "run_id", "epoch", "type", "timestamp_ms", "payload"},
        "confirm.schema.json": {"confirm_id", "run_id", "action_code", "reason", "risk"},
        "region.schema.json": {"x", "y", "w", "h"},
    }
    for name, required in expected.items():
        schema = json.loads((SCHEMA_DIR / name).read_text())
        assert schema["$schema"].startswith("https://json-schema.org/")
        assert required <= set(schema["properties"])
        assert required <= set(schema["required"])


def test_pydantic_models_validate():
    region = Region(id="r1", x=1, y=2, w=10, h=5)
    obs = Observation(
        frame_id=1,
        timestamp_ms=12.5,
        width=160,
        height=90,
        regions=[region],
    )
    assert obs.regions[0].bbox == (1, 2, 10, 5)
    action = Action(action_id="a1", code=encode(Opcode.CLICK, 4, 0))
    assert action.code == 576
    event = Event(
        event_id="e1",
        run_id="r",
        epoch=1,
        type="run_started",
        timestamp_ms=1.0,
        payload={},
    )
    assert event.type == "run_started"
    confirm = Confirm(
        confirm_id="c1",
        run_id="r",
        action_code=action.code,
        reason="send message",
        risk="high",
    )
    assert confirm.status == "pending"
    try:
        Region(x=-1, y=0, w=1, h=1)
    except Exception:
        pass
    else:
        raise AssertionError("negative region should fail validation")
