import pytest

from runtime.cursor import (
    ActionRequest,
    CursorConflictError,
    CursorManager,
    RateLimiter,
    VirtualCursor,
    bbox_overlap,
)


def make_manager():
    m = CursorManager()
    m.add_cursor(VirtualCursor("c1", position=(0, 0), backend="cg"))
    m.add_cursor(VirtualCursor("c2", position=(100, 100), backend="cg"))
    return m


def test_bbox_overlap():
    assert bbox_overlap((0, 0, 10, 10), (5, 5, 10, 10))
    assert not bbox_overlap((0, 0, 10, 10), (10, 0, 10, 10))


def test_claim_conflicts_bbox_and_same_window():
    m = make_manager()
    m.claim("c1", "r1", (0, 0, 50, 50), window_id="w1")
    with pytest.raises(CursorConflictError) as ei:
        m.claim("c2", "r2", (25, 25, 50, 50))
    assert ei.value.conflicts[0].kind == "bbox_overlap"

    with pytest.raises(CursorConflictError) as ei:
        m.claim("c2", "r3", (500, 500, 10, 10), window_id="w1")
    assert ei.value.conflicts[0].kind == "same_window"

    # Non-overlapping, different window is fine.
    m.claim("c2", "r4", (500, 500, 10, 10), window_id="w2")
    assert len(m.claims()) == 2
    m.release("r1")
    assert len(m.claims()) == 1


def test_ax_parallel_and_cg_serialized():
    m = make_manager()
    ax1 = ActionRequest("a1", cursor_id="c1", bbox=(0, 0, 10, 10), backend="ax", duration_s=0.2)
    ax2 = ActionRequest("a2", cursor_id="c2", bbox=(100, 100, 10, 10), backend="ax", duration_s=0.2)
    plan = m.plan([ax1, ax2])
    assert plan.total_duration_s == pytest.approx(0.2)
    assert {e.action.action_id for e in plan.entries} == {"a1", "a2"}
    assert all(e.start_s == 0 for e in plan.entries)
    assert {lane.kind for lane in plan.lanes} == {"ax"}

    cg1 = ActionRequest("b1", cursor_id="c1", bbox=(0, 0, 10, 10), backend="cg", duration_s=0.2)
    cg2 = ActionRequest("b2", cursor_id="c2", bbox=(100, 100, 10, 10), backend="cg", duration_s=0.2)
    plan = m.plan([cg1, cg2])
    entries = {e.action.action_id: e for e in plan.entries}
    assert entries["b1"].start_s == 0
    assert entries["b2"].start_s >= entries["b1"].end_s - 1e-9
    assert plan.total_duration_s == pytest.approx(0.4)
    cg_lane = next(lane for lane in plan.lanes if lane.lane_id == "cg-global")
    assert len(cg_lane.entries) == 2


def test_same_window_and_overlap_serialize_ax():
    m = make_manager()
    w1 = ActionRequest("a1", cursor_id="c1", bbox=(0, 0, 10, 10), window_id="w", backend="ax", duration_s=0.3)
    w2 = ActionRequest("a2", cursor_id="c2", bbox=(500, 500, 10, 10), window_id="w", backend="ax", duration_s=0.3)
    plan = m.plan([w1, w2])
    assert len(plan.conflicts) == 1 and plan.conflicts[0].kind == "same_window"
    entries = {e.action.action_id: e for e in plan.entries}
    assert entries["a2"].start_s >= entries["a1"].end_s - 1e-9

    o1 = ActionRequest("o1", cursor_id="c1", bbox=(0, 0, 20, 20), backend="ax", duration_s=0.2)
    o2 = ActionRequest("o2", cursor_id="c2", bbox=(10, 10, 20, 20), backend="ax", duration_s=0.2)
    plan = m.plan([o1, o2])
    assert any(c.kind == "bbox_overlap" for c in plan.conflicts)
    entries = {e.action.action_id: e for e in plan.entries}
    assert entries["o2"].start_s >= entries["o1"].end_s - 1e-9


def test_user_takeover_pauses_all():
    m = make_manager()
    req = [ActionRequest("a1", cursor_id="c1", bbox=(0, 0, 10, 10), backend="cg")]
    m.set_user_takeover(True)
    plan = m.plan(req)
    assert plan.paused and plan.entries == () and plan.lanes == ()
    m.resume()
    plan = m.plan(req)
    assert not plan.paused and len(plan.entries) == 1


def test_rate_limiter_and_schedule_spacing():
    lim = RateLimiter(rate=2.0, burst=1)
    assert lim.next_slot(0.0) == 0.0
    assert lim.next_slot(0.0) == pytest.approx(0.5)
    assert lim.next_slot(0.0) == pytest.approx(1.0)

    m = CursorManager()
    m.add_cursor(VirtualCursor("c1", max_actions_per_second=2.0, burst=1))
    reqs = [
        ActionRequest(f"a{i}", cursor_id="c1", bbox=(i * 100, 0, 10, 10), backend="ax", duration_s=0.05)
        for i in range(3)
    ]
    plan1 = m.plan(reqs)
    starts = [e.start_s for e in sorted(plan1.entries, key=lambda e: e.start_s)]
    assert starts[0] == pytest.approx(0.0)
    assert starts[1] - starts[0] >= 0.49
    assert starts[2] - starts[1] >= 0.49
    # Planning is repeatable (limiter state restored).
    plan2 = m.plan(reqs)
    assert [e.start_s for e in plan2.entries] == [e.start_s for e in plan1.entries]
