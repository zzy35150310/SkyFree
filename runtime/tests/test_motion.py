import random

from runtime.motion import fitts_duration, plan_motion, total_length


def test_fitts_duration_monotonic_and_clamped():
    d1 = fitts_duration(100, 40)
    d2 = fitts_duration(800, 40)
    assert d2 > d1
    assert d1 >= 0.08
    assert fitts_duration(100000, 1) <= 1.5
    assert fitts_duration(0, 40) == 0.08


def test_plan_motion_endpoints_and_sampling():
    rng = random.Random(7)
    plan = plan_motion((10, 10), (300, 200), target_width=40, hz=90, jitter=0.5, rng=rng)
    pts = plan.points
    assert len(pts) == round(plan.duration_s * 90) + 1
    assert (pts[0].x, pts[0].y) == (10, 10)
    assert (pts[-1].x, pts[-1].y) == (300, 200)
    assert pts[0].t == 0
    assert abs(pts[-1].t - plan.duration_s) < 1e-9
    assert all(pts[i].t < pts[i + 1].t for i in range(len(pts) - 1))
    # Non-trivial curved path with jitter
    assert total_length(pts) >= plan.distance


def test_plan_motion_seeded_deterministic_and_bounds():
    p1 = plan_motion((0, 0), (100, 0), hz=60, jitter=1.0, rng=random.Random(3))
    p2 = plan_motion((0, 0), (100, 0), hz=60, jitter=1.0, rng=random.Random(3))
    assert p1.points == p2.points
    bounded = plan_motion((0, 0), (100, 0), hz=120, jitter=5.0, bounds=(0, 0, 100, 0), rng=random.Random(1))
    assert all(p.y == 0 and 0 <= p.x <= 100 for p in bounded.points)


def test_plan_motion_rejects_bad_hz():
    for hz in (59, 121):
        try:
            plan_motion((0, 0), (10, 10), hz=hz)
        except ValueError:
            pass
        else:
            raise AssertionError(f"hz={hz} should be rejected")


def test_motion_hz_60_to_120_supported():
    for hz in (60, 90, 120):
        plan = plan_motion((0, 0), (200, 100), hz=hz, rng=random.Random(0))
        assert plan.hz == hz
        assert len(plan.points) >= 2
