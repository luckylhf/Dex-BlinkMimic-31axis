from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from blinkmimic.mirror import Mirror, mirror_windows


@pytest.fixture
def windows():
    # One asymmetric waist yaw joint, with two transitions per window.
    robot = SimpleNamespace(joint_names=("waist_yaw_joint",), mirror_joints=(("waist_yaw_joint", -1.0),))
    mirror = Mirror(robot, {"joint_offset": slice(0, 1), "com": slice(1, 4)}, "cpu")
    state = torch.zeros(2, 2, 15)
    state[..., 3] = 1.0  # identity quaternion
    state[0, ..., 13] = 0.2
    state[1, ..., 13] = 0.3
    w = {
        "s": state,
        "s1": state.clone(),
        "a": torch.full((2, 2, 1), 0.1),
        "a_prev": torch.full((2, 2, 1), 0.2),
        "xi": torch.zeros(2, 2, 4),
        "ep_step": torch.tensor([[3, 4], [7, 8]]),
        "mask": torch.tensor([[0.0, 0.0], [1.0, 0.0]]),
        "cut": torch.tensor([[True, False], [False, True]]),
    }
    target_spec = tuple(torch.tensor([v]) for v in (0.0, 0.25, -2.618, 3.229))
    bounds = (torch.tensor([-2.613]), torch.tensor([2.613]))
    diagnostics = {key: torch.zeros((), dtype=torch.long) for key in ("batches", "eligible", "mirrored", "replacement_batches")}
    return w, mirror, target_spec, bounds, diagnostics


@pytest.mark.parametrize("key", ("a", "a_prev"))
def test_mirror_filters_invalid_targets_and_preserves_selected_flags(windows, key):
    w, mirror, target_spec, bounds, diagnostics = windows
    # The reflected target with the reflected offset is -2.621 rad and violates the -2.618 limit.
    w[key][0, 1] = 10.464
    w["xi"][0, 1, 0] = 0.005

    out = mirror_windows(w, mirror, 1, bounds, diagnostics, target_spec=target_spec)

    torch.testing.assert_close(out["s"][0, :, 13], -w["s"][1, :, 13])
    for flag in ("cut", "mask", "ep_step"):
        torch.testing.assert_close(out[flag][0], w[flag][1])
    assert int(diagnostics["eligible"]) == 1
    assert int(diagnostics["mirrored"]) == 1


def test_mirror_checks_held_reset_pose_as_previous_target(windows):
    w, mirror, target_spec, _, diagnostics = windows
    w["ep_step"][:, 0] = 0
    w["a_prev"][:, 0] = 0.0
    w["s"][0, 0, 13] = 2.9

    out = mirror_windows(w, mirror, 1, diagnostics=diagnostics, target_spec=target_spec)

    torch.testing.assert_close(out["s"][0, :, 13], -w["s"][1, :, 13])
    torch.testing.assert_close(out["a_prev"][0, 0], torch.zeros(1))
    assert int(diagnostics["eligible"]) == 1


def test_no_valid_target_mirrors_keep_original_batch(windows):
    w, mirror, target_spec, bounds, diagnostics = windows
    w["a"][:, 1] = 11.0

    out = mirror_windows(w, mirror, 1, bounds, diagnostics, target_spec=target_spec)

    assert out.keys() == w.keys()
    for key in w:
        torch.testing.assert_close(out[key], w[key], rtol=0, atol=0)
    assert {key: int(value) for key, value in diagnostics.items()} == {
        "batches": 1, "eligible": 0, "mirrored": 0, "replacement_batches": 0,
    }


def test_legacy_state_filter_does_not_apply_target_filter(windows):
    w, mirror, _, bounds, diagnostics = windows
    w["a"][0, 1] = 11.0

    out = mirror_windows(w, mirror, 1, bounds, diagnostics)

    torch.testing.assert_close(out["a"][0], -w["a"][0])
    assert int(diagnostics["eligible"]) == 2
