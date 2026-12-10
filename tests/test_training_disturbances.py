import pytest

torch = pytest.importorskip("torch")

from blinkmimic.control import JointTargetDelay, action_before_step, dynamics_progress


def test_range_curriculum_matches_the_50k_schedule():
    assert [dynamics_progress(it, 6000, 8000) for it in (5999, 6000, 6399, 6400, 10000, 14000, 20000)] == [
        0, 0, 0, 0.05, 0.5, 1, 1,
    ]
    assert [round(4 * dynamics_progress(it, 12000, 8000)) for it in (12000, 12800, 13200, 16000, 20000)] == [
        0, 0, 1, 2, 4,
    ]


def test_physics_step_delay_and_masked_reset_do_not_leak_old_commands():
    names = ("hip_pitch_l_joint", "ankle_pitch_l_joint", "waist_yaw_joint", "wrist_pitch_l_joint", "head_pitch_joint")
    delay = JointTargetDelay(2, names, 4, "cpu")
    reset_q = torch.tensor([[1., 2., 3., 4., 5.], [-1., -2., -3., -4., -5.]])
    delay.reset(torch.arange(2), reset_q)
    delay.lags[0] = torch.tensor([0, 1, 2, 4])
    target = reset_q + 10
    for i in range(5):
        out = delay.step(target)
        visible = torch.tensor([0, 1, 2, 4, 4]) <= i
        torch.testing.assert_close(out[0], torch.where(visible, target[0], reset_q[0]))
        torch.testing.assert_close(out[1], target[1])

    untouched = delay.history[0].clone()
    new_q = torch.zeros_like(reset_q)
    delay.reset_masked(torch.tensor([False, True]), new_q)
    torch.testing.assert_close(delay.history[0], untouched)
    torch.testing.assert_close(delay.history[1], torch.zeros_like(untouched))
    assert delay.lags[0].tolist() == [0, 1, 2, 4]


def test_model_uses_the_held_reset_target_without_changing_actor_history():
    prev = torch.tensor([[0., 0.], [0.2, 0.8]])
    reset_q = torch.tensor([[0.15, -0.15], [0.55, 0.45]])
    q0 = torch.zeros(2)
    alpha = torch.tensor([0.5, 0.25])
    offset = torch.tensor([0.05, 0.05])
    result = action_before_step(prev, reset_q, q0, alpha, offset, torch.tensor([0, 1]))
    torch.testing.assert_close(result, torch.tensor([[0.2, -0.8], [0.2, 0.8]]))
    torch.testing.assert_close(prev[0], torch.zeros(2))
