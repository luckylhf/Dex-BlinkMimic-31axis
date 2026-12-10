import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("mujoco")
pytest.importorskip("mjlab")

from blinkmimic.buffer import ReplayBuffer
from blinkmimic.dr import XiLayout
from blinkmimic.mdp import inv_dim
from blinkmimic.networks import Critic, RunningNorm, WorldModel
from blinkmimic.robot import get_robot


def test_scheduled_features_keep_their_physical_scale_after_running_statistics_freeze(monkeypatch):
    monkeypatch.setattr(RunningNorm, "no_sync", True)
    legacy = RunningNorm(3, max_count=2)
    fixed = RunningNorm(3, max_count=2, fixed_mask=torch.tensor([False, True, False]))
    nominal = torch.tensor([[1.0, 0.0, -3.0], [3.0, 0.0, 1.0]])
    legacy.update(nominal)
    fixed.update(nominal)
    changed = torch.tensor([[4.0, 0.5, 3.0], [5.0, 1.0, 5.0]])
    legacy.update(changed)
    fixed.update(changed)

    assert fixed.count.item() == 2
    torch.testing.assert_close(fixed.mean, legacy.mean)
    torch.testing.assert_close(fixed(changed)[:, [0, 2]], legacy(changed)[:, [0, 2]])
    torch.testing.assert_close(fixed(changed)[:, 1], changed[:, 1])
    torch.testing.assert_close(legacy(changed)[:, 1], torch.tensor([50.0, 100.0]))
    torch.testing.assert_close(fixed(nominal), legacy(nominal))
    assert fixed.state_dict().keys() == legacy.state_dict().keys()
    fixed.load_state_dict(legacy.state_dict(), strict=True)
    torch.testing.assert_close(fixed(changed)[:, 1], changed[:, 1])


def test_loong_replay_keeps_raw_context_and_both_models_bypass_the_scheduled_columns():
    robot = get_robot("dex", "v_fulltuning_Loong")
    layout = XiLayout(robot, "cpu")
    joint_count = robot.num_joints
    scheduled_fields = ("kp", "kd", "joint_friction", "mass_segment", "delay", "contact_softness")
    expected_mask = torch.zeros(layout.dim, dtype=torch.bool)
    for name in scheduled_fields:
        expected_mask[layout.slices[name]] = True
    torch.testing.assert_close(layout.fixed_normalization, expected_mask)

    nominal = layout.center.clone()
    for name, value in {"kp": 1.0, "kd": 1.0, "joint_friction": 0.3005, "mass_segment": 1.0,
                        "delay": 0.0, "contact_softness": robot.dr.contact_softness_range[0]}.items():
        nominal[layout.slices[name]] = value
    activated = nominal.clone()
    activated[layout.slices["kp"]] = 1.125
    activated[layout.slices["delay"]] = torch.tensor([0, 1, 2, 4])
    activated[layout.slices["contact_softness"]] += 0.0025

    buffer = ReplayBuffer(2, 2, "cpu", joint_count, layout.dim)
    transition = {field: torch.zeros_like(data[0]) for field, data in buffer.data.items()}
    for context in (nominal, activated):
        transition["xi"].copy_(context)
        buffer.add(transition)
    window = buffer.sample_windows(1, 2)
    torch.testing.assert_close(window["xi"], torch.stack((nominal, activated)).unsqueeze(0))
    context = layout.normalize(window["xi"][0])
    torch.testing.assert_close(context[0, expected_mask], torch.zeros_like(context[0, expected_mask]))
    torch.testing.assert_close(context[1, layout.slices["kp"]], torch.full((joint_count,), 0.5))
    torch.testing.assert_close(context[1, layout.slices["delay"]], torch.tensor([0.0, 0.25, 0.5, 1.0]))
    torch.testing.assert_close(context[1, layout.slices["contact_softness"]], torch.full((1,), 0.5))

    world = WorldModel(joint_count, layout.dim, use_prev_action=True, hidden=(8,), fixed_xi=layout.fixed_normalization)
    world_prefix = inv_dim(joint_count) + 2 * joint_count
    critic_prefix, goal_dim = 13, 5
    critic = Critic(critic_prefix + layout.dim + goal_dim, fixed_xi=layout.fixed_normalization, goal_dim=goal_dim)
    for normalizer, prefix, tail in ((world.in_norm, world_prefix, 0), (critic.norm, critic_prefix, goal_dim)):
        features = torch.cat((torch.ones(2, prefix), context, torch.ones(2, tail)), dim=-1)
        normalizer.update(features[:1])
        result = normalizer(features)
        torch.testing.assert_close(result[:, prefix:prefix + layout.dim][:, expected_mask], context[:, expected_mask])
        torch.testing.assert_close(result[:, :prefix], torch.zeros(2, prefix))
        torch.testing.assert_close(result[:, prefix + layout.dim:], torch.zeros(2, tail))

    baseline = XiLayout(get_robot("dex", "v_baseline_54k"), "cpu")
    assert not baseline.fixed_normalization.any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph capture requires a CUDA device")
def test_fixed_context_reads_updated_values_during_cuda_graph_replay(monkeypatch):
    monkeypatch.setattr(RunningNorm, "no_sync", True)
    norm = RunningNorm(2, max_count=1, fixed_mask=torch.tensor([False, True])).cuda()
    value = torch.zeros(1, 2, device="cuda")
    norm.update(value)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        norm.update(value)
        output = norm(value)

    value.copy_(torch.tensor([[1.0, 0.25]], device="cuda"))
    graph.replay()
    torch.testing.assert_close(output, torch.tensor([[100.0, 0.25]], device="cuda"))
    value.copy_(torch.tensor([[2.0, 0.75]], device="cuda"))
    graph.replay()
    torch.testing.assert_close(output, torch.tensor([[200.0, 0.75]], device="cuda"))
