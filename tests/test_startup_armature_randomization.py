from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from blinkmimic.dex.dex_constants import joint_parameters
from blinkmimic.dr import DomainRandomizer, XiLayout
from blinkmimic.mirror import Mirror
from blinkmimic.robot import get_robot


@pytest.fixture
def armature_backend(monkeypatch):
    events = []
    generator = torch.Generator().manual_seed(87)
    fields = ("dof_armature", "dof_invweight0", "body_invweight0",
              "tendon_length0", "tendon_invweight0", "actuator_acc0")
    levels = SimpleNamespace(none=0, set_const_0=2)

    class SceneEntityCfg:
        def __init__(self, name, joint_names):
            self.name, self.joint_names = name, joint_names
            self.dofs = None

        def resolve(self, scene):
            self.dofs = scene[self.name].indexing.joint_v_adr

    def joint_armature(env, env_ids, *, asset_cfg, ranges, operation, shared_random):
        assert "dof_armature" in env.sim.expanded_fields
        assert (operation, shared_random, ranges) == ("scale", False, (0.7, 1.3))
        events.append(("sample", None if env_ids is None else env_ids.tolist()))
        rows = torch.arange(env.num_envs) if env_ids is None else env_ids
        dofs = asset_cfg.dofs
        scales = torch.empty(len(rows), len(dofs)).uniform_(*ranges, generator=generator)
        env.sim.model.dof_armature[rows[:, None], dofs] = env.sim.defaults["dof_armature"][dofs] * scales

    joint_armature.model_fields = fields
    joint_armature.recompute = levels.set_const_0
    monkeypatch.setitem(sys.modules, "mjlab.envs.mdp", SimpleNamespace(dr=SimpleNamespace(joint_armature=joint_armature)))
    monkeypatch.setitem(sys.modules, "mjlab.managers.event_manager", SimpleNamespace(RecomputeLevel=levels))
    monkeypatch.setitem(sys.modules, "mjlab.managers.scene_entity_config", SimpleNamespace(SceneEntityCfg=SceneEntityCfg))

    def make_env(robot):
        joint_armatures = [joint.armature for joint in joint_parameters(robot.case)]
        defaults = {"dof_armature": torch.tensor([0.] * 6 + joint_armatures),
                    "body_ipos": torch.zeros(1, 3)}
        model = SimpleNamespace(dof_armature=defaults["dof_armature"].repeat(3, 1),
                                body_ipos=torch.zeros(3, 1, 3), geom_friction=torch.zeros(3, 2, 3))
        sim = SimpleNamespace(model=model, defaults=defaults, get_default_field=defaults.__getitem__,
                              mj_model=SimpleNamespace(geom_bodyid=torch.tensor([0, 1])))

        def expand_model_fields(required):
            sim.expanded_fields = required

        sim.expand_model_fields = expand_model_fields
        sim.recompute_constants = lambda level: events.append(("recompute", level))
        robot_entity = SimpleNamespace(
            indexing=SimpleNamespace(body_ids=torch.tensor([0]), geom_ids=torch.tensor([1]),
                                     joint_v_adr=torch.arange(6, 6 + robot.num_joints)),
            geom_names=["collision"], find_bodies=lambda *_: ([0], []),
        )
        return SimpleNamespace(sim=sim, robot=robot_entity, scene={"robot": robot_entity},
                               device="cpu", num_envs=3)

    return make_env, events, fields


def _randomizer(armature_backend, *, startup=True, eval_mode=False):
    make_env, events, fields = armature_backend
    robot = get_robot("dex", "v_fulltuning_Loong")
    robot = replace(robot, dr=replace(robot.dr, armature_at_startup=startup, ground_geom=None,
                                     contact_softness_range=None,
                                     kp_scale_range=None, kd_scale_range=None,
                                     joint_friction_range=None, mass_segment_range=None, target_delay_steps=0))
    layout = XiLayout(robot, "cpu")
    env = make_env(robot)
    randomizer = DomainRandomizer(robot, layout, env, eval_mode=eval_mode)
    xi = torch.zeros(env.num_envs, layout.dim)
    randomizer.startup(xi)
    return randomizer, env, xi, layout.slices["armature"], events, fields


def test_armature_is_independent_per_axis_and_world_and_persists_through_resets(armature_backend):
    randomizer, env, xi, armature, events, fields = _randomizer(armature_backend)
    expected = torch.empty(3, 31).uniform_(0.7, 1.3, generator=torch.Generator().manual_seed(87))
    values = env.sim.model.dof_armature.clone()

    torch.testing.assert_close(xi[:, armature], expected)
    torch.testing.assert_close(values[:, 6:], expected * env.sim.defaults["dof_armature"][6:])
    assert torch.count_nonzero(values[:, :6]) == 0
    assert set(fields).issubset(env.sim.expanded_fields)
    assert not randomizer._terms  # TrackingSim.reset_masked requires no per-episode mjlab terms.
    assert events == [("sample", None), ("recompute", 2)]

    randomizer.reset(xi, torch.tensor([0, 2]))
    randomizer.reset_masked(xi, torch.tensor([False, True, True]))
    torch.testing.assert_close(xi[:, armature], expected)
    torch.testing.assert_close(env.sim.model.dof_armature, values)
    assert events == [("sample", None), ("recompute", 2)]


def test_eval_uses_nominal_armature(armature_backend):
    randomizer, env, xi, armature, events, fields = _randomizer(armature_backend, eval_mode=True)
    randomizer.reset(xi, torch.tensor([1]))
    randomizer.reset_masked(xi, torch.tensor([True, False, True]))
    torch.testing.assert_close(xi[:, armature], torch.ones(3, 31))
    torch.testing.assert_close(env.sim.model.dof_armature, env.sim.defaults["dof_armature"].expand(3, -1))
    assert set(fields).isdisjoint(env.sim.expanded_fields)
    assert not events


def test_existing_per_episode_armature_path_still_draws_only_the_reset_worlds(armature_backend):
    randomizer, env, xi, armature, events, _ = _randomizer(armature_backend, startup=False)
    before = env.sim.model.dof_armature.clone()
    torch.testing.assert_close(xi[:, armature], torch.ones(3, 31))
    assert not events

    randomizer.reset(xi, torch.tensor([2]))
    assert events == [("sample", [2]), ("recompute", 2)]
    torch.testing.assert_close(env.sim.model.dof_armature[:2], before[:2])
    assert not torch.equal(env.sim.model.dof_armature[2], before[2])
    torch.testing.assert_close(xi[2, armature], env.sim.model.dof_armature[2, 6:] / before[2, 6:])


def test_mirror_permutes_armature_without_negating_it_and_preserves_old_layout():
    robot = get_robot("dex", "v_fulltuning_Loong")
    layout = XiLayout(robot, "cpu")
    mirror = Mirror(robot, layout.slices, "cpu", mass_segment_names=layout.mass_segment_names)
    xi = torch.arange(2 * layout.dim, dtype=torch.float32).reshape(2, layout.dim)
    armature = layout.slices["armature"]
    xi[:, armature] = torch.linspace(*robot.dr.armature_range, 2 * robot.num_joints).reshape(2, robot.num_joints)

    mirrored = mirror.xi(xi)
    l, r = (robot.joint_names.index(f"ankle_roll_{side}_joint") for side in ("l", "r"))
    torch.testing.assert_close(mirrored[:, armature][:, l], xi[:, armature][:, r])
    torch.testing.assert_close(mirrored[:, armature][:, r], xi[:, armature][:, l])
    for name in ("joint_friction", "kp", "kd"):
        parameters = layout.slices[name]
        torch.testing.assert_close(mirrored[:, parameters][:, l], xi[:, parameters][:, r])
    mass = layout.slices["mass_segment"]
    l_foot, r_foot = (layout.mass_segment_names.index(f"ankle_roll_{side}_link") for side in ("l", "r"))
    torch.testing.assert_close(mirrored[:, mass][:, l_foot], xi[:, mass][:, r_foot])
    torch.testing.assert_close(mirrored[:, layout.slices["delay"]], xi[:, layout.slices["delay"]])
    torch.testing.assert_close(mirrored[:, layout.slices["contact_softness"]], xi[:, layout.slices["contact_softness"]])
    torch.testing.assert_close(mirror.xi(mirrored), xi)

    baseline = get_robot("dex", "v_baseline_54k")
    baseline_layout = XiLayout(baseline, "cpu")
    assert baseline_layout.dim == 35
    torch.testing.assert_close(
        Mirror(baseline, baseline_layout.slices, "cpu").xi(xi[:, :baseline_layout.dim]),
        mirrored[:, :baseline_layout.dim],
    )
