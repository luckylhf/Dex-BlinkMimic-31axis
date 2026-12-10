from dataclasses import replace
import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
mujoco = pytest.importorskip("mujoco")

from blinkmimic.control import dynamics_progress
from blinkmimic.dex.dex_constants import get_spec
from blinkmimic.dr import DomainRandomizer, TARGET_DELAY_GROUPS, XiLayout
from blinkmimic.robot import get_robot


@pytest.fixture
def setup_randomizer(monkeypatch):
    derived = ("body_subtreemass", "dof_invweight0", "body_invweight0", "tendon_length0",
               "tendon_invweight0", "actuator_acc0")
    levels = SimpleNamespace(none=0, set_const=3)
    dr = SimpleNamespace(
        body_mass=SimpleNamespace(model_fields=("body_mass", *derived), recompute=levels.set_const),
        joint_friction=SimpleNamespace(model_fields=("dof_frictionloss",)),
        joint_damping=SimpleNamespace(model_fields=("dof_damping",)),
    )
    monkeypatch.setitem(sys.modules, "mjlab.envs.mdp", SimpleNamespace(dr=dr))
    monkeypatch.setitem(sys.modules, "mjlab.managers.event_manager", SimpleNamespace(RecomputeLevel=levels))
    monkeypatch.setitem(sys.modules, "mjlab.managers.scene_entity_config", SimpleNamespace(SceneEntityCfg=object))

    def setup(eval_mode=False):
        robot = get_robot("dex", "v_fulltuning_Loong")
        robot = replace(robot, dr=replace(robot.dr, armature_range=None, ground_geom=None,
                                         kp_scale_range=None, kd_scale_range=None,
                                         joint_friction_range=(0.001, 0.6), mass_segment_range=(0.85, 1.15),
                                         target_delay_steps=4))
        layout = XiLayout(robot, "cpu")
        spec = get_spec(foot_solref=(0.010, 1.0))
        spec.option.timestep = 0.005
        spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=(0., 0., .01))
        mj_model = spec.compile()
        body_ids = torch.arange(1, mj_model.nbody)
        body_names = [mj_model.body(i).name for i in body_ids.tolist()]
        dofs = torch.tensor([mj_model.joint(n).dofadr.item() for n in robot.joint_names])
        defaults = {name: torch.tensor(getattr(mj_model, name), dtype=torch.float32) for name in
                    ("body_mass", "body_inertia", "body_ipos", "dof_frictionloss", "dof_damping",
                     "geom_friction", "geom_solref", "geom_solimp")}
        defaults["dof_frictionloss"][dofs] = 0.3005
        defaults["dof_damping"][dofs] = 0.3005
        model = SimpleNamespace(**{name: field.unsqueeze(0).expand(3, *field.shape).clone()
                                   for name, field in defaults.items()})
        events = []
        sim = SimpleNamespace(model=model, mj_model=mj_model,
                              get_default_field=defaults.__getitem__, recompute_constants=events.append)

        def expand_model_fields(fields):
            sim.expanded_fields = set(fields)

        sim.expand_model_fields = expand_model_fields
        geom_ids = torch.tensor([i for i in range(mj_model.ngeom) if mj_model.geom_bodyid[i] != 0])
        geom_names = tuple(mj_model.geom(i).name for i in geom_ids.tolist())
        entity = SimpleNamespace(body_names=body_names, geom_names=geom_names,
                                 indexing=SimpleNamespace(body_ids=body_ids, joint_v_adr=dofs, geom_ids=geom_ids),
                                 find_bodies=lambda name: ([body_names.index(name)], [name]))
        env = SimpleNamespace(sim=sim, robot=entity, device="cpu", num_envs=3)
        randomizer = DomainRandomizer(robot, layout, env, eval_mode)
        xi = torch.zeros(3, layout.dim)
        randomizer.startup(xi)
        return randomizer, xi, model, defaults, events, derived

    return setup


def test_curriculum_uses_fixed_samples_and_couples_physical_fields(setup_randomizer):
    dr, xi, model, nominal, events, derived = setup_randomizer()
    layout, dofs = dr.layout, dr.dof_ids
    assert len(layout.mass_segment_names) == 32
    assert layout.mass_segment_by_body["imu_waist_link"] == layout.mass_segment_by_body["pelvis"]
    assert layout.mass_segment_by_body["camera_head_link"] == layout.mass_segment_by_body["head_pitch_link"]
    assert layout.mass_segment_by_body["left_tcp_link"] == layout.mass_segment_by_body["wrist_roll_l_link"]
    assert TARGET_DELAY_GROUPS == ("legs", "feet", "waist", "arms")
    assert layout.get(xi, "delay").shape == (3, 4)
    assert set(derived).issubset(dr.env.sim.expanded_fields)
    assert not dr._terms  # No per-episode mass or friction event that can interrupt graph capture.
    torch.testing.assert_close(layout.get(xi, "joint_friction"), torch.full((3, 31), 0.3005))
    torch.testing.assert_close(layout.get(xi, "mass_segment"), torch.ones(3, 32))
    events.clear()
    dr.set_dynamics_scale(xi, 0.5)
    halfway_mass = layout.get(xi, "mass_segment").clone()
    halfway_friction = layout.get(xi, "joint_friction").clone()
    dr.set_dynamics_scale(xi, 1.0)
    mass = layout.get(xi, "mass_segment").clone()
    friction = layout.get(xi, "joint_friction").clone()
    torch.testing.assert_close(halfway_mass, 0.5 * (mass + 1))
    torch.testing.assert_close(halfway_friction, 0.5 * (friction + 0.3005))
    assert bool((mass >= 0.85).all() and (mass <= 1.15).all())
    assert bool((friction >= 0.001).all() and (friction <= 0.6).all())
    assert mass.unique().numel() > 32 and friction.unique().numel() > 31
    torch.testing.assert_close(model.dof_frictionloss[:, dofs], friction)
    torch.testing.assert_close(model.dof_damping[:, dofs], friction)
    body_scale = mass[:, dr.mass_body_segments]
    ids = dr.mass_body_ids
    torch.testing.assert_close(model.body_mass[:, ids], nominal["body_mass"][ids] * body_scale)
    torch.testing.assert_close(model.body_inertia[:, ids], nominal["body_inertia"][ids] * body_scale.unsqueeze(-1))
    dr.reset(xi, torch.tensor([0, 2]))
    dr.reset_masked(xi, torch.tensor([False, True, False]))
    dr.set_dynamics_scale(xi, 1.0)
    assert events == [3, 3]
    torch.testing.assert_close(layout.get(xi, "mass_segment"), mass)
    torch.testing.assert_close(layout.get(xi, "joint_friction"), friction)


def test_evaluation_uses_unrandomized_mass_and_friction(setup_randomizer):
    dr, xi, model, nominal, events, _ = setup_randomizer(eval_mode=True)
    dr.set_dynamics_scale(xi, 1.0)
    for key in ("body_mass", "body_inertia", "dof_frictionloss", "dof_damping"):
        value = getattr(model, key)
        torch.testing.assert_close(value, nominal[key].expand_as(value))
        assert key not in dr.env.sim.expanded_fields
    torch.testing.assert_close(dr.layout.get(xi, "mass_segment"), torch.ones(3, 32))
    torch.testing.assert_close(dr.layout.get(xi, "joint_friction"), torch.full((3, 31), 0.3005))
    assert not events


def test_contact_softness_uses_one_persistent_sample_and_updates_live_contacts(setup_randomizer):
    dr, xi, model, nominal, _, _ = setup_randomizer()
    layout = dr.layout
    contact = layout.slices["contact_softness"]
    compiled = dr.env.sim.mj_model
    ids = [compiled.geom(name).id for name in dr.cfg.contact_softness_geoms]
    assert "geom_solref" in dr.env.sim.expanded_fields
    assert layout.fixed_normalization[contact].all()
    torch.testing.assert_close(layout.get(layout.normalize(xi), "contact_softness"), torch.zeros(3, 1))
    assert not dr._terms

    original_storage = model.geom_solref.data_ptr()
    midpoint = dynamics_progress(10000, 6000, 8000)
    dr.set_dynamics_scale(xi, midpoint)
    halfway = xi[:, contact].clone()
    dr.set_dynamics_scale(xi, dynamics_progress(14000, 6000, 8000))
    full = xi[:, contact].clone()
    assert full.unique().numel() == 3
    assert torch.all((full >= .010) & (full <= .015))
    torch.testing.assert_close(halfway, (full + .010) / 2.)
    torch.testing.assert_close(model.geom_solref[:, ids, 0], full.expand(-1, 14))
    torch.testing.assert_close(layout.get(layout.normalize(xi), "contact_softness"), (full - .010) / .005)

    expected = nominal["geom_solref"].expand_as(model.geom_solref).clone()
    expected[:, ids, 0] = full
    dr.reset(xi, torch.tensor([0, 2]))
    dr.reset_masked(xi, torch.tensor([False, True, False]))
    assert model.geom_solref.data_ptr() == original_storage
    torch.testing.assert_close(model.geom_solref, expected)
    torch.testing.assert_close(model.geom_solimp, nominal["geom_solimp"].expand_as(model.geom_solimp))
    torch.testing.assert_close(xi[:, contact], full)

    data = mujoco.MjData(compiled)
    mujoco.mj_kinematics(compiled, data)
    axis_z = data.geom_xmat[ids, 8]
    lowest_sole = (data.geom_xpos[ids, 2] - compiled.geom_size[ids, 0]
                   - abs(axis_z) * compiled.geom_size[ids, 1]).min()
    data.qpos[2] -= lowest_sole + .001
    floor = compiled.geom("floor").id
    for world in (0, 1):
        compiled.geom_solref[:] = model.geom_solref[world].numpy()
        mujoco.mj_forward(compiled, data)
        contacts = [c for c in data.contact if floor in c.geom and any(g in ids for g in c.geom)]
        assert contacts
        for c in contacts:
            assert c.solref[0] == pytest.approx(full[world, 0].item())
            assert c.solref[1] == 1.0


def test_nominal_evaluation_keeps_foot_contact_fields_unexpanded(setup_randomizer):
    dr, xi, model, nominal, _, _ = setup_randomizer(eval_mode=True)
    dr.set_dynamics_scale(xi, 1.0)
    assert "geom_solref" not in dr.env.sim.expanded_fields
    torch.testing.assert_close(model.geom_solref, nominal["geom_solref"].expand_as(model.geom_solref))
    contact = dr.layout.get(dr.layout.normalize(xi), "contact_softness")
    torch.testing.assert_close(contact, torch.zeros_like(contact))
