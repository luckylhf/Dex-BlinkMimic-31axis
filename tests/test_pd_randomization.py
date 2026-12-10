import sys
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
mujoco = pytest.importorskip("mujoco")

from blinkmimic.dr import DomainRandCfg, DomainRandomizer, XiLayout
from blinkmimic.sensing import SensingCfg


@pytest.fixture
def pd_backend(monkeypatch):
    fields = ("actuator_gainprm", "actuator_biasprm")
    dr = SimpleNamespace(pd_gains=SimpleNamespace(model_fields=fields))
    monkeypatch.setitem(sys.modules, "mjlab.envs.mdp", SimpleNamespace(dr=dr))
    monkeypatch.setitem(sys.modules, "mjlab.managers.event_manager",
                        SimpleNamespace(RecomputeLevel=SimpleNamespace(none=0)))
    monkeypatch.setitem(sys.modules, "mjlab.managers.scene_entity_config", SimpleNamespace(SceneEntityCfg=object))
    # Compiled actuator order differs from the policy order, and an unrelated motor sits between the drives.
    mj_model = mujoco.MjModel.from_xml_string("""
    <mujoco>
      <worldbody>
        <geom type="plane" size="1 1 .01" />
        <body name="robot/pelvis" pos="0 0 1">
          <freejoint name="robot/root" />
          <geom type="sphere" size=".05" />
          <body name="robot/l" pos=".1 0 0"><joint name="robot/left"/><geom size=".03"/></body>
          <body name="robot/r" pos="-.1 0 0"><joint name="robot/right"/><geom size=".03"/></body>
          <body name="robot/aux" pos="0 .1 0"><joint name="robot/aux_joint"/><geom size=".03"/></body>
        </body>
      </worldbody>
      <actuator>
        <position joint="robot/right" kp="77" kv="3" />
        <motor joint="robot/aux_joint" />
        <position joint="robot/left" kp="700" kv="40" />
      </actuator>
    </mujoco>
    """)

    def setup(eval_mode=False):
        robot = SimpleNamespace(dr=DomainRandCfg(kp_scale_range=(0.75, 1.25), kd_scale_range=(0.75, 1.25)),
                                sensing=SensingCfg(), num_joints=2, joint_names=("left", "right"),
                                com_body="pelvis", com_range=((0.0, 0.0),) * 3)
        default = {key: torch.tensor(getattr(mj_model, key), dtype=torch.float32)
                   for key in (*fields, "body_ipos", "geom_friction")}
        model = SimpleNamespace(**{key: val.unsqueeze(0).expand(3, *val.shape).clone() for key, val in default.items()})
        sim = SimpleNamespace(mj_model=mj_model, model=model, get_default_field=default.__getitem__)
        sim.expand_model_fields = lambda expanded: setattr(sim, "expanded", set(expanded))
        indexing = SimpleNamespace(body_ids=torch.arange(1, mj_model.nbody), geom_ids=torch.arange(1, mj_model.ngeom),
                                   joint_v_adr=torch.tensor([6, 7]),
                                   joints=tuple(mj_model.joint(i) for i in range(mj_model.njnt)),
                                   actuators=(mj_model.actuator(0), mj_model.actuator(2)))
        entity = SimpleNamespace(geom_names=("torso", "left", "right", "aux"), indexing=indexing,
                                 find_bodies=lambda name: ([0], [name]))
        env = SimpleNamespace(sim=sim, robot=entity, device="cpu", num_envs=3)
        layout = XiLayout(robot, "cpu")
        randomizer = DomainRandomizer(robot, layout, env, eval_mode)
        xi = torch.zeros(3, layout.dim)
        randomizer.startup(xi)
        return randomizer, xi, default

    return setup


def test_scheduled_pd_uses_compiled_order_and_changes_only_reset_worlds(pd_backend):
    dr, xi, nominal = pd_backend()
    model = dr.env.sim.model
    assert not dr._terms
    assert {"actuator_gainprm", "actuator_biasprm"}.issubset(dr.env.sim.expanded)
    assert dr._pd_ids.tolist() == [2, 0]
    dr.reset(xi, torch.tensor([0, 2]))
    torch.testing.assert_close(dr.layout.get(xi, "kp"), torch.ones(3, 2))
    torch.testing.assert_close(dr.layout.get(xi, "kd"), torch.ones(3, 2))

    dr.set_dynamics_scale(xi, 0.5)
    dr.reset_masked(xi, torch.tensor([True, False, True]))
    kp, kd = (dr.layout.get(xi, key).clone() for key in ("kp", "kd"))
    assert not torch.equal(kp, kd)
    assert kp[[0, 2]].unique().numel() == 4
    assert kd[[0, 2]].unique().numel() == 4
    assert bool(((kp >= 0.875) & (kp <= 1.125)).all())
    assert bool(((kd >= 0.875) & (kd <= 1.125)).all())
    torch.testing.assert_close(kp[1], torch.ones(2))
    torch.testing.assert_close(kd[1], torch.ones(2))
    torch.testing.assert_close(model.actuator_gainprm[:, [2, 0], 0], kp * torch.tensor([700.0, 77.0]))
    torch.testing.assert_close(model.actuator_biasprm[:, [2, 0], 1], -kp * torch.tensor([700.0, 77.0]))
    torch.testing.assert_close(model.actuator_biasprm[:, [2, 0], 2], -kd * torch.tensor([40.0, 3.0]))
    torch.testing.assert_close(model.actuator_biasprm[:, 1], nominal["actuator_biasprm"][1].expand(3, -1))

    saved = model.actuator_gainprm.clone()
    dr.set_dynamics_scale(xi, 1.0)
    torch.testing.assert_close(model.actuator_gainprm, saved, atol=0, rtol=0)
    dr.reset(xi, torch.tensor([1]))
    torch.testing.assert_close(model.actuator_gainprm[[0, 2]], saved[[0, 2]], atol=0, rtol=0)
    assert not torch.equal(model.actuator_gainprm[1], saved[1])
    assert bool(((dr.layout.get(xi, "kp")[1] >= 0.75) & (dr.layout.get(xi, "kp")[1] <= 1.25)).all())
    assert bool(((dr.layout.get(xi, "kd")[1] >= 0.75) & (dr.layout.get(xi, "kd")[1] <= 1.25)).all())


def test_pd_eval_keeps_nominal_drives_and_context(pd_backend):
    dr, xi, nominal = pd_backend(eval_mode=True)
    dr.set_dynamics_scale(xi, 1.0)
    dr.reset(xi, torch.tensor([1]))
    dr.reset_masked(xi, torch.tensor([True, True, True]))
    for field in ("actuator_gainprm", "actuator_biasprm"):
        values = getattr(dr.env.sim.model, field)
        torch.testing.assert_close(values, nominal[field].expand_as(values))
        assert field not in dr.env.sim.expanded
    torch.testing.assert_close(dr.layout.get(xi, "kp"), torch.ones(3, 2))
    torch.testing.assert_close(dr.layout.get(xi, "kd"), torch.ones(3, 2))
