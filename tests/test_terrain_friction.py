import sys
from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from blinkmimic.dr import DomainRandCfg, DomainRandomizer, XiLayout
from blinkmimic.sensing import SensingCfg


@pytest.fixture
def friction_setup(monkeypatch):
    monkeypatch.setitem(sys.modules, "mjlab.envs.mdp", SimpleNamespace(dr=SimpleNamespace()))
    monkeypatch.setitem(sys.modules, "mjlab.managers.event_manager",
                        SimpleNamespace(RecomputeLevel=SimpleNamespace(none=0)))
    monkeypatch.setitem(sys.modules, "mjlab.managers.scene_entity_config",
                        SimpleNamespace(SceneEntityCfg=object))

    def setup(cfg, *, eval_mode):
        model = mujoco.MjModel.from_xml_string("""
            <mujoco>
              <worldbody>
                <geom name="world_geom" type="sphere" pos="3 0 0" size=".1" friction=".4 .005 .0001"/>
                <body name="terrain_body">
                  <geom name="terrain" type="plane" size="0 0 .05" friction=".6 .005 .0001"/>
                </body>
                <body name="robot" pos="0 0 .09">
                  <freejoint/>
                  <geom name="foot" type="sphere" size=".1" priority="1" friction=".5 .01 .01"/>
                </body>
              </worldbody>
            </mujoco>
        """)
        body = model.body("robot").id
        foot = model.geom("foot").id
        num_envs = 4
        sim = SimpleNamespace(
            mj_model=model,
            model=SimpleNamespace(
                geom_friction=torch.tensor(model.geom_friction, dtype=torch.float32).repeat(num_envs, 1, 1),
                body_ipos=torch.zeros(num_envs, model.nbody, 3),
            ),
            expand_model_fields=lambda *_: None,
            get_default_field=lambda _: torch.zeros(model.nbody, 3),
        )
        entity = SimpleNamespace(
            find_bodies=lambda *_: ([0], []),
            geom_names=["foot"],
            indexing=SimpleNamespace(body_ids=torch.tensor([body]), geom_ids=torch.tensor([foot]),
                                     joint_v_adr=torch.tensor([0])),
        )
        robot = SimpleNamespace(dr=cfg, sensing=SensingCfg(), num_joints=1, joint_names=("test",),
                                com_body="robot", com_range=((0., 0.),) * 3)
        env = SimpleNamespace(sim=sim, robot=entity, scene={"robot": entity}, num_envs=num_envs, device="cpu")
        layout = XiLayout(robot, "cpu")
        xi = torch.zeros(num_envs, layout.dim)
        DomainRandomizer(robot, layout, env, eval_mode=eval_mode).startup(xi)
        return model, sim.model.geom_friction, layout.get(xi, "friction")[:, 0]

    return setup


@pytest.mark.parametrize("eval_mode", [False, True])
def test_named_terrain_uses_training_and_nominal_friction(friction_setup, eval_mode):
    cfg = DomainRandCfg(friction_range=(.6, 1.6), nominal_sliding_friction=.83, ground_geom="terrain")
    model, materials, xi = friction_setup(cfg, eval_mode=eval_mode)
    terrain, foot, world_geom = (model.geom(name).id for name in ("terrain", "foot", "world_geom"))
    assert model.geom_bodyid[terrain] != 0

    expected_terrain = cfg.nominal_sliding_friction if eval_mode else cfg.friction_range[0]
    torch.testing.assert_close(materials[:, terrain, 0], torch.full_like(xi, expected_terrain))
    torch.testing.assert_close(materials[:, foot, 0], xi)
    torch.testing.assert_close(materials[:, world_geom, 0], torch.full_like(xi, .4))
    torch.testing.assert_close(materials[0, :, 1:], torch.tensor(model.geom_friction[:, 1:], dtype=torch.float32))
    if eval_mode:
        torch.testing.assert_close(xi, torch.full_like(xi, cfg.nominal_sliding_friction))
    else:
        assert torch.all((xi >= .6) & (xi <= 1.6))

    model.geom_friction[:] = materials[0].numpy()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    contact = next(c for c in data.contact if {c.geom1, c.geom2} == {terrain, foot})
    np.testing.assert_allclose(contact.friction[:2], xi[0].item())


def test_unnamed_ground_still_uses_world_body_selector(friction_setup):
    model, materials, xi = friction_setup(DomainRandCfg(), eval_mode=True)
    world_geom, terrain = (model.geom(name).id for name in ("world_geom", "terrain"))
    torch.testing.assert_close(materials[:, world_geom, 0], torch.ones_like(xi))
    torch.testing.assert_close(materials[:, terrain, 0], torch.full_like(xi, .6))
    torch.testing.assert_close(xi, torch.ones_like(xi))
