from types import SimpleNamespace

import mujoco
import numpy as np
import pytest

from dex_mimic.deployment.runtime import Controller


@pytest.mark.parametrize(
    ('limits', 'expected_target', 'expected_action'),
    [
        (None, [8.1, -2.1], [20., -20.]),
        (([-.3, -.6], [.5, .4]), [.5, -.6], [1., -5.]),
    ],
)
def test_runtime_records_the_action_it_executes(limits, expected_target, expected_action):
    controller = Controller.__new__(Controller)
    controller.q0 = np.array([.1, -.1], dtype=np.float32)
    controller.alpha = np.array([.4, .1], dtype=np.float32)
    controller.joint_pos_limits = (None if limits is None else
                                   tuple(np.array(limit, dtype=np.float32) for limit in limits))
    controller.contract = {'history': 1, 'action_clip': 20.}
    controller.frames = 2
    controller.reference = {'goal': np.zeros((2, 2), dtype=np.float32)}
    controller.observation = lambda *_: np.zeros(2, dtype=np.float32)
    controller.session = SimpleNamespace(
        run=lambda *_: [np.array([[100., -100.]], dtype=np.float32)]
    )
    controller.reset()

    np.testing.assert_allclose(controller.step(None, None, None, None), expected_target)
    np.testing.assert_allclose(controller.previous_action, expected_action)


def test_export_checks_compiled_drive_force_and_gain():
    pytest.importorskip('torch')
    from dex_mimic.deployment.build_bundle import _validate_compiled_drives

    model = mujoco.MjModel.from_xml_string('''
        <mujoco>
          <compiler angle="radian"/>
          <worldbody>
            <body>
              <joint name="ankle" range="-1.1 1.2" actuatorfrcrange="-55 55"/>
              <geom size=".1" mass="1"/>
            </body>
          </worldbody>
          <actuator>
            <position joint="ankle" kp="55" kv="3.4" forcerange="-55 55"/>
          </actuator>
        </mujoco>
    ''')
    joint = SimpleNamespace(name='ankle', effort_limit=55., kp=55., kd=3.4)
    bounds = np.array([[-1.1, 1.2]], dtype=np.float32)
    _validate_compiled_drives(model, [joint], [0], bounds)

    with pytest.raises(ValueError, match='ONNX target bounds for ankle'):
        _validate_compiled_drives(model, [joint], [0], bounds + .1)

    model.actuator_ctrllimited[0] = True
    model.actuator_ctrlrange[0] = [-1., 1.]
    with pytest.raises(ValueError, match='actuator control range'):
        _validate_compiled_drives(model, [joint], [0], bounds)
    model.actuator_ctrllimited[0] = False

    model.actuator_forcelimited[0] = False
    with pytest.raises(ValueError, match='force limits for ankle'):
        _validate_compiled_drives(model, [joint], [0])

    model.actuator_forcelimited[0] = True
    model.actuator_biasprm[0, 2] = -1.
    with pytest.raises(ValueError, match='position actuator for ankle'):
        _validate_compiled_drives(model, [joint], [0])


@pytest.fixture
def projected_actor():
    torch = pytest.importorskip('torch')
    from dex_mimic.deployment.build_bundle import _ProjectedActor

    class Actor(torch.nn.Module):
        def forward(self, obs_history, goal):
            return obs_history[:, -1] + goal

    robot = SimpleNamespace(action_clip=20., default_joint_pos_list=lambda: [.1, -.1],
                            action_scale_list=lambda: [.4, .1])
    limits = SimpleNamespace(q_lo=torch.tensor([-.3, -.6]), q_hi=torch.tensor([.5, .4]))
    policy = _ProjectedActor(Actor(), robot, limits).eval()
    obs = torch.tensor([[[100., -100.]]])
    goal = torch.zeros(1, 2)
    return policy, obs, goal


def test_projected_actor_returns_executed_actions(projected_actor):
    policy, obs, goal = projected_actor
    np.testing.assert_allclose(policy(obs, goal).numpy(), [[1., -5.]])


def test_projected_actor_exports_executed_actions_to_onnx(projected_actor, tmp_path):
    import torch

    ort = pytest.importorskip('onnxruntime')
    pytest.importorskip('onnx')
    policy, obs, goal = projected_actor
    path = str(tmp_path / 'policy.onnx')
    torch.onnx.export(policy, (obs, goal), path, input_names=['obs_history', 'goal'],
                      output_names=['actions'], opset_version=18, dynamo=False)
    session = ort.InferenceSession(path, providers=['CPUExecutionProvider'])

    np.testing.assert_allclose(
        session.run(['actions'], {'obs_history': obs.numpy(), 'goal': goal.numpy()})[0],
        policy(obs, goal).numpy(),
    )
