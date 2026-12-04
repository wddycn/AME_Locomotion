"""DC motor actuator with a per-environment delay."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from isaaclab.actuators import DCMotor, DCMotorCfg
from isaaclab.utils import DelayBuffer, configclass
from isaaclab.utils.types import ArticulationActions


class DelayedDCMotor(DCMotor):
    """Delay input commands or computed motor torque by a physics-step count."""

    cfg: "DelayedDCMotorCfg"

    def __init__(self, cfg: "DelayedDCMotorCfg", *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        if cfg.min_delay < 0 or cfg.max_delay < cfg.min_delay:
            raise ValueError("Expected 0 <= min_delay <= max_delay.")
        self.encoder_bias = None
        if cfg.encoder_bias is not None:
            self._encoder_bias_nominal = self._parse_joint_parameter(cfg.encoder_bias, 0.0)
            self.encoder_bias = self._encoder_bias_nominal.clone()
        self._delay_buffers = tuple(
            DelayBuffer(cfg.max_delay, self._num_envs, device=self._device)
            for _ in range(1 if cfg.delay_motor_torque else 3)
        )

    def reset(self, env_ids: Sequence[int] | None):
        super().reset(env_ids)
        if self.encoder_bias is not None and self.cfg.encoder_bias_noise > 0.0:
            selection = slice(None) if env_ids is None else env_ids
            nominal = self._encoder_bias_nominal[selection]
            amplitude = self.cfg.encoder_bias_noise
            self.encoder_bias[selection] = nominal + torch.empty_like(nominal).uniform_(-amplitude, amplitude)
        num_envs = self._num_envs if env_ids is None or env_ids == slice(None) else len(env_ids)
        time_lags = torch.randint(
            self.cfg.min_delay,
            self.cfg.max_delay + 1,
            (num_envs,),
            dtype=torch.int,
            device=self._device,
        )
        for buffer in self._delay_buffers:
            buffer.set_time_lag(time_lags, env_ids)
            buffer.reset(env_ids)

    def compute(
        self, control_action: ArticulationActions, joint_pos: torch.Tensor, joint_vel: torch.Tensor
    ) -> ArticulationActions:
        if self.encoder_bias is not None:
            # PACE expresses the encoder reading as simulation angle minus bias.
            joint_pos = joint_pos - self.encoder_bias

        if self.cfg.delay_motor_torque:
            (torque_buffer,) = self._delay_buffers
            motor_action = super().compute(control_action, joint_pos, joint_vel)
            motor_action.joint_efforts = torque_buffer.compute(motor_action.joint_efforts)
            return motor_action

        positions, velocities, efforts = self._delay_buffers
        control_action.joint_positions = positions.compute(control_action.joint_positions)
        control_action.joint_velocities = velocities.compute(control_action.joint_velocities)
        control_action.joint_efforts = efforts.compute(control_action.joint_efforts)
        return super().compute(control_action, joint_pos, joint_vel)


@configclass
class DelayedDCMotorCfg(DCMotorCfg):
    class_type: type = DelayedDCMotor
    min_delay: int = 0
    max_delay: int = 0
    delay_motor_torque: bool = False
    encoder_bias: dict[str, float] | None = None
    encoder_bias_noise: float = 0.0
