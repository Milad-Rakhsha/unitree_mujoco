"""
unitree_mujoco_sync — step-on-demand DDS simulator for DIAL-MPC sync debugging.

Fork of ``unitree_mujoco.py`` that steps physics only when a ``LowCmd`` is
received. Each incoming ``LowCmd`` triggers exactly ``control_dt / sim_dt``
``mujoco.mj_step`` calls, after which ``LowState.tick`` is incremented and
one ``LowState`` + one ``SportModeState`` are published.

The planner (``deploy_unitree.py --mode sync``) blocks between plans until
``LowState.tick`` advances, so sim time advances exactly one control step
per ``LowCmd`` regardless of planner wall-clock. This removes planner
latency as a variable while validating the DDS wiring that is also used
against the real Go2.

Usage:
    cd unitree_mujoco/simulate_python
    python unitree_mujoco_sync.py [--control-dt 0.02] [--sim-dt 0.005]
"""

import argparse
import threading
import time

import mujoco
import mujoco.viewer

from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,
    ChannelSubscriber,
)
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_

import config
from unitree_sdk2py_bridge import (
    TOPIC_LOWCMD,
    ElasticBand,
    UnitreeSdk2Bridge,
)


class SyncSdk2Bridge(UnitreeSdk2Bridge):
    """Step-on-demand bridge: one ``LowCmd`` triggers ``substeps`` physics steps."""

    def __init__(self, mj_model, mj_data, substeps: int, locker: threading.Lock):
        super().__init__(mj_model, mj_data)

        self._substeps = substeps
        self._locker = locker
        self._tick = 0
        self._cmd_count = 0
        self._last_cmd_wall = 0.0

        # Stop autonomous publishing threads started by UnitreeSdk2Bridge.__init__.
        # Wait(0.0) flips their __quit flag and returns immediately; they exit on
        # their next timerfd tick.
        self.lowStateThread.Wait(0.0)
        self.HighStateThread.Wait(0.0)
        self.WirelessControllerThread.Wait(0.0)

        # Replace the auto-created LowCmd subscriber with one that fires our
        # sync handler (the parent's handler only wrote ctrl; we also step).
        self.low_cmd_suber.Close()
        self.low_cmd_suber = ChannelSubscriber(TOPIC_LOWCMD, LowCmd_)
        self.low_cmd_suber.Init(self._SyncLowCmdHandler, 10)

    def _SyncLowCmdHandler(self, msg: LowCmd_):
        """Apply LowCmd → step physics ``substeps`` times → publish LowState+SportMode."""
        with self._locker:
            # 1. Write ctrl exactly like the parent LowCmdHandler does.
            for i in range(self.num_motor):
                q_act = self.mj_data.sensordata[i]
                dq_act = self.mj_data.sensordata[i + self.num_motor]
                self.mj_data.ctrl[i] = (
                    msg.motor_cmd[i].tau
                    + msg.motor_cmd[i].kp * (msg.motor_cmd[i].q - q_act)
                    + msg.motor_cmd[i].kd * (msg.motor_cmd[i].dq - dq_act)
                )

            # 2. Advance physics deterministically.
            for _ in range(self._substeps):
                mujoco.mj_step(self.mj_model, self.mj_data)

            # 3. Bump monotonic tick (wraps at uint32).
            self._tick = (self._tick + 1) & 0xFFFFFFFF
            self.low_state.tick = self._tick
            self._cmd_count += 1
            self._last_cmd_wall = time.perf_counter()

        # 4. Publish state snapshots outside the physics lock.
        self.PublishLowState()
        self.PublishHighState()

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def cmd_count(self) -> int:
        return self._cmd_count


def main():
    parser = argparse.ArgumentParser(
        description="Step-on-demand MuJoCo DDS simulator for DIAL-MPC sync debugging."
    )
    parser.add_argument(
        "--control-dt",
        type=float,
        default=0.02,
        help="Seconds of sim time advanced per incoming LowCmd (default 50 Hz).",
    )
    parser.add_argument(
        "--sim-dt",
        type=float,
        default=config.SIMULATE_DT,
        help="MuJoCo integration timestep [s].",
    )
    parser.add_argument(
        "--scene",
        type=str,
        default=config.ROBOT_SCENE,
        help="Path to the MuJoCo scene XML (relative to this file's directory).",
    )
    parser.add_argument(
        "--interface",
        type=str,
        default=config.INTERFACE,
        help="Network interface name for DDS (e.g. 'lo', 'eth0').",
    )
    parser.add_argument(
        "--domain-id",
        type=int,
        default=config.DOMAIN_ID,
    )
    args = parser.parse_args()

    substeps = int(round(args.control_dt / args.sim_dt))
    if substeps < 1:
        raise ValueError(
            f"control-dt ({args.control_dt}) must be >= sim-dt ({args.sim_dt})"
        )

    locker = threading.Lock()

    mj_model = mujoco.MjModel.from_xml_path(args.scene)
    mj_data = mujoco.MjData(mj_model)
    mj_model.opt.timestep = args.sim_dt

    # Start in the "home" keyframe if the scene provides one; otherwise the
    # robot will be dropped from the XML default qpos.
    if mj_model.nkey > 0:
        mujoco.mj_resetDataKeyframe(mj_model, mj_data, 0)
        mujoco.mj_forward(mj_model, mj_data)

    # ElasticBand support (matches unitree_mujoco.py behavior for h1/g1).
    elastic_band = None
    band_attached_link = -1
    if config.ENABLE_ELASTIC_BAND:
        elastic_band = ElasticBand()
        link_name = "torso_link" if config.ROBOT in ("h1", "g1") else "base_link"
        band_attached_link = mj_model.body(link_name).id
        viewer = mujoco.viewer.launch_passive(
            mj_model, mj_data, key_callback=elastic_band.MujuocoKeyCallback
        )
    else:
        viewer = mujoco.viewer.launch_passive(mj_model, mj_data)

    # Initialize DDS and bridge.
    ChannelFactoryInitialize(args.domain_id, args.interface)
    bridge = SyncSdk2Bridge(mj_model, mj_data, substeps, locker)

    if config.PRINT_SCENE_INFORMATION:
        bridge.PrintSceneInformation()

    print("[SyncSim] ready")
    print(f"  scene      = {args.scene}")
    print(f"  interface  = {args.interface} (domain {args.domain_id})")
    print(f"  sim_dt     = {args.sim_dt}s")
    print(f"  control_dt = {args.control_dt}s  ({substeps} mj_step per LowCmd)")
    print("  Waiting for LowCmd on rt/lowcmd — planner will drive ticks.")

    # Viewer refresh loop runs in the main thread. Physics only advances
    # inside _SyncLowCmdHandler (DDS reader callback thread).
    viewer_dt = config.VIEWER_DT
    last_status = time.perf_counter()
    try:
        while viewer.is_running():
            # Apply elastic band (if enabled) before the next viewer sync so
            # forces reflect current qpos/qvel. Protected by the physics lock.
            if elastic_band is not None and elastic_band.enable:
                with locker:
                    mj_data.xfrc_applied[band_attached_link, :3] = elastic_band.Advance(
                        mj_data.qpos[:3], mj_data.qvel[:3]
                    )

            with locker:
                viewer.sync()

            # Periodic "alive" print so the user sees ticks advancing.
            now = time.perf_counter()
            if now - last_status > 2.0:
                print(
                    f"[SyncSim] tick={bridge.tick} cmds={bridge.cmd_count} "
                    f"sim_time={mj_data.time:.3f}s"
                )
                last_status = now

            time.sleep(viewer_dt)
    except KeyboardInterrupt:
        pass

    print("[SyncSim] shutdown.")


if __name__ == "__main__":
    main()
