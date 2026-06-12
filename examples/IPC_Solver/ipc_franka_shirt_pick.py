"""Pick-AVBD-Cloth, ported to Genesis IPC-ABD.

Genesis equivalent of the IsaacLab task
    Isaac-Pick-AVBD-Cloth-Direct-v0 ... env.interactive_ik=true
A Franka Panda picks a hanging/draped shirt. Both the rigid arm and the cloth are
handled by the unified IPC solver: arm links are coupled as IPC Affine Bodies
(ABD), the shirt is an IPC FEM cloth, contact/grasp is resolved in one global solve.

Assets reused from the IsaacLab scene:
  * Cloth: Newton/IsaacLab `unisex_shirt.usd`, converted to meters + Z-up at
    `assets/unisex_shirt.obj` (same 6436-vertex / 12736-triangle geometry).
  * Robot: Franka Emika Panda. IsaacLab loads a remote Nucleus *instanceable* USD
    (`panda_instanceable.usd`) that Genesis' MJCF/URDF articulation loaders cannot
    consume, so we use Genesis' bundled Panda MJCF -- the same robot model.

Interactive controls (mirrors `--env.interactive_ik=true` + the G/R keys):
  arrows  - move EE target N/S/E/W           k / j   - up / down
  n / m   - yaw                              u / i   - pitch
  , / .   - roll                             g       - toggle gripper open/close (grasp)
  \\       - reset scene                       esc     - quit

Keys are chosen to avoid the viewer's built-in shortcuts (A C D F F11 H L O P R S V W Z).
"""

import argparse
import os

import numpy as np

import genesis as gs
import genesis.utils.geom as gu
from genesis.vis.keybindings import Key, KeyAction, Keybind

DELTA_POS = 0.003
DELTA_ROT = 0.02

ASSET_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu", action="store_true", help="run on CPU instead of GPU")
    parser.add_argument(
        "--coup_type",
        type=str,
        default="two_way_soft_constraint",
        choices=["two_way_soft_constraint", "external_articulation"],
    )
    parser.add_argument(
        "--screenshot",
        type=int,
        default=0,
        metavar="N",
        help="headless: step N times, save a PNG to assets/shirt_pick.png, then exit",
    )
    args = parser.parse_args()
    headless = args.screenshot > 0

    gs.init(backend=gs.cpu if args.cpu else gs.gpu, logging_level="info")

    scene = gs.Scene(
        sim_options=gs.options.SimOptions(dt=0.02),
        coupler_options=gs.options.IPCCouplerOptions(
            constraint_strength_translation=100.0,
            constraint_strength_rotation=100.0,
            n_linesearch_iterations=8,
            linesearch_report_energy=False,
            newton_tolerance=1e-1,
            newton_translation_tolerance=1,
            newton_semi_implicit_enable=False,  # avoid time-stealing artifact
            linear_system_tolerance=1e-3,
            contact_enable=True,
            enable_rigid_rigid_contact=True,
            contact_d_hat=0.001,
            contact_resistance=1e7,
        ),
        viewer_options=gs.options.ViewerOptions(
            camera_pos=(1.6, -1.4, 1.3),
            camera_lookat=(0.45, 0.0, 0.15),
            camera_fov=40,
        ),
        show_viewer=not headless,
    )

    cam = None
    if headless:
        cam = scene.add_camera(res=(960, 720), pos=(1.8, -1.2, 1.3), lookat=(0.45, 0.0, 0.15), fov=40)

    # Ground plane (IPC requires plane geoms to be 'ipc_only')
    scene.add_entity(gs.morphs.Plane(), material=gs.materials.Rigid(coup_type="ipc_only"))

    # Franka Panda -- same robot model as the IsaacLab scene (bundled MJCF).
    franka_material_kwargs = dict(coup_type=args.coup_type)
    if args.coup_type == "two_way_soft_constraint":
        franka_material_kwargs["coup_links"] = ("left_finger", "right_finger")
    franka = scene.add_entity(
        gs.morphs.MJCF(
            file="xml/franka_emika_panda/panda_non_overlap.xml",
            pos=(0.0, 0.0, 0.0),  # IsaacLab robot base origin
        ),
        material=gs.materials.Rigid(**franka_material_kwargs),
    )

    # Shirt cloth -- reused Newton/IsaacLab `unisex_shirt` asset. The OBJ vertices ARE
    # the exact initial nodal positions dumped from the running IsaacLab demo
    # (robot-relative world coords, robot at origin), so position + orientation +
    # initial shape match exactly: centroid (0.50, -0.02, 0.16), upright/puffed shirt
    # in front of the robot. Hence pos=(0,0,0), euler=(0,0,0).
    # thickness=0.0003 keeps IPC's contact shell (2x thickness) below the garment's
    # ~1 mm front/back panel spacing so the cloth starts intersection-free.
    scene.add_entity(
        morph=gs.morphs.Mesh(
            file=os.path.join(ASSET_DIR, "unisex_shirt.obj"),
            pos=(-0.05, 0.0, 0.0),
            euler=(0, 0, 0),
        ),
        material=gs.materials.FEM.Cloth(
            E=6e4,
            nu=0.49,
            rho=200,
            thickness=0.0003,
            bending_stiffness=10.0,
            friction_mu=0.5,
        ),
        surface=gs.surfaces.Plastic(color=(0.2, 0.2, 0.8, 1.0)),
    )

    motor_dofs_idx = slice(0, 7)
    finger_dofs_idx = slice(7, 9)
    ee_link = franka.get_link("hand")

    # Initial EE target: the exact reaching pose hardcoded in the IsaacLab
    # interactive_ik demo. IsaacLab stores the quat in Warp xyzw order
    # (0.7140, -0.6664, -0.0916, 0.1943); Genesis gu uses wxyz, so reorder it.
    target_init_pos = np.array([0.6802, 0.0836, 0.3713], dtype=gs.np_float)
    target_init_quat = np.array([0.1943, 0.7140, -0.6664, -0.0916], dtype=gs.np_float)
    target_init_quat /= np.linalg.norm(target_init_quat)
    target_pos, target_quat = target_init_pos.copy(), target_init_quat.copy()

    scene.build()

    # ---- Control stiffness (PD position-control gains) ----------------------
    # Genesis force law per dof: tau = kp*(target - q) - kv*qd.
    # Arm joints (motor_dofs_idx = joints 1-7). The MJCF default gains are
    # (4500, 4500, 3500, 3500, 2000, 2000, 2000); these explicit values are a
    # stiffer example (closer to IsaacLab's high-PD AVBD arm). Raise toward ~1e6
    # for a very stiff arm, or lower for a more compliant one. kv ~ kp/10 keeps it
    # roughly critically damped.
    # arm_kp = np.array([1e5] * 7, dtype=gs.np_float)
    # arm_kv = arm_kp / 100.0
    # franka.set_dofs_kp(arm_kp, dofs_idx_local=motor_dofs_idx)
    # franka.set_dofs_kv(arm_kv, dofs_idx_local=motor_dofs_idx)

    # Fingers (motor_dofs_idx = finger joints): keep softer so the grasp complies
    # with the cloth instead of crushing it.
    franka.set_dofs_kp(500.0, dofs_idx_local=finger_dofs_idx)
    franka.set_dofs_kv(50.0, dofs_idx_local=finger_dofs_idx)

    if args.coup_type != "external_articulation":
        qpos = franka.inverse_kinematics(
            link=ee_link,
            pos=target_pos,
            quat=target_quat,
            dofs_idx_local=motor_dofs_idx,
            respect_joint_limit=True,
            max_step_size=10.0,
        )
        franka.set_qpos(qpos)
        franka.control_dofs_position(qpos)

    if headless:
        for _ in range(args.screenshot):
            franka.control_dofs_position(
                franka.inverse_kinematics(link=ee_link, pos=target_pos, quat=target_quat, dofs_idx_local=motor_dofs_idx)[
                    motor_dofs_idx
                ],
                motor_dofs_idx,
            )
            scene.step()
        out = os.path.join(ASSET_DIR, "shirt_pick.png")
        rgb, _, _, _ = cam.render()
        from PIL import Image

        Image.fromarray(rgb).save(out)
        gs.logger.info(f"Saved screenshot to {out}")
        return

    target_ik = scene.draw_debug_frame(
        T=gu.trans_quat_to_T(target_pos, target_quat),
        axis_length=0.15,
        origin_size=0.01,
        axis_radius=0.007,
    )
    scene.viewer.update(force=True)

    if scene.viewer is None:
        gs.logger.warning("Viewer is not active. Keyboard input requires the Genesis viewer.")
        return

    gripper_close = np.array(False, dtype=gs.np_bool)
    is_running = True

    def move(dpos_xyz):
        target_pos[:] += dpos_xyz

    def rotate(axis_idx, delta):
        delta_xyz = np.zeros(3, dtype=gs.np_float)
        delta_xyz[axis_idx] = delta
        delta_quat = gu.xyz_to_quat(delta_xyz)
        target_quat[:] = gu.transform_quat_by_quat(target_quat, delta_quat)

    def reset_scene():
        # Full reset like IsaacLab's R key: restore cloth + robot to build-time
        # state, then put the arm back at the initial EE target and open the gripper.
        scene.reset()
        target_pos[:], target_quat[:] = target_init_pos, target_init_quat
        pose = gu.trans_quat_to_T(target_pos, target_quat)
        scene.update_debug_objects((target_ik,), (pose,))
        qpos = franka.inverse_kinematics(link=ee_link, pos=target_pos, quat=target_quat, dofs_idx_local=motor_dofs_idx)
        franka.set_qpos(qpos)
        franka.control_dofs_position(qpos[motor_dofs_idx], dofs_idx_local=motor_dofs_idx)
        gripper_close[()] = False

    def toggle_gripper():
        # Flip open/closed once per key press, mirroring the IsaacLab demo's G key.
        gripper_close[()] = not bool(gripper_close[()])

    def stop():
        nonlocal is_running
        is_running = False

    scene.viewer.register_keybinds(
        Keybind("move_forward", Key.UP, KeyAction.HOLD, callback=move, args=((-DELTA_POS, 0, 0),)),
        Keybind("move_back", Key.DOWN, KeyAction.HOLD, callback=move, args=((DELTA_POS, 0, 0),)),
        Keybind("move_left", Key.LEFT, KeyAction.HOLD, callback=move, args=((0, -DELTA_POS, 0),)),
        Keybind("move_right", Key.RIGHT, KeyAction.HOLD, callback=move, args=((0, DELTA_POS, 0),)),
        Keybind("move_up", Key.K, KeyAction.HOLD, callback=move, args=((0, 0, DELTA_POS),)),
        Keybind("move_down", Key.J, KeyAction.HOLD, callback=move, args=((0, 0, -DELTA_POS),)),
        Keybind("yaw_left", Key.N, KeyAction.HOLD, callback=rotate, args=(2, DELTA_ROT)),
        Keybind("yaw_right", Key.M, KeyAction.HOLD, callback=rotate, args=(2, -DELTA_ROT)),
        Keybind("pitch_up", Key.U, KeyAction.HOLD, callback=rotate, args=(1, DELTA_ROT)),
        Keybind("pitch_down", Key.I, KeyAction.HOLD, callback=rotate, args=(1, -DELTA_ROT)),
        Keybind("roll_left", Key.COMMA, KeyAction.HOLD, callback=rotate, args=(0, DELTA_ROT)),
        Keybind("roll_right", Key.PERIOD, KeyAction.HOLD, callback=rotate, args=(0, -DELTA_ROT)),
        Keybind("reset_scene", Key.BACKSLASH, KeyAction.RELEASE, callback=reset_scene),
        Keybind("toggle_gripper", Key.G, KeyAction.PRESS, callback=toggle_gripper),
        Keybind("quit", Key.ESCAPE, KeyAction.RELEASE, callback=stop),
        overwrite=True,
    )

    try:
        while is_running and scene.viewer.is_alive():
            pose = gu.trans_quat_to_T(target_pos, target_quat)
            scene.update_debug_objects((target_ik,), (pose,))

            qpos = franka.inverse_kinematics(
                link=ee_link, pos=target_pos, quat=target_quat, dofs_idx_local=motor_dofs_idx
            )
            franka.control_dofs_position(qpos[motor_dofs_idx], motor_dofs_idx)

            if gripper_close[()]:
                franka.control_dofs_position(-0.03, dofs_idx_local=finger_dofs_idx)
            else:
                franka.control_dofs_position(0.04, dofs_idx_local=finger_dofs_idx)

            scene.step()

            if "PYTEST_VERSION" in os.environ:
                break
    except KeyboardInterrupt:
        gs.logger.info("Simulation interrupted, exiting.")
    finally:
        gs.logger.info("Simulation finished.")


if __name__ == "__main__":
    main()
