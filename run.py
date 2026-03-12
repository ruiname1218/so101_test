#!/usr/bin/env python

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from lerobot.model.kinematics import RobotKinematics
from lerobot.processor import RobotProcessorPipeline
from lerobot.processor.converters import (
    robot_action_observation_to_transition,
    transition_to_robot_action,
)
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
from lerobot.robots.so_follower.robot_kinematic_processor import (
    EEBoundsAndSafety,
    InverseKinematicsEEToJoints,
)
from lerobot.utils.rotation import Rotation


PLAN_PROMPT_TEMPLATE = """You are the planning model for a real SO101 robot arm.
Look at the current image and output exactly one compact JSON object.
Return no markdown and no explanation.

Required schema:
{{"plan": [{{"dx": float, "dy": float, "dz": float, "gripper_delta": float}}]}}

Rules:
- plan is a short sequence of tiny end-effector motion deltas.
- Positive dx means move forward.
- Positive dy means move left.
- Positive dz means move up.
- gripper_delta is positive to open and negative to close.
- First approach and center on the target before attempting to close the gripper.
- If the scene is unclear or unsafe, return only zeros.
- Keep motion conservative and small.
- Never output values outside [-{axis_step_limit_m:.3f}, {axis_step_limit_m:.3f}] for dx, dy, dz.
- Never output values outside [-{gripper_step_limit:.1f}, {gripper_step_limit:.1f}] for gripper_delta.
- Do not output more than the requested number of steps.
"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--camera-path", default="/dev/video0")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=360)
    parser.add_argument("--port", default="/dev/ttyACM0")
    parser.add_argument("--id", default="my_so101_follower")
    parser.add_argument(
        "--urdf-path",
        default="/home/rui/lerobot/external/SO101/so101_new_calib.urdf",
    )
    parser.add_argument("--action-model", default="gemini-3.1-flash-lite-preview")
    parser.add_argument(
        "--instruction",
        default="Move to grasp and securely hold the Rubik's Cube. Return zero motion if the cube is unclear or the scene looks unsafe.",
    )
    parser.add_argument("--interval-s", type=float, default=0.8)
    parser.add_argument("--settle-s", type=float, default=0.1)
    parser.add_argument("--max-steps", type=int, default=60)
    parser.add_argument("--plan-steps", type=int, default=8)
    parser.add_argument("--max-relative-target-deg", type=float, default=8.0)
    parser.add_argument("--max-ee-step-m", type=float, default=0.05)
    parser.add_argument("--axis-step-limit-m", type=float, default=0.01)
    parser.add_argument("--gripper-step-limit", type=float, default=5.0)
    parser.add_argument(
        "--workspace-min",
        default="-0.50,-0.50,-0.10",
        help="Comma-separated xyz minimum workspace bounds in meters.",
    )
    parser.add_argument(
        "--workspace-max",
        default="0.60,0.50,0.60",
        help="Comma-separated xyz maximum workspace bounds in meters.",
    )
    parser.add_argument("--stiff-p", type=int, default=32)
    parser.add_argument("--stiff-motors", default="shoulder_lift,elbow_flex,wrist_flex")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--keep-torque-on-exit", action="store_true")
    parser.add_argument("--run-until-complete", action="store_true")
    return parser.parse_args()


def parse_xyz_triplet(value: str, name: str) -> list[float]:
    parts = [item.strip() for item in value.split(",")]
    if len(parts) != 3:
        raise ValueError(f"{name} must contain exactly 3 comma-separated values.")
    try:
        return [float(item) for item in parts]
    except ValueError as exc:
        raise ValueError(f"{name} must contain only numeric values.") from exc


def load_gemini_client():
    if not os.environ.get("GEMINI_API_KEY"):
        bashrc = Path("/home/rui/.bashrc")
        if bashrc.exists():
            for line in bashrc.read_text().splitlines():
                line = line.strip()
                if line.startswith("export GEMINI_API_KEY="):
                    os.environ["GEMINI_API_KEY"] = line.split("=", 1)[1].strip().strip("'").strip('"')
                    break

    try:
        from google import genai
    except ImportError as exc:
        raise ImportError("Install google-genai with `pip install google-genai pillow`.") from exc

    if not os.environ.get("GEMINI_API_KEY"):
        raise EnvironmentError("Set GEMINI_API_KEY before running this script.")

    return genai.Client()


def open_camera(camera_path: str, width: int, height: int) -> cv2.VideoCapture:
    candidates: list[tuple[Any, int]] = [
        (camera_path, cv2.CAP_V4L2),
        (camera_path, cv2.CAP_ANY),
    ]
    if camera_path.isdigit():
        index = int(camera_path)
        candidates = [(index, cv2.CAP_V4L2), (index, cv2.CAP_ANY)] + candidates

    for source, backend in candidates:
        cap = cv2.VideoCapture(source, backend)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if cap.isOpened():
            return cap
        cap.release()

    raise RuntimeError(f"Failed to open camera at {camera_path}")


def capture_frame(
    cap: cv2.VideoCapture, camera_path: str, width: int, height: int, retries: int = 5
) -> tuple[np.ndarray, cv2.VideoCapture]:
    for attempt in range(retries):
        ok, frame_bgr = cap.read()
        if ok:
            return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), cap

        time.sleep(0.2)
        if attempt == 1:
            cap.release()
            cap = open_camera(camera_path, width, height)

    raise RuntimeError("Failed to read a frame from the camera after retries.")


def to_pil_image(frame_rgb: np.ndarray):
    try:
        from PIL import Image
    except ImportError as exc:
        raise ImportError("Install Pillow with `pip install pillow`.") from exc

    return Image.fromarray(frame_rgb)


def extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if "```" in text:
        chunks = [chunk.strip() for chunk in text.split("```") if chunk.strip()]
        for chunk in chunks:
            if chunk.startswith("{"):
                text = chunk
                break
            if "\n{" in chunk:
                text = chunk[chunk.index("{") :]
                break

    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end < start:
        raise ValueError(f"No JSON object found in response: {text!r}")

    return json.loads(text[start : end + 1])


def request_json(client, model: str, contents: list[Any]) -> dict[str, Any]:
    response = client.models.generate_content(model=model, contents=contents)
    text = response.text or ""
    return extract_json(text)


def clamp_command(command: dict[str, Any], axis_step_limit_m: float, gripper_step_limit: float) -> dict[str, float]:
    def to_float(name: str, default: float = 0.0) -> float:
        try:
            return float(command.get(name, default))
        except (TypeError, ValueError):
            return default

    return {
        "dx": float(np.clip(to_float("dx"), -axis_step_limit_m, axis_step_limit_m)),
        "dy": float(np.clip(to_float("dy"), -axis_step_limit_m, axis_step_limit_m)),
        "dz": float(np.clip(to_float("dz"), -axis_step_limit_m, axis_step_limit_m)),
        "gripper_delta": float(np.clip(to_float("gripper_delta"), -gripper_step_limit, gripper_step_limit)),
    }


def clamp_plan(
    response_obj: dict[str, Any], axis_step_limit_m: float, gripper_step_limit: float, plan_steps: int
) -> list[dict[str, float]]:
    raw_plan = response_obj.get("plan", [])
    if not isinstance(raw_plan, list):
        raw_plan = []

    plan: list[dict[str, float]] = []
    for item in raw_plan[:plan_steps]:
        if not isinstance(item, dict):
            item = {}
        plan.append(clamp_command(item, axis_step_limit_m, gripper_step_limit))

    if not plan:
        plan = [{"dx": 0.0, "dy": 0.0, "dz": 0.0, "gripper_delta": 0.0}]

    return plan


def request_action_plan(
    client,
    model: str,
    image,
    instruction: str,
    plan_steps: int,
    axis_step_limit_m: float,
    gripper_step_limit: float,
) -> list[dict[str, float]]:
    prompt = PLAN_PROMPT_TEMPLATE.format(
        axis_step_limit_m=axis_step_limit_m,
        gripper_step_limit=gripper_step_limit,
    )
    prompt += f"\nRequested plan length: {plan_steps}\nUser instruction: {instruction}"
    return clamp_plan(
        request_json(client, model, [image, prompt]),
        axis_step_limit_m,
        gripper_step_limit,
        plan_steps,
    )


def round_state_value(value: float) -> float:
    return float(round(float(value), 4))


def get_robot_state(robot, kinematics) -> dict[str, float]:
    obs = robot.get_observation()
    motor_names = list(robot.bus.motors.keys())
    joints_deg = [obs[f"{name}.pos"] for name in motor_names]
    ee_pose = kinematics.forward_kinematics(joints_deg)
    return {
        "ee_x": round_state_value(ee_pose[0, 3]),
        "ee_y": round_state_value(ee_pose[1, 3]),
        "ee_z": round_state_value(ee_pose[2, 3]),
        "gripper_pos": round_state_value(obs["gripper.pos"]),
    }


def diff_states(before_state: dict[str, float], after_state: dict[str, float]) -> dict[str, float]:
    return {
        "ee_dx": round_state_value(after_state["ee_x"] - before_state["ee_x"]),
        "ee_dy": round_state_value(after_state["ee_y"] - before_state["ee_y"]),
        "ee_dz": round_state_value(after_state["ee_z"] - before_state["ee_z"]),
        "gripper_d": round_state_value(after_state["gripper_pos"] - before_state["gripper_pos"]),
    }


def execute_step(
    robot,
    kinematics,
    ee_to_joints,
    command: dict[str, float],
    settle_s: float,
) -> dict[str, Any]:
    before_state = get_robot_state(robot, kinematics)
    obs = robot.get_observation()
    motor_names = list(robot.bus.motors.keys())
    joints_deg = [obs[f"{name}.pos"] for name in motor_names]
    ee_pose = kinematics.forward_kinematics(joints_deg)
    ee_rotvec = Rotation.from_matrix(ee_pose[:3, :3]).as_rotvec()
    gripper_pos = float(np.clip(obs["gripper.pos"] + command["gripper_delta"], 0.0, 100.0))

    target_pos = ee_pose[:3, 3].copy()
    target_pos[0] += command["dx"]
    target_pos[1] += command["dy"]
    target_pos[2] += command["dz"]

    ee_action = {
        "ee.x": float(target_pos[0]),
        "ee.y": float(target_pos[1]),
        "ee.z": float(target_pos[2]),
        "ee.wx": float(ee_rotvec[0]),
        "ee.wy": float(ee_rotvec[1]),
        "ee.wz": float(ee_rotvec[2]),
        "ee.gripper_pos": gripper_pos,
    }
    joint_action = ee_to_joints((ee_action, obs))
    sent = robot.send_action(joint_action)
    if settle_s > 0:
        time.sleep(settle_s)
    after_state = get_robot_state(robot, kinematics)
    return {
        "sent": sent,
        "before_state": before_state,
        "after_state": after_state,
        "observed_delta": diff_states(before_state, after_state),
    }


def damp_command_for_retry(command: dict[str, float]) -> dict[str, float]:
    return {
        "dx": command["dx"] * 0.5,
        "dy": command["dy"] * 0.5,
        "dz": command["dz"] * 0.5,
        "gripper_delta": command["gripper_delta"] * 0.5,
    }


def make_robot_and_pipeline(args: argparse.Namespace):
    workspace_min = parse_xyz_triplet(args.workspace_min, "workspace_min")
    workspace_max = parse_xyz_triplet(args.workspace_max, "workspace_max")

    robot = SO101Follower(
        SO101FollowerConfig(
            port=args.port,
            id=args.id,
            use_degrees=True,
            max_relative_target=args.max_relative_target_deg,
            disable_torque_on_disconnect=not args.keep_torque_on_exit,
        )
    )

    kinematics = RobotKinematics(
        urdf_path=args.urdf_path,
        target_frame_name="gripper_frame_link",
        joint_names=list(robot.bus.motors.keys()),
    )

    ee_to_joints = RobotProcessorPipeline(
        [
            EEBoundsAndSafety(
                end_effector_bounds={"min": workspace_min, "max": workspace_max},
                max_ee_step_m=args.max_ee_step_m,
            ),
            InverseKinematicsEEToJoints(
                kinematics=kinematics,
                motor_names=list(robot.bus.motors.keys()),
                initial_guess_current_joints=True,
            ),
        ],
        to_transition=robot_action_observation_to_transition,
        to_output=transition_to_robot_action,
    )
    return robot, kinematics, ee_to_joints


def main() -> None:
    args = parse_args()
    client = load_gemini_client()
    cap = open_camera(args.camera_path, args.camera_width, args.camera_height)

    robot = None
    kinematics = None
    ee_to_joints = None

    try:
        if args.execute:
            robot, kinematics, ee_to_joints = make_robot_and_pipeline(args)
            robot.connect()
            stiff_motors = [m.strip() for m in args.stiff_motors.split(",") if m.strip()]
            for motor in stiff_motors:
                robot.bus.write("P_Coefficient", motor, args.stiff_p)

        step_idx = 0
        consecutive_failures = 0

        while args.run_until_complete or step_idx < args.max_steps:
            frame_rgb, cap = capture_frame(cap, args.camera_path, args.camera_width, args.camera_height)
            image = to_pil_image(frame_rgb)
            plan = request_action_plan(
                client,
                args.action_model,
                image,
                args.instruction,
                args.plan_steps,
                args.axis_step_limit_m,
                args.gripper_step_limit,
            )

            for command in plan:
                if not args.run_until_complete and step_idx >= args.max_steps:
                    break

                print(
                    json.dumps(
                        {
                            "phase": "action",
                            "step": step_idx + 1,
                            "command": command,
                            "execute": args.execute,
                        },
                        ensure_ascii=True,
                    ),
                    flush=True,
                )

                if args.execute:
                    assert robot is not None
                    assert kinematics is not None
                    assert ee_to_joints is not None
                    try:
                        result = execute_step(
                            robot,
                            kinematics,
                            ee_to_joints,
                            command,
                            args.settle_s,
                        )
                        consecutive_failures = 0
                        print(
                            json.dumps(
                                {
                                    "phase": "action_result",
                                    "step": step_idx + 1,
                                    "sent": result["sent"],
                                    "observed_delta": result["observed_delta"],
                                },
                                ensure_ascii=True,
                            ),
                            flush=True,
                        )
                    except Exception as exc:
                        consecutive_failures += 1
                        retry_command = damp_command_for_retry(command)
                        print(
                            json.dumps(
                                {
                                    "phase": "action_result",
                                    "step": step_idx + 1,
                                    "status": "retry_after_failure",
                                    "error": str(exc),
                                    "retry_command": retry_command,
                                    "failures": consecutive_failures,
                                },
                                ensure_ascii=True,
                            ),
                            flush=True,
                        )
                        try:
                            result = execute_step(
                                robot,
                                kinematics,
                                ee_to_joints,
                                retry_command,
                                args.settle_s,
                            )
                            consecutive_failures = 0
                            print(
                                json.dumps(
                                    {
                                        "phase": "action_result",
                                        "step": step_idx + 1,
                                        "retry_sent": result["sent"],
                                        "observed_delta": result["observed_delta"],
                                    },
                                    ensure_ascii=True,
                                ),
                                flush=True,
                            )
                        except Exception as retry_exc:
                            print(
                                json.dumps(
                                    {
                                        "phase": "task",
                                        "status": "stopped",
                                        "reason": "ik_or_safety_failure",
                                        "error": str(retry_exc),
                                    },
                                    ensure_ascii=True,
                                ),
                                flush=True,
                            )
                            return

                step_idx += 1
                time.sleep(args.interval_s)

            if args.run_until_complete:
                continue
            if step_idx >= args.max_steps:
                break
    finally:
        cap.release()
        if robot is not None:
            robot.disconnect()


if __name__ == "__main__":
    main()
