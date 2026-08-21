#!/usr/bin/env python3
"""
Badminton Coach - Shuttlecock & Contact Point Detection Module (V5 - macOS Cocoa Fix)

Fixes:
1. macOS OpenCV Cocoa Window Fix: Safely tracks debug window state without triggering cvGetPropVisible_COCOA errors.
2. Kinematic Contact Candidate: Uses Wrist Velocity Peak (V_max) + Elbow Extension (>115°) to select forward impact frame.

Usage:
    python src/contact_detector.py --video data/raw/2.mov
"""

import argparse
import json
import math
import os
import sys
import warnings

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
warnings.filterwarnings('ignore')

import cv2
import numpy as np

try:
    import mediapipe as mp
except ImportError:
    print("Error: MediaPipe is not installed. Run: pip install -r requirements.txt")
    sys.exit(1)


class ShuttlecockContactDetector:
    """
    Tracks human body pose and shuttlecock trajectory to determine impact frame.
    """

    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        self.prev_frame_gray = None

    def get_anthropometric_reach_roi(self, landmarks, width, height):
        if not landmarks:
            return None

        lm = landmarks.landmark
        l_shoulder = lm[self.mp_pose.PoseLandmark.LEFT_SHOULDER.value]
        r_shoulder = lm[self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
        l_hip = lm[self.mp_pose.PoseLandmark.LEFT_HIP.value]
        r_hip = lm[self.mp_pose.PoseLandmark.RIGHT_HIP.value]
        r_wrist = lm[self.mp_pose.PoseLandmark.RIGHT_WRIST.value]
        l_wrist = lm[self.mp_pose.PoseLandmark.LEFT_WRIST.value]

        sh_y = (l_shoulder.y + r_shoulder.y) / 2 * height
        hip_y = (l_hip.y + r_hip.y) / 2 * height
        torso_height = max(abs(hip_y - sh_y), 40.0)

        center_x = int((l_shoulder.x + r_shoulder.x) / 2 * width)

        highest_wrist_y = min(r_wrist.y, l_wrist.y) * height
        racket_reach_top_y = highest_wrist_y - (1.5 * torso_height)
        top_y = max(0, int(racket_reach_top_y))

        bottom_y = min(height, int(hip_y + 0.8 * torso_height))

        left_x = max(0, int(center_x - 2.0 * torso_height))
        right_x = min(width, int(center_x + 2.0 * torso_height))

        return (left_x, top_y, right_x, bottom_y, int(torso_height))

    def detect_shuttlecock(self, frame, roi_coords):
        if roi_coords is None:
            return None, None

        left_x, top_y, right_x, bottom_y, _ = roi_coords
        roi_frame = frame[top_y:bottom_y, left_x:right_x]

        if roi_frame.size == 0:
            return None, None

        gray = cv2.cvtColor(roi_frame, cv2.COLOR_BGR2GRAY)
        gray_blur = cv2.GaussianBlur(gray, (5, 5), 0)

        shuttle_centroid = None
        debug_mask = np.zeros_like(gray)

        mean_val, std_val = cv2.meanStdDev(gray_blur)
        bright_thresh = min(220, int(mean_val[0][0] + 1.1 * std_val[0][0]))
        _, bright_mask = cv2.threshold(gray_blur, bright_thresh, 255, cv2.THRESH_BINARY)

        if self.prev_frame_gray is not None and self.prev_frame_gray.shape == gray_blur.shape:
            frame_diff = cv2.absdiff(gray_blur, self.prev_frame_gray)
            _, motion_mask = cv2.threshold(frame_diff, 6, 255, cv2.THRESH_BINARY)

            combined_mask = cv2.bitwise_and(motion_mask, bright_mask)

            if cv2.countNonZero(combined_mask) < 3:
                combined_mask = motion_mask

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
            combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, kernel)
            combined_mask = cv2.dilate(combined_mask, kernel, iterations=1)
            debug_mask = combined_mask

            contours, _ = cv2.findContours(combined_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

            candidate_centroids = []
            for cnt in contours:
                area = cv2.contourArea(cnt)
                if 2 <= area <= 800:
                    M = cv2.moments(cnt)
                    if M["m00"] != 0:
                        cx = int(M["m10"] / M["m00"]) + left_x
                        cy = int(M["m01"] / M["m00"]) + top_y
                        candidate_centroids.append((cx, cy, area))

            if candidate_centroids:
                candidate_centroids.sort(key=lambda item: item[2], reverse=True)
                shuttle_centroid = (candidate_centroids[0][0], candidate_centroids[0][1])

        self.prev_frame_gray = gray_blur
        return shuttle_centroid, debug_mask

    def process_frame(self, frame):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False
        results = self.pose.process(rgb_frame)
        return results

    def close(self):
        self.pose.close()


def calculate_2d_angle(a, b, c):
    if not a or not b or not c:
        return 0.0
    ba = (a[0] - b[0], a[1] - b[1])
    bc = (c[0] - b[0], c[1] - b[1])
    dot = ba[0] * bc[0] + ba[1] * bc[1]
    mag1 = math.sqrt(ba[0] ** 2 + ba[1] ** 2)
    mag2 = math.sqrt(bc[0] ** 2 + bc[1] ** 2)
    if mag1 * mag2 == 0:
        return 0.0
    cos_angle = max(-1.0, min(1.0, dot / (mag1 * mag2)))
    return math.degrees(math.acos(cos_angle))


def run_contact_detection(video_path: str):
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' does not exist.")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error: Could not open video '{video_path}'.")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    delay_ms = max(1, int(1000 / fps)) if fps > 0 else 30

    detector = ShuttlecockContactDetector()

    print("Loading video frames and calculating kinematic velocity candidates...")
    frames_cache = []
    pose_results_cache = []
    wrist_data_cache = []
    elbow_angle_cache = []
    shuttle_data_cache = []
    distance_data_cache = []
    debug_masks_cache = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        results = detector.process_frame(frame)
        roi_coords = detector.get_anthropometric_reach_roi(results.pose_landmarks, width, height)
        shuttle_pos, debug_mask = detector.detect_shuttlecock(frame, roi_coords)

        wrist_pos = None
        elbow_angle = 0.0

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            rw = lm[detector.mp_pose.PoseLandmark.RIGHT_WRIST.value]
            re = lm[detector.mp_pose.PoseLandmark.RIGHT_ELBOW.value]
            rs = lm[detector.mp_pose.PoseLandmark.RIGHT_SHOULDER.value]

            wrist_pos = (int(rw.x * width), int(rw.y * height))
            elbow_pos = (int(re.x * width), int(re.y * height))
            shoulder_pos = (int(rs.x * width), int(rs.y * height))

            elbow_angle = calculate_2d_angle(shoulder_pos, elbow_pos, wrist_pos)

        dist = None
        if shuttle_pos and wrist_pos:
            dist = math.sqrt((shuttle_pos[0] - wrist_pos[0]) ** 2 + (shuttle_pos[1] - wrist_pos[1]) ** 2)

        frames_cache.append(frame)
        pose_results_cache.append(results)
        wrist_data_cache.append(wrist_pos)
        elbow_angle_cache.append(elbow_angle)
        shuttle_data_cache.append(shuttle_pos)
        distance_data_cache.append(dist)
        debug_masks_cache.append(debug_mask)

    cap.release()
    detector.close()

    total_frames = len(frames_cache)
    if total_frames == 0:
        print("Error: No frames could be read from video.")
        return

    # Calculate frame-to-frame wrist velocities
    wrist_velocities = [0.0]
    for i in range(1, total_frames):
        p1 = wrist_data_cache[i - 1]
        p2 = wrist_data_cache[i]
        if p1 and p2:
            v = math.sqrt((p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2)
            wrist_velocities.append(v)
        else:
            wrist_velocities.append(0.0)

    # Kinematic Candidate Selection
    valid_distances = [(idx, d) for idx, d in enumerate(distance_data_cache) if d is not None]
    if valid_distances:
        auto_contact_idx = min(valid_distances, key=lambda item: item[1])[0]
    else:
        kinematic_candidates = []
        for idx in range(1, total_frames - 1):
            if elbow_angle_cache[idx] > 115.0 and wrist_velocities[idx] > 10.0:
                kinematic_candidates.append((idx, wrist_velocities[idx]))

        if kinematic_candidates:
            auto_contact_idx = max(kinematic_candidates, key=lambda item: item[1])[0]
        else:
            auto_contact_idx = wrist_velocities.index(max(wrist_velocities))

    print("\n" + "=" * 65)
    print("  BADMINTON COACH - ANTHROPOMETRIC SHUTTLE & CONTACT DETECTOR  ")
    print("=" * 65)
    print(f" Total Frames Loaded:           {total_frames}")
    print(f" Auto-Detected Contact Candidate: Frame #{auto_contact_idx + 1}")
    print("\n CONTROLS:")
    print("  [SPACE]       : Pause / Play video toggle")
    print("  [d] / [Right] : Step forward 1 frame")
    print("  [a] / [Left]  : Step backward 1 frame")
    print("  [c]           : CONFIRM / MARK current frame as Contact Point")
    print("  [v]           : Toggle Computer Vision Mask Debug Window")
    print("  [q]           : Save contact data to JSON and exit")
    print("=" * 65 + "\n")

    current_idx = 0
    is_paused = False
    show_debug_mask = False
    mask_window_created = False
    confirmed_contact_idx = auto_contact_idx

    window_name = "Badminton Coach - Contact Point Detector"
    mask_window_name = "CV Motion Mask Debug"

    while True:
        current_idx = max(0, min(total_frames - 1, current_idx))

        frame = frames_cache[current_idx].copy()
        results = pose_results_cache[current_idx]
        wrist_pos = wrist_data_cache[current_idx]
        shuttle_pos = shuttle_data_cache[current_idx]
        dist = distance_data_cache[current_idx]
        elbow_angle = elbow_angle_cache[current_idx]
        wrist_vel = wrist_velocities[current_idx]

        if results.pose_landmarks:
            detector.mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                detector.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=detector.mp_drawing_styles.get_default_pose_landmarks_style(),
            )

        roi_coords = detector.get_anthropometric_reach_roi(results.pose_landmarks, width, height)
        if roi_coords:
            left_x, top_y, right_x, bottom_y, torso_h = roi_coords
            cv2.rectangle(frame, (left_x, top_y), (right_x, bottom_y), (255, 255, 0), 2)
            cv2.putText(
                frame,
                f"Dynamic Reach Zone (Torso H: {torso_h}px)",
                (left_x + 5, top_y + 20 if top_y > 30 else top_y + 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 0),
                1,
            )

        if shuttle_pos:
            cv2.circle(frame, shuttle_pos, 12, (0, 255, 0), 2)
            cv2.circle(frame, shuttle_pos, 3, (0, 255, 0), -1)
            cv2.putText(
                frame,
                "Tracked Shuttle",
                (shuttle_pos[0] + 15, shuttle_pos[1] - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2,
            )

        if shuttle_pos and wrist_pos:
            cv2.line(frame, shuttle_pos, wrist_pos, (0, 255, 255), 2)
            mid_x = (shuttle_pos[0] + wrist_pos[0]) // 2
            mid_y = (shuttle_pos[1] + wrist_pos[1]) // 2
            cv2.putText(
                frame,
                f"{dist:.1f}px",
                (mid_x + 5, mid_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 255),
                2,
            )

        if current_idx == confirmed_contact_idx:
            cv2.rectangle(frame, (0, 0), (width, 50), (0, 0, 255), -1)
            cv2.putText(
                frame,
                f"*** CONFIRMED CONTACT POINT (Frame #{current_idx + 1}/{total_frames}) ***",
                (20, 32),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 255),
                2,
            )

        pause_str = "[PAUSED]" if is_paused else "[PLAYING]"
        dist_str = f"{dist:.1f}px" if dist is not None else "N/A"
        shuttle_status = "DETECTED" if shuttle_pos else "SEARCHING"

        cv2.putText(
            frame,
            f"Frame: {current_idx + 1}/{total_frames} {pause_str} | Shuttle: {shuttle_status} | Wrist Vel: {wrist_vel:.1f}px | Elbow: {elbow_angle:.1f}deg",
            (20, height - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            2,
        )

        cv2.imshow(window_name, frame)

        # Handle debug mask window toggle safely on macOS Cocoa
        if show_debug_mask and debug_masks_cache[current_idx] is not None:
            cv2.imshow(mask_window_name, debug_masks_cache[current_idx])
            mask_window_created = True
        elif mask_window_created:
            try:
                cv2.destroyWindow(mask_window_name)
            except Exception:
                pass
            mask_window_created = False

        wait_time = 0 if is_paused else delay_ms
        key = cv2.waitKey(wait_time) & 0xFF

        if key == ord('q'):
            break
        elif key == 32:  # SPACEBAR
            is_paused = not is_paused
        elif key == ord('v'):
            show_debug_mask = not show_debug_mask
        elif key == ord('d') or key == 83:  # 'd' or Right Arrow
            is_paused = True
            current_idx = min(total_frames - 1, current_idx + 1)
        elif key == ord('a') or key == 81:  # 'a' or Left Arrow
            is_paused = True
            current_idx = max(0, current_idx - 1)
        elif key == ord('c'):
            confirmed_contact_idx = current_idx
            print(f"Confirmed Contact Point set to Frame #{confirmed_contact_idx + 1}!")
        else:
            if not is_paused:
                current_idx = (current_idx + 1) % total_frames

    cv2.destroyAllWindows()

    output_dir = os.path.join("data", "processed")
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, "contact_data.json")

    contact_info = {
        "video_filename": os.path.basename(video_path),
        "total_frames": total_frames,
        "auto_detected_contact_frame": auto_contact_idx + 1,
        "confirmed_contact_frame": confirmed_contact_idx + 1,
        "wrist_pixel_coords": wrist_data_cache[confirmed_contact_idx],
        "elbow_angle_deg": elbow_angle_cache[confirmed_contact_idx],
        "wrist_velocity_px": wrist_velocities[confirmed_contact_idx],
        "shuttle_pixel_coords": shuttle_data_cache[confirmed_contact_idx],
        "min_shuttle_wrist_distance_px": distance_data_cache[confirmed_contact_idx],
    }

    with open(json_path, "w") as f:
        json.dump(contact_info, f, indent=4)

    print(f"\nContact point data saved to '{json_path}'.")
    print(f"Confirmed Contact Frame: #{confirmed_contact_idx + 1}")


def main():
    parser = argparse.ArgumentParser(
        description="Badminton Coach - Kinematic & Shuttlecock Contact Detector."
    )
    parser.add_argument(
        "-v", "--video",
        type=str,
        required=True,
        help="Path to input video file (e.g. data/raw/2.mov)"
    )

    args = parser.parse_args()
    run_contact_detection(args.video)


if __name__ == "__main__":
    main()
