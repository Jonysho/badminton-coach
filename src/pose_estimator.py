#!/usr/bin/env python3
"""
Badminton Coach - Step 2: MediaPipe Pose Estimation

This module demonstrates how to:
1. Initialize MediaPipe Pose estimator for human body tracking.
2. Convert video frames from BGR (OpenCV format) to RGB (MediaPipe format).
3. Extract 33 3D body pose landmarks frame-by-frame.
4. Convert normalized landmark coordinates (0.0 to 1.0) into actual image pixel coordinates.
5. Draw the estimated human skeleton overlay onto video frames in real time.

Usage:
    python src/pose_estimator.py --video data/raw/smash.mp4
"""

import argparse
import os
import sys

# Import OpenCV
try:
    import cv2
except ImportError:
    print("Error: OpenCV (opencv-python) is not installed.")
    print("Please run: pip install -r requirements.txt")
    sys.exit(1)

# Import MediaPipe
try:
    import mediapipe as mp
except ImportError:
    print("Error: MediaPipe is not installed.")
    print("Please run: pip install -r requirements.txt")
    sys.exit(1)


class BadmintonPoseEstimator:
    """
    Handles MediaPipe Pose detection, landmark extraction, and skeleton rendering.
    """

    def __init__(self, min_detection_confidence=0.5, min_tracking_confidence=0.5):
        """
        Initializes the MediaPipe Pose model.

        Args:
            min_detection_confidence (float): Minimum confidence threshold (0.0-1.0) for initial pose detection.
            min_tracking_confidence (float): Minimum confidence threshold (0.0-1.0) for tracking across frames.
        """
        # MediaPipe solution modules
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        # Instantiate Pose detector:
        # - static_image_mode=False: Optimizes for video streams by tracking landmarks across frames
        #   rather than re-detecting from scratch on every single frame.
        # - model_complexity=1: Balanced model (0 = lite, 1 = full, 2 = heavy/accurate).
        # - min_detection_confidence & min_tracking_confidence: Control sensitivity vs false positives.
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

        # Dictionary mapping human-readable landmark names to MediaPipe landmark enum IDs
        self.KEY_BADMINTON_JOINTS = {
            "R_Shoulder": self.mp_pose.PoseLandmark.RIGHT_SHOULDER,
            "R_Elbow": self.mp_pose.PoseLandmark.RIGHT_ELBOW,
            "R_Wrist": self.mp_pose.PoseLandmark.RIGHT_WRIST,
            "R_Hip": self.mp_pose.PoseLandmark.RIGHT_HIP,
            "R_Knee": self.mp_pose.PoseLandmark.RIGHT_KNEE,
            "R_Ankle": self.mp_pose.PoseLandmark.RIGHT_ANKLE,
            "L_Shoulder": self.mp_pose.PoseLandmark.LEFT_SHOULDER,
            "L_Elbow": self.mp_pose.PoseLandmark.LEFT_ELBOW,
            "L_Wrist": self.mp_pose.PoseLandmark.LEFT_WRIST,
            "L_Hip": self.mp_pose.PoseLandmark.LEFT_HIP,
            "L_Knee": self.mp_pose.PoseLandmark.LEFT_KNEE,
            "L_Ankle": self.mp_pose.PoseLandmark.LEFT_ANKLE,
        }

    def process_frame(self, frame):
        """
        Processes a single BGR OpenCV frame through MediaPipe Pose.

        Args:
            frame (np.ndarray): Input frame in BGR format (height x width x 3).

        Returns:
            tuple: (annotated_frame, results)
                - annotated_frame: Copy of input frame with skeleton connections drawn.
                - results: MediaPipe pose processing results containing .pose_landmarks.
        """
        # Step 1: MediaPipe requires RGB image inputs. OpenCV reads images in BGR format.
        # We must convert BGR -> RGB before passing the frame to MediaPipe.
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Performance optimization: Mark image as non-writable to pass by reference (faster)
        rgb_frame.flags.writeable = False

        # Step 2: Pass frame to MediaPipe Pose model for feature extraction
        results = self.pose.process(rgb_frame)

        # Create a copy of original BGR frame to draw annotations on
        annotated_frame = frame.copy()

        # Step 3: Draw skeleton overlay if pose landmarks were detected
        if results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                annotated_frame,
                results.pose_landmarks,
                self.mp_pose.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style(),
            )

        return annotated_frame, results

    def extract_landmark_pixel_coords(self, results, width, height):
        """
        Converts MediaPipe's normalized landmark coordinates (0.0 to 1.0) into actual frame pixel values (X, Y).

        Args:
            results: MediaPipe Pose detection output object.
            width (int): Frame width in pixels.
            height (int): Frame height in pixels.

        Returns:
            dict: Key joint names mapped to dictionary of {'px_x', 'px_y', 'z', 'visibility'}.
        """
        if not results.pose_landmarks:
            return {}

        landmarks = results.pose_landmarks.landmark
        pixel_coords = {}

        for joint_name, landmark_enum in self.KEY_BADMINTON_JOINTS.items():
            lm = landmarks[landmark_enum.value]

            # MediaPipe returns x, y in normalized space [0.0, 1.0].
            # Multiply x by width and y by height to get real pixel coordinates on screen.
            px_x = int(lm.x * width)
            px_y = int(lm.y * height)

            pixel_coords[joint_name] = {
                "px_x": px_x,
                "px_y": px_y,
                "z": lm.z,  # Relative depth estimate (origin at hip center)
                "visibility": lm.visibility,  # Confidence score (0.0 = occluded, 1.0 = clearly visible)
            }

        return pixel_coords

    def close(self):
        """Releases MediaPipe resources."""
        self.pose.close()


def process_video_with_pose(video_path: str):
    """
    Loads video file, processes each frame with MediaPipe Pose, and renders live skeleton.
    """
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' does not exist.")
        return

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print(f"Error: OpenCV could not open video file '{video_path}'.")
        return

    # Read video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    delay_ms = max(1, int(1000 / fps)) if fps > 0 else 30

    filename = os.path.basename(video_path)

    print("\n" + "=" * 55)
    print("      BADMINTON COACH - STEP 2: MEDIAPIPE POSE       ")
    print("=" * 55)
    print(f" Video File:        {filename}")
    print(f" Resolution:        {width} x {height} pixels")
    print(f" Total Frames:      {total_frames}")
    print(" Active Tracking:   33 Human Body Pose Landmarks")
    print(" Press 'q' in the video window to quit playback.")
    print("=" * 55 + "\n")

    # Instantiate Pose Estimator helper
    estimator = BadmintonPoseEstimator()

    frame_count = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print(f"End of video stream reached ({frame_count} frames processed).")
                break

            frame_count += 1

            # Process frame through MediaPipe Pose
            annotated_frame, results = estimator.process_frame(frame)

            # Extract pixel coordinates of key joints
            joint_coords = estimator.extract_landmark_pixel_coords(results, width, height)

            # Display HUD (Heads Up Display) overlay on frame with current frame number & tracking status
            has_pose = "Pose: DETECTED" if results.pose_landmarks else "Pose: SEARCHING"
            color = (0, 255, 0) if results.pose_landmarks else (0, 0, 255)

            # Draw status text onto video frame
            cv2.putText(
                annotated_frame,
                f"Frame: {frame_count}/{total_frames} | {has_pose}",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                color,
                2,
                cv2.LINE_AA,
            )

            # If Right Elbow is tracked, print live coordinates to terminal periodically
            if "R_Elbow" in joint_coords and frame_count % 15 == 0:
                r_elbow = joint_coords["R_Elbow"]
                r_wrist = joint_coords["R_Wrist"]
                print(
                    f"[Frame {frame_count:04d}] R_Elbow: ({r_elbow['px_x']:4d}, {r_elbow['px_y']:4d}) | "
                    f"R_Wrist: ({r_wrist['px_x']:4d}, {r_wrist['px_y']:4d}) | "
                    f"Visibility: {r_elbow['visibility']:.2f}"
                )

            # Show annotated frame in OpenCV GUI window
            window_name = f"Badminton Coach - Step 2 Pose Tracking ({filename})"
            cv2.imshow(window_name, annotated_frame)

            # Check for quit key 'q'
            key = cv2.waitKey(delay_ms) & 0xFF
            if key == ord('q'):
                print(f"\nUser terminated playback at frame {frame_count}/{total_frames}.")
                break

    finally:
        estimator.close()
        cap.release()
        cv2.destroyAllWindows()
        print("MediaPipe Pose session closed, video capture released, and windows destroyed.\n")


def main():
    parser = argparse.ArgumentParser(
        description="Badminton Coach - Step 2: MediaPipe Pose Estimation & Skeleton Tracking."
    )
    parser.add_argument(
        "-v", "--video",
        type=str,
        required=True,
        help="Path to input video file (e.g. data/raw/smash.mp4)"
    )

    args = parser.parse_args()
    process_video_with_pose(args.video)


if __name__ == "__main__":
    main()
