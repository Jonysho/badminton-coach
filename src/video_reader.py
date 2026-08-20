#!/usr/bin/env python3
"""
Badminton Coach - Step 1: Video Reader Foundation

This module demonstrates how to:
1. Open a video file using OpenCV (cv2.VideoCapture).
2. Extract and print video metadata (dimensions, FPS, frame count, duration).
3. Read the video frame-by-frame in a loop.
4. Display frames in an interactive window with quit functionality ('q' key).
5. Properly release system resources upon completion.

Usage:
    python src/video_reader.py --video path/to/your/video.mp4
"""

import argparse
import os
import sys

# Try importing OpenCV and provide a friendly error message if missing
try:
    import cv2
except ImportError:
    print("Error: OpenCV (opencv-python) is not installed.")
    print("Please install it using: pip install -r requirements.txt")
    sys.exit(1)


def get_video_metadata(cap: cv2.VideoCapture, file_path: str) -> dict:
    """
    Extracts key metadata from an opened OpenCV VideoCapture object.

    OpenCV reads properties from the video header file using cap.get(PROPERTY_ID).

    Args:
        cap (cv2.VideoCapture): An opened VideoCapture instance.
        file_path (str): Path to the video file.

    Returns:
        dict: Dictionary containing video properties.
    """
    # cv2.CAP_PROP_FRAME_WIDTH: Width of the frames in the video stream (pixels)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))

    # cv2.CAP_PROP_FRAME_HEIGHT: Height of the frames in the video stream (pixels)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # cv2.CAP_PROP_FPS: Frame rate (frames per second)
    fps = cap.get(cv2.CAP_PROP_FPS)

    # cv2.CAP_PROP_FRAME_COUNT: Total number of frames in the video file
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Calculate estimated duration in seconds
    # Avoid division by zero if FPS is reported as 0 by a corrupt header
    duration_sec = total_frames / fps if fps > 0 else 0.0

    return {
        "filename": os.path.basename(file_path),
        "filepath": file_path,
        "width": width,
        "height": height,
        "fps": fps,
        "total_frames": total_frames,
        "duration_sec": duration_sec,
    }


def print_metadata(metadata: dict) -> None:
    """
    Prints video metadata formatted nicely in the terminal.

    Args:
        metadata (dict): Dictionary of metadata retrieved from get_video_metadata.
    """
    duration_min = int(metadata["duration_sec"] // 60)
    duration_rem_sec = metadata["duration_sec"] % 60

    print("\n" + "=" * 45)
    print("         BADMINTON COACH - VIDEO METADATA        ")
    print("=" * 45)
    print(f" Filename:          {metadata['filename']}")
    print(f" Resolution:        {metadata['width']} x {metadata['height']} pixels")
    print(f" Frame Rate (FPS):  {metadata['fps']:.2f}")
    print(f" Total Frames:      {metadata['total_frames']}")
    print(f" Duration:          {metadata['duration_sec']:.2f} seconds ({duration_min}m {duration_rem_sec:.1f}s)")
    print("=" * 45 + "\n")


def read_and_display_video(video_path: str) -> None:
    """
    Opens a video file, displays metadata, and plays frames one-by-one.

    Args:
        video_path (str): Path to the local video file.
    """
    # 1. Graceful error handling: Check if the file exists on disk
    if not os.path.exists(video_path):
        print(f"Error: Video file '{video_path}' does not exist.")
        print("Please check the path and try again.")
        return

    # 2. Open the video file using OpenCV's VideoCapture class
    # cv2.VideoCapture initializes a decoder engine for reading video frames.
    cap = cv2.VideoCapture(video_path)

    # 3. Verify that OpenCV successfully opened the video file/codec
    if not cap.isOpened():
        print(f"Error: OpenCV could not open video file '{video_path}'.")
        print("The file may be corrupted or in an unsupported format/codec.")
        return

    try:
        # 4. Extract and print video metadata
        metadata = get_video_metadata(cap, video_path)
        print_metadata(metadata)

        # Calculate playback delay per frame in milliseconds to match natural video speed
        # For example, 30 FPS -> ~33 ms delay per frame
        fps = metadata["fps"]
        delay_ms = max(1, int(1000 / fps)) if fps > 0 else 30

        window_name = f"Badminton Coach - Step 1 ({metadata['filename']})"
        print("Press 'q' in the video window at any time to exit playback.\n")

        frame_index = 0

        # 5. Loop frame-by-frame until video ends or user interrupts
        while True:
            # cap.read() decodes and returns the next frame:
            # - ret (bool): True if frame was successfully read, False if end of video or error
            # - frame (numpy.ndarray): The pixel data of the frame (Height x Width x 3 BGR channels)
            ret, frame = cap.read()

            # If ret is False, we have reached the end of the file or encountered a read error
            if not ret:
                print(f"Reached end of video (processed {frame_index} frames).")
                break

            frame_index += 1

            # 6. Display the current frame in an OpenCV GUI window
            # OpenCV stores colors in BGR (Blue, Green, Red) format by default.
            cv2.imshow(window_name, frame)

            # 7. Wait for keypress: cv2.waitKey(delay_ms) pauses execution for delay_ms milliseconds.
            # & 0xFF masks the integer key code to work consistently across platforms (e.g. macOS/Linux/Windows).
            # ord('q') returns the ASCII value of character 'q'.
            key = cv2.waitKey(delay_ms) & 0xFF
            if key == ord('q'):
                print(f"User stopped playback at frame {frame_index}/{metadata['total_frames']}.")
                break

    finally:
        # 8. Clean up system resources:
        # cap.release() closes the file stream and releases hardware/software decoding locks.
        cap.release()
        # cv2.destroyAllWindows() closes all OpenCV GUI display windows created by cv2.imshow.
        cv2.destroyAllWindows()
        print("Video capture released and display windows closed.")


def main():
    """Parses command line arguments and initiates video processing."""
    parser = argparse.ArgumentParser(
        description="Badminton Coach - Step 1: Load and display video frame-by-frame."
    )
    parser.add_argument(
        "-v", "--video",
        type=str,
        required=True,
        help="Path to the video file (e.g. data/raw/sample.mp4)"
    )

    args = parser.parse_args()
    read_and_display_video(args.video)


if __name__ == "__main__":
    main()
