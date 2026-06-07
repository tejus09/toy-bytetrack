import cv2
import tqdm
import argparse
import numpy as np
from ultralytics import YOLO
import supervision as sv

# Import our custom tracker
from tracker.byte_tracker import BYTETracker

def get_color_for_track(track_id, color_cache={}):
    """Generate a distinct color for each track_id using HSV color space"""
    if track_id not in color_cache:
        # Use HSV to generate evenly distributed colors
        # Hue ranges from 0-179 in OpenCV, we'll use different hues for each track
        hue = (track_id * 137) % 180  # 137 is a prime number for better distribution
        saturation = 255
        value = 255
        hsv_color = np.uint8([[[hue, saturation, value]]])
        bgr_color = cv2.cvtColor(hsv_color, cv2.COLOR_HSV2BGR)[0][0]
        color_cache[track_id] = tuple(map(int, bgr_color))
    return color_cache[track_id]

def parse_args():
    parser = argparse.ArgumentParser(description="Toy ByteTrack Implementation")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Path to YOLO model")
    parser.add_argument("--output", type=str, default="output_tracking.avi", help="Path to output video (optional)")
    # ByteTrack parameters
    parser.add_argument("--track_thresh", type=float, default=0.5, help="High conf threshold")
    parser.add_argument("--track_buffer", type=int, default=30, help="Frames to keep lost tracks")
    parser.add_argument("--match_thresh", type=float, default=0.8, help="IoU threshold for matching")
    parser.add_argument("--det_thresh", type=float, default=0.25, help="Detection threshold")
    return parser.parse_args()

def main():
    args = parse_args()

    # 1. Initialize YOLO
    model = YOLO(args.model)
    print(f"Loaded model: {args.model}")

    # 2. Initialize OUR Custom ByteTracker
    tracker = BYTETracker(
        track_thresh=args.track_thresh,
        track_buffer=args.track_buffer,
        match_thresh=args.match_thresh,
        det_thresh=args.det_thresh
    )

    # 3. Setup Video Reading
    video_info = sv.VideoInfo.from_video_path(args.video)
    frames_generator = sv.get_video_frames_generator(args.video)
    print(f"Video Info: {video_info}")

    # Setup Video Writer
    writer = None
    if args.output:
        if args.output.endswith('.avi'):
            fourcc = cv2.VideoWriter_fourcc(*'MJPG')
        else:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.output, fourcc, video_info.fps, video_info.resolution_wh)
        print(f"Saving tracking output to {args.output}")

    # 4. Processing Loop
    cv2.namedWindow("ToyByteTrack", cv2.WINDOW_NORMAL)
    color_cache = {}   # Cache colors for consistent track coloring
    track_trails = {}  # track_id -> list of (cx, cy) centers

    for frame in tqdm.tqdm(frames_generator, total=video_info.total_frames):
        # --- A. Run Detection (The Eyes) ---
        results = model(frame, verbose=False, conf=args.det_thresh)[0]

        detections = results.boxes.data.cpu().numpy() # [x1, y1, x2, y2, conf, cls_id]
        
        if len(detections) > 0:
            boxes = detections[:, :4]
            scores = detections[:, 4]
            class_ids = detections[:, 5].astype(int)
        else:
            boxes = np.empty((0, 4))
            scores = np.empty((0,))
            class_ids = np.empty((0,))

        # --- B. Update Tracker (The Brain) ---
        # This is where the magic happens
        online_tracks = tracker.update(boxes, scores, class_ids)

        # --- C. Visualization ---
        annotated_frame = frame.copy()

        # Update trails and draw per-track boxes, centers and IDs
        max_trail_len = 30  # tune this if you want longer/shorter trails
        for t in online_tracks:
            # Get the bounding box from the Track object (Kalman predicted)
            tlbr = t.xyxy
            tid = t.track_id

            # Compute center point of the bounding box
            cx = int((tlbr[0] + tlbr[2]) / 2.0)
            cy = int((tlbr[1] + tlbr[3]) / 2.0)

            # Append center to this track's trail
            if tid not in track_trails:
                track_trails[tid] = []
            track_trails[tid].append((cx, cy))
            if len(track_trails[tid]) > max_trail_len:
                track_trails[tid] = track_trails[tid][-max_trail_len:]

            # Get unique color for this track
            color = get_color_for_track(tid, color_cache)

            # Draw Box
            cv2.rectangle(
                annotated_frame,
                (int(tlbr[0]), int(tlbr[1])),
                (int(tlbr[2]), int(tlbr[3])),
                color, 2
            )

            # Draw center point
            cv2.circle(
                annotated_frame,
                (cx, cy),
                3,
                color,
                -1
            )

            # Draw ID with same color
            cv2.putText(
                annotated_frame,
                f"ID: {tid}",
                (int(tlbr[0]), int(tlbr[1]) - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6, color, 2
            )

        # Draw trails for all active track_ids with gradient fade
        for tid, points in track_trails.items():
            if len(points) < 2:
                continue
            base_color = get_color_for_track(tid, color_cache)
            num_points = len(points)
            
            # Draw trail segments with gradient fade (newer = brighter, older = fainter)
            for i in range(len(points) - 1):
                # Calculate fade factor: 1.0 (newest) to 0.2 (oldest)
                fade_factor = 0.2 + 0.8 * (i + 1) / num_points
                
                # Apply fade to color
                faded_color = tuple(int(c * fade_factor) for c in base_color)
                
                # Thickness also fades: 2 (newest) to 1 (oldest)
                thickness = max(1, int(2 * fade_factor))
                
                # Draw line segment
                pt1 = tuple(map(int, points[i]))
                pt2 = tuple(map(int, points[i + 1]))
                cv2.line(annotated_frame, pt1, pt2, faded_color, thickness)

        if writer is not None:
            writer.write(annotated_frame)

        cv2.imshow("ToyByteTrack", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()