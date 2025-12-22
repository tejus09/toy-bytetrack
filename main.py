import cv2
import tqdm
import argparse
import numpy as np
from ultralytics import YOLO
import supervision as sv

# Import our custom tracker
from tracker.byte_tracker import BYTETracker

def parse_args():
    parser = argparse.ArgumentParser(description="Toy ByteTrack Implementation")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Path to YOLO model")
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

    # 4. Processing Loop
    cv2.namedWindow("ToyByteTrack", cv2.WINDOW_NORMAL)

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
        
        for t in online_tracks:
            # Get the bounding box from the Track object (Kalman predicted)
            tlbr = t.xyxy
            tid = t.track_id
            
            # Draw Box
            cv2.rectangle(
                annotated_frame, 
                (int(tlbr[0]), int(tlbr[1])), 
                (int(tlbr[2]), int(tlbr[3])), 
                (0, 255, 0), 2
            )
            
            # Draw ID
            cv2.putText(
                annotated_frame, 
                f"ID: {tid}", 
                (int(tlbr[0]), int(tlbr[1]) - 10), 
                cv2.FONT_HERSHEY_SIMPLEX, 
                0.6, (0, 255, 0), 2
            )

        cv2.imshow("ToyByteTrack", annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()