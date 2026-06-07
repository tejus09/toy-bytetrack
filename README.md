# 🎯 Toy ByteTrack: Real-Time Multi-Object Tracking Pipeline

A clean, self-contained Python implementation of the state-of-the-art **ByteTrack** multi-object tracking (MOT) algorithm integrated with **YOLOv8** and **supervision**. This project features Kalman Filter state estimation, Hungarian matching, trail-tracking visualizations, and robust video writing support.

---

## 🎥 Demo Video

Here is the tracking pipeline in action, showing the real-time detections, bounding boxes, target track IDs, and gradient fade trails:

<p align="center">
  <img src="assets/demo.gif" alt="Toy ByteTrack Demo" width="800">
</p>

---

## 🧠 The Problem & ByteTrack's Solution

### 1. The Occlusion and Low-Confidence Dilemma
*   **The Problem:** Traditional trackers (like SORT or DeepSORT) set a hard detection threshold (e.g., `0.5` or `0.6`). Detections below this threshold are immediately discarded. However, when an object is partially occluded, blurry, or far away, its detection confidence drops. Discarding these boxes causes trackers to lose target identities, leading to fragmented paths and high ID switches.
*   **The Solution:** **ByteTrack (BYTE: Bounding Box Association in Tracking)**. ByteTrack does not throw away low-confidence boxes. It splits detections into high-confidence and low-confidence pools, associating them in two distinct stages.

### 2. Double-Association Pipeline (How it Works)
1.  **First Association (High Confidence):** We match high-confidence detections (e.g., $>0.5$ score) with existing tracks using **Hungarian matching** based on **Intersection over Union (IoU)** overlap.
2.  **Second Association (Low Confidence):** For tracks that remain unmatched after the first stage (likely because the object got occluded or blurry), we attempt to match them with the low-confidence detections (e.g., $0.1$ to $0.5$ score). This simple second step recovers lost tracks with high precision.

### 3. Kalman Filter State Tracking
*   To predict where an object will move in the next frame, we model its state (position and velocity) using a **Kalman Filter**. By predicting the target bounding box beforehand, the tracker handles rapid movement and frame gaps smoothly.

---

## 🚀 Key Features

*   **Custom ByteTrack Engine:** Fully implemented in NumPy and Python (`tracker/byte_tracker.py`).
*   **Motion Prediction:** Dynamic Kalman Filter updates for 8-state bounding box tracking.
*   **Gradient Trail Visualization:** Renders color-coded, fade-out trails showing the exact historical path of each tracked object.
*   **Robust Video Output:** Dynamically saves tracked frames to standard `.avi` using the stable `MJPG` codec, or `.mp4` format depending on input.

---

## 🛠️ Installation

1.  **Clone the Repository:**
    ```bash
    git clone https://github.com/tejus09/toy-bytetrack.git
    cd toy-bytetrack
    ```

2.  **Create and Activate a Virtual Environment:**
    ```bash
    python3 -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

---

## 💻 Usage

Run the tracking pipeline on the sample walking video included in the repository:

### 1. Run and Save Tracking Output (Default)
By default, the script processes `assets/people-walking.mp4` and writes the tracked output to `output_tracking.avi`:
```bash
python main.py --video assets/people-walking.mp4
```

### 2. Custom Model & Output Path
Run the tracker using a custom YOLO weights file and save to a specific path:
```bash
python main.py --video assets/people-walking.mp4 --model yolov8n.pt --output tracking_demo.mp4
```

---

## ⚙️ Configuration Arguments

| Argument | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `--video` | `str` | *Required* | Path to input video file |
| `--model` | `str` | `yolov8n.pt` | Path to YOLO model weight file |
| `--output` | `str` | `output_tracking.avi` | Path to save processed tracking output |
| `--track_thresh` | `float` | `0.5` | High-confidence matching threshold |
| `--track_buffer` | `int` | `30` | Number of frames to keep lost tracks in memory |
| `--match_thresh` | `float` | `0.8` | IoU match threshold for Hungarian assignment |
| `--det_thresh` | `float` | `0.25` | Detector minimum confidence threshold |

---

## 🎨 Visualizations & System Logic

### 1. ByteTrack Association Logic Diagram
Visualizes the dual-association logic of the tracker: matching high-confidence boxes first, then matching remaining unmatched tracks with low-confidence boxes to handle occluded and blurry targets.

<p align="center">
  <img src="assets/ByteTrackAssociation.png" alt="ByteTrack Association Logic Diagram" width="800">
</p>

### 2. Kalman Filter Tracking Loop
Illustrates the continuous state estimation loop: using motion models to predict future positions, and correcting predictions with new camera detections.

<p align="center">
  <img src="assets/KalmanFilter.png" alt="Kalman Filter Tracking Loop" width="800">
</p>

---

## 📄 License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
