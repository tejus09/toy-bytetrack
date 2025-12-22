# Single Track Class for ByteTrack
from typing import List, Any
import numpy as np
from tracker.kalman_filter import KalmanFilter

class TrackState:
    New = 0
    Tracked = 1
    Lost = 2
    Removed = 3

class STrack:
    # Shared Kalman Filter (one instance to handle the math for all)
    shared_kalman = KalmanFilter()

    # Global ID counter
    _count = 0

    # STrack constructor Initialization
    def __init__(self, tlwh: List[float], score: float, class_id: Any, det_thresh: float):
        # Basic Info
        self._tlwh = np.array(tlwh, dtype=np.float32)
        self.score = score # Detection confidence
        self.class_id = class_id # Detection label

        # Kalman State ( Mean and Covariance )
        self.mean = None 
        self.covariance = None

        # Tracking State
        self.is_activated = False
        self.track_id = 0
        self.state = TrackState.New
        self.frame_id = 0
        self.start_frame = 0

    @staticmethod
    def tlwh_to_xyah(tlwh: List[float]) -> np.ndarray:
        """
        Convert bounding box to Kalman format: 
        (center_x, center_y, aspect_ratio, height)
        """
        res = np.asarray(tlwh, dtype=np.float32)
        res[:2] += res[2:] / 2
        res[2] /= res[3]
        return res
    
    @property
    def tlwh(self) -> np.ndarray:
        """
        Get current position in TLWH format.
        If we are tracking, we return the Kalman prediction.
        If we are just a detection, we return the raw box.
        """
        if self.mean is None:
            return self._tlwh.copy()

        # Convert Kalman State (center_x, center_y, aspect_ratio, height) -> (top left x, top left y, width, height)
        res = self.mean[:4].copy()
        res[2] *= res[3] # w = aspect_ratio * h
        res[:2] -= res[2:] / 2 # top left x, y = center x, y - w / 2, h / 2
        return res        

    @property
    def xyxy(self) -> np.ndarray:
        """Convert bounding box from TLWH -> TLBR(XYXY) format."""
        res = self.tlwh.copy()
        res[2:] += res[:2]
        return res
    
    def activate(self, frame_id: int) -> None:
        """Start a New Track."""
        self.track_id = self.next_id()

        # Initialize Kalman Filter State for the detection
        self.mean, self.covariance = self.shared_kalman.initiate(self.tlwh_to_xyah(self._tlwh))

        # Modify the track state
        self.state = TrackState.Tracked
        self.is_activated = True
        self.frame_id = frame_id
        self.start_frame = frame_id

    def predict(self) -> None:
        """Predict the next state of object using Kalman Filter."""
        if self.state != TrackState.Tracked:
            mean_state = self.mean.copy()
            mean_state[7] = 0 # Set velocity to 0 if lost
        else:
            mean_state = self.mean
        
        self.mean, self.covariance = self.shared_kalman.predict(mean_state, self.covariance)

    def update(self, new_track: 'STrack', frame_id: int) -> None:
        """
        Update the track with a new matched detection
        new_track: The STrack object representing the new detection.
        """
        self.frame_id = frame_id

        # Use the Kalamn Filter to combine Prediction + Measurement
        self.mean, self.covariance = self.shared_kalman.update(self.mean, self.covariance, self.tlwh_to_xyah(new_track.tlwh))

        self.state = TrackState.Tracked
        self.score = new_track.score
        self.is_activated = True

    @classmethod
    def next_id(cls):
        cls._count += 1
        return cls._count
    

    
