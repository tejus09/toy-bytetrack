import numpy as np
from tracker.strack import STrack, TrackState
from tracker import matching
from typing import List

class BYTETracker:
    def __init__(self, track_thresh=0.5, track_buffer=30, match_thresh=0.8, det_thresh=0.25):
        self.track_thresh = track_thresh # Threshold for High Conf Detections
        self.track_buffer = track_buffer # Frames to keep a lost track alive
        self.match_thresh = match_thresh # Threshold for IoU Matching

        # We have to maintain 3 kind of tracks
        ## 1. Active Tracks (tracked_stracks)
        ## 2. Lost Tracks (lost_stracks)
        ## 3. Removed Tracks (removed_stracks)
        
        self.tracked_stracks = [] # Active Tracks
        self.lost_stracks = [] # Lost Tracks (Buffered)
        self.removed_stracks = [] # History (Optional)

        self.frame_id = 0 # Frame ID Counter
        self.det_thresh = track_thresh + 0.1 # Slightly higher to start a NEW track

    def update(self, boxes : np.ndarray, scores : np.ndarray, class_ids : np.ndarray) -> List[STrack]:
        """
        Update the tracker with new detections from a single frame.
        boxes: np.array of shape(N, 4) in XYXY format
        scores: np.array of shape(N,)
        class_ids: np.array of shape(N,)
        """
        self.frame_id += 1

        # STEP 1: SPLIT DETECTIONS (HIGH vs LOW CONF)
        activated_stracks = []
        refind_stracks = []
        lost_stracks = []
        removed_stracks = []

        # Convert XYXY (Top-Left, Bottom-Right) to TLWH (Top-Left, Width, Height)
        # Strack expects them in TLWH format.
        if len(boxes) > 0:
            tlwhs = boxes.copy()
            tlwhs[:, 2:] = tlwhs[:, 2:] - tlwhs[:, :2]
        else:
            tlwhs = np.array([])
        
        # Create STrack objects for all the detections
        high_conf_detections = []
        low_conf_detections = []

        for i, tlwh in enumerate(tlwhs):
            score = scores[i]
            class_id = class_ids[i]

            if score >= self.track_thresh:
                high_conf_detections.append(STrack(tlwh=tlwh, score=score, class_id=class_id, det_thresh=self.det_thresh))
            else:
                low_conf_detections.append(STrack(tlwh=tlwh, score=score, class_id=class_id, det_thresh=self.det_thresh))
        
        # STEP 2: PREDICT NEXT STATE (KALMAN FILTER)
        # Combine active tracks + lost tracks
        strack_pool = self.tracked_stracks + self.lost_stracks

        # Predict the positions for the strack pool using Kalman Filter
        for track in strack_pool:
            track.predict()

        # STEP 3: FIRST MATCHING (HIGH CONF DETECTIONS)
        # Compute IoU distances
        dists = matching.iou_distance(strack_pool, high_conf_detections)

        # Solve the Matching Problem (Hungarian Algorithm)
        # matches: pair of (track_idx, detection_idx)
        # u_track: indices of tracks with no match
        # u_detection: indices of detections with no match
        matches, u_track, u_detection1 = matching.linear_assignment(dists, thresh=self.match_thresh)

        # Process the Matches
        for track_idx, det_idx in matches:
            track = strack_pool[track_idx]
            det = high_conf_detections[det_idx]

            if track.state == TrackState.Tracked:
                track.update(det, self.frame_id)
                activated_stracks.append(track)
            else: 
                # If track was Lost, we reactivate it and append in refind_stracks
                track.update(det, self.frame_id)
                refind_stracks.append(track)
        
        # STEP 4: SECOND MATCHING (LOW CONF DETECTIONS)
        # We'll try to match the u_track with low conf detections in this step
        # Need to filter out u_track with state Tracked(We dont want to match Lost track with low conf detection)
        r_tracked_stracks = [strack_pool[idx] for idx in u_track if strack_pool[idx].state == TrackState.Tracked]

        dists = matching.iou_distance(r_tracked_stracks, low_conf_detections)
        matches, u_track, u_detection2 = matching.linear_assignment(dists, thresh=0.5) # Loose `match_thresh` in 2nd matching step

        # Process the Matches
        for track_idx, det_idx in matches:
            track = r_tracked_stracks[track_idx]
            det = low_conf_detections[det_idx]

            track.update(det, self.frame_id)
            activated_stracks.append(track)
        
        # STEP 5: HANDLE LOST TRACKS
        for track_idx in u_track:
            track = r_tracked_stracks[track_idx]
            track.state = TrackState.Lost
            lost_stracks.append(track)
        
        # STEP 6: INITIALIZE NEW TRACKS
        # The High Conf Detection that were unmatched in STEP 3 will start new tracks
        for det_idx in u_detection1:
            det = high_conf_detections[det_idx]
            if det.score > self.det_thresh:
                det.activate(self.frame_id)
                activated_stracks.append(det)
        
        # STEP 7: CLEAN UP & UPDATE TRACKS
        # Update self.tracked_stracks
        self.tracked_stracks = [t for t in self.tracked_stracks if t.state == TrackState.Tracked]
        self.tracked_stracks = matching.joint_stracks(self.tracked_stracks, activated_stracks)
        self.tracked_stracks = matching.joint_stracks(self.tracked_stracks, refind_stracks)

        # Update self.lost_stracks
        self.lost_stracks = matching.sub_stracks(self.lost_stracks, self.tracked_stracks)
        self.lost_stracks.extend(lost_stracks)
        self.lost_stracks = matching.sub_stracks(self.lost_stracks, self.removed_stracks)

        # Remove Duplicates (Active vs Lost)
        self.tracked_stracks, self.lost_stracks = matching.remove_duplicate_stracks(self.tracked_stracks, self.lost_stracks)

        # Remove the tracks that are lost for more than `self.track_buffer` frames
        final_lost = []
        for track in self.lost_stracks:
            if self.frame_id - track.frame_id > self.track_buffer:
                self.removed_stracks.append(track)
            else:
                final_lost.append(track)
        self.lost_stracks = final_lost

        # Return only the active tracks for visualization
        return [track for track in self.tracked_stracks if track.is_activated]


            
            











        

        
