import numpy as np
from scipy.optimize import linear_sum_assignment

def iou_distance(atracks, btracks):
    """
    Compute cost based on IoU
    :param atracks: list[STrack] (Predicted positions)
    :param btracks: list[STrack] (New Detections)
    :return: cost_matrix (len(atracks), len(btracks))
    """
    if (len(atracks) == 0 or len(btracks) == 0):
        return np.zeros((len(atracks), len(btracks)), dtype=np.float32)

    # Extract boxes (TLBR format is easier for IoU)
    atlbrs = [track.xyxy for track in atracks]
    btlbrs = [track.xyxy for track in btracks]
    
    _ious = ious(atlbrs, btlbrs)
    cost_matrix = 1 - _ious
    
    return cost_matrix

def ious(atlbrs, btlbrs):
    """
    Compute cost based on IoU
    :param atlbrs: list[tlbr] | np.ndarray
    :param btlbrs: list[tlbr] | np.ndarray
    :return: iou_matrix
    """
    atlbrs = np.asarray(atlbrs, dtype=np.float32)
    btlbrs = np.asarray(btlbrs, dtype=np.float32)

    if len(atlbrs) == 0 or len(btlbrs) == 0:
        return np.zeros((len(atlbrs), len(btlbrs)), dtype=np.float32)

    # Calculate areas
    areas_a = (atlbrs[:, 2] - atlbrs[:, 0]) * (atlbrs[:, 3] - atlbrs[:, 1])
    areas_b = (btlbrs[:, 2] - btlbrs[:, 0]) * (btlbrs[:, 3] - btlbrs[:, 1])

    # Expansion for broadcasting
    # A: (N, 4) -> (N, 1, 4)
    # B: (M, 4) -> (1, M, 4)
    ua = np.expand_dims(atlbrs, 1)
    ub = np.expand_dims(btlbrs, 0)

    # Intersection coordinates
    xx1 = np.maximum(ua[..., 0], ub[..., 0])
    yy1 = np.maximum(ua[..., 1], ub[..., 1])
    xx2 = np.minimum(ua[..., 2], ub[..., 2])
    yy2 = np.minimum(ua[..., 3], ub[..., 3])

    # Intersection Area
    w = np.maximum(0.0, xx2 - xx1)
    h = np.maximum(0.0, yy2 - yy1)
    intersection = w * h

    # Union Area
    union = areas_a[:, None] + areas_b[None, :] - intersection

    return intersection / union

def linear_assignment(cost_matrix, thresh):
    """
    Solve the Linear Assignment Problem (Hungarian Algorithm)
    """
    if cost_matrix.size == 0:
        return np.empty((0, 2), dtype=int), np.array(range(cost_matrix.shape[0])), np.array(range(cost_matrix.shape[1]))

    # Scipy's linear_sum_assignment solves min cost
    x, y = linear_sum_assignment(cost_matrix)
    matches = np.asarray([x, y]).T

    # Filter out low quality matches (distance too high / IoU too low)
    unmatched_a = []
    unmatched_b = []
    
    matches_list = []
    
    for i in range(len(matches)):
        idx_a, idx_b = matches[i]
        # If cost > threshold (meaning IoU < 1-thresh), reject
        if cost_matrix[idx_a, idx_b] > thresh:
            unmatched_a.append(idx_a)
            unmatched_b.append(idx_b)
        else:
            matches_list.append(matches[i])
            
    # Add unmatched indices from original shapes
    for i in range(cost_matrix.shape[0]):
        if i not in matches[:, 0]:
            unmatched_a.append(i)
            
    for i in range(cost_matrix.shape[1]):
        if i not in matches[:, 1]:
            unmatched_b.append(i)

    return np.asarray(matches_list), np.array(unmatched_a), np.array(unmatched_b)

def joint_stracks(tlista, tlistb):
    """
    Combine two lists of tracks, ensuring no duplicate track_ids.
    """
    exists = {}
    res = []
    for t in tlista:
        exists[t.track_id] = 1
        res.append(t)
    for t in tlistb:
        tid = t.track_id
        if not exists.get(tid, 0):
            exists[tid] = 1
            res.append(t)
    return res

def sub_stracks(tlista, tlistb):
    """
    Subtract tlistb from tlista (return a - b) based on track_id.
    """
    stracks = {}
    for t in tlista:
        stracks[t.track_id] = t
    for t in tlistb:
        tid = t.track_id
        if stracks.get(tid, 0):
            del stracks[tid]
    return list(stracks.values())

def remove_duplicate_stracks(stracksa, stracksb):
    # Simple pass-through for this toy version
    # In full version, it checks IoU between tracks to ensure we don't have 2 tracks on 1 object
    pdist = iou_distance(stracksa, stracksb)
    pairs = np.where(pdist < 0.15)
    dupa, dupb = list(pairs[0]), list(pairs[1])
    for a, b in zip(dupa, dupb):
        timep = stracksa[a].frame_id - stracksa[a].start_frame
        timeq = stracksb[b].frame_id - stracksb[b].start_frame
        if timep > timeq:
            dupb.append(b)
        else:
            dupa.append(a)
    res_a = [t for i, t in enumerate(stracksa) if not i in dupa]
    res_b = [t for i, t in enumerate(stracksb) if not i in dupb]
    return res_a, res_b