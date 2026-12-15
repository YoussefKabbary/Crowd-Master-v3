# -*- coding: utf-8 -*-
"""ByteTrack told how many frames passed between its updates.

The live app detects on every second to ninth frame, as fast as it keeps up.
ultralytics' ByteTrack assumes one frame between updates, which breaks fast
movers in two places:

- A confirmed track is predicted one frame ahead and trails the person by the
  frames skipped. predict_skipped() moves it the whole way.
- A new track is confirmed only when the next detection overlaps it, and it
  has no speed yet. A sprinter detected 7 times a second has moved most of a
  body width by then, so the track is never confirmed. On labelled footage,
  with the tracker run at 7 frames a second, the running flag caught 0 of the
  12 runners it caught 5 of when every frame was tracked.

GapAwareByteTrack keeps ByteTrack and changes only this: a new track may also
be confirmed by a detection of the same size within reach of a fast person in
the time that passed (MAX_SPEED), and it learns its speed from that step.
"""
from __future__ import annotations

import numpy as np
from ultralytics.trackers import track as _ul_track
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.trackers.utils import matching

TRACKER_TYPE = "bytetrack-gaps"


def predict_skipped(tracker, frames: int) -> None:
    """Move every track of an ultralytics ByteTrack-style tracker on by `frames`
    frames it was not shown: update() predicts only one.

    On the Berlin marathon clip, 45% of the steps of a near runner's track from
    one detection to the next ended it, the prediction trailing the runner by
    the frames skipped; predicted the whole way, 22-24%. The tracker's own
    frame count is left alone, so a lost track is still kept for as many
    detections as before.
    """
    n = int(frames)
    if n <= 0:
        return
    # What update() predicts: confirmed tracks and lost ones, once each.
    pool = {t.track_id: t for t in getattr(tracker, "tracked_stracks", ()) if t.is_activated}
    for t in getattr(tracker, "lost_stracks", ()):
        pool.setdefault(t.track_id, t)
    if not pool:
        return
    tracks = list(pool.values())
    for _ in range(n):
        tracker.multi_predict(tracks)


class GapAwareByteTrack(BYTETracker):
    MAX_SPEED = 4.0       # body heights a second: a sprint across the picture
    SAME_SIZE = 1.25      # heights further apart than this are not one person

    def __init__(self, args, frame_rate: int = 30):
        super().__init__(args)
        self.frames = 1   # frames since the previous update: set before each one
        self.fps = 25.0

    def update(self, results, img=None, feats=None, **kwargs):
        n = max(1, int(self.frames))
        predict_skipped(self, n - 1)
        # update() never predicts a track that is not confirmed yet. Predicted
        # over the frames since it was seen (it does not move: it has no speed),
        # its uncertainty grows the way the person could have moved, and the
        # update that confirms it learns the speed from the step.
        new = [t for t in self.tracked_stracks if not t.is_activated]
        for _ in range(n):
            self.multi_predict(new)
        try:
            return super().update(results, img, feats, **kwargs)
        finally:
            self.frames = 1

    def _unconfirmed_association(self, unconfirmed, u_detection, detections, activated, removed):
        detections = [detections[i] for i in u_detection]
        if not unconfirmed:
            return list(range(len(detections))), detections
        dists = self.get_dists(unconfirmed, detections)
        if len(detections):
            dists = np.minimum(dists, self.reach_cost(unconfirmed, detections))
        matches, u_unconfirmed, u_detection = matching.linear_assignment(dists, thresh=0.7)
        for itracked, idet in matches:
            unconfirmed[itracked].update(detections[idet], self.frame_id)
            activated.append(unconfirmed[itracked])
        for it in u_unconfirmed:
            track = unconfirmed[it]
            track.mark_removed()
            removed.append(track)
        return u_detection, detections

    def reach_cost(self, tracks, detections) -> np.ndarray:
        """Below the 0.7 that confirms for a detection of the same size within
        reach; 1 otherwise. Nearer costs less."""
        a = np.asarray([t.xywh for t in tracks], float).reshape(-1, 4)
        b = np.asarray([d.xywh for d in detections], float).reshape(-1, 4)
        ha, hb = a[:, None, 3], b[None, :, 3]
        reach = self.MAX_SPEED * (ha + hb) / 2 * max(1, int(self.frames)) / max(self.fps, 1e-6)
        dist = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
        same = np.maximum(ha, hb) <= self.SAME_SIZE * np.maximum(np.minimum(ha, hb), 1e-6)
        return np.where(same & (dist <= reach), 0.69 * dist / np.maximum(reach, 1e-6), 1.0)


_ul_track.TRACKER_MAP.setdefault(TRACKER_TYPE, GapAwareByteTrack)
