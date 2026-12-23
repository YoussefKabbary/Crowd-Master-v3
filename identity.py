# -*- coding: utf-8 -*-
"""Identity matching against a watchlist, gated on what the pixels can support.

The design problem this solves: face recognition, appearance re-identification
and gait all need different amounts of image detail, and a camera either
supplies that detail or it does not. Measured on a 640x360 CCTV clip in this
project, faces were 3.2 px between the eyes where reliable recognition needs
about 90 — a 28x shortfall no model can close. On a 4K camera at a doorway the
same scene would comfortably clear it.

So capability is measured per person, per frame, and the strongest method the
pixels actually support is the one that runs. Nothing is configured by hand and
nothing runs on detail it does not have.

    IOD  = inter-ocular distance in pixels, from pose keypoints
    H    = person bounding-box height in pixels

    face   IOD >= FACE_MIN_IOD (30)      identification
    reid   H   >= REID_MIN_H   (96)      "same person as before", not "who"
    gait   not used: measured, a walk's stride told people apart no better
           than chance (GaitBackend, tools/measure_gait.py)

A match is never an assertion. The engine produces candidates with scores for a
human to confirm or reject, records every decision, and takes no action itself.
That is a deliberate constraint: a false positive here means a person is flagged
as wanted, which is a different class of consequence from miscounting a crowd.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


def no_runtime_installs() -> None:
    """Stop Ultralytics installing packages while this system runs.

    Ultralytics 8.4.239 answers a missing optional package by pip-installing
    it into the running environment: asked for the ReID model through ONNX on
    a CUDA machine, it downloaded onnxruntime-gpu (150 MB). Measured here, the
    install then failed halfway — the running process held onnxruntime's DLLs —
    and left onnxruntime half CPU build, half GPU build. A security system must
    not change its own software while it runs. YOLO_AUTOINSTALL=true turns the
    behaviour back on for anyone who wants it.
    """
    if os.getenv("YOLO_AUTOINSTALL", "").strip().lower() == "true":
        return
    os.environ["YOLO_AUTOINSTALL"] = "false"
    for name in ("ultralytics.utils", "ultralytics.utils.checks"):
        mod = sys.modules.get(name)          # already imported: env is read once
        if mod is not None and hasattr(mod, "AUTOINSTALL"):
            mod.AUTOINSTALL = False


no_runtime_installs()


# ══════════════════════════════════════════════════════════════
#  CAPABILITY GATE
# ══════════════════════════════════════════════════════════════
class Capability:
    """Which identity methods the available pixels can support."""

    # px between the eyes for face identification. Measured, not assumed
    # (tools/measure_faces.py on ChokePoint, three cameras, 3,409 faces): from
    # 30 px every true match cleared the face threshold and ranked first; at
    # 20-25 px 94% did, at 15-20 px 81%. The 90 px this used to say is the
    # passport-photo standard, not what a current recogniser needs. 30 rather
    # than 25 is margin for what that footage lacks: blur, compression, night.
    FACE_MIN_IOD = 30.0
    FACE_WARN_IOD = 20.0    # below this, a third or more of true matches are missed
    REID_MIN_H = 96.0       # person height for a usable appearance embedding
    GAIT_MIN_H = 128.0      # person height for a usable silhouette
    GAIT_MIN_FRAMES = 25    # one walking cycle at ~25 fps
    CLOTH_MIN_H = 48.0      # person height for a usable clothing histogram

    # Strongest first. This orders methods by what a match licenses you to say,
    # not by what it costs to compute:
    #   face      "this is that person"
    #   reid      "this is the same body I saw before"
    #   clothing  "this is someone dressed the same, this session, this light"
    #   gait      corroboration only, never on its own
    ORDER = ("face", "reid", "clothing", "gait")

    __slots__ = ("iod", "height", "track_frames",
                 "face", "reid", "gait", "clothing")

    def __init__(self, iod: float, height: float, track_frames: int):
        self.iod = iod
        self.height = height
        self.track_frames = track_frames
        self.face = iod >= self.FACE_MIN_IOD
        self.reid = height >= self.REID_MIN_H
        self.gait = (height >= self.GAIT_MIN_H
                     and track_frames >= self.GAIT_MIN_FRAMES)
        self.clothing = height >= self.CLOTH_MIN_H

    @property
    def best(self) -> Optional[str]:
        """Strongest identification method the pixels support, or None.

        Clothing is deliberately excluded here: it says two crops look alike,
        which is a tracking aid, not an identification. methods() still offers
        it, so following a person between gates can use it.
        """
        if self.face:
            return "face"
        if self.reid:
            return "reid"
        if self.gait:
            return "gait"
        return None

    def methods(self) -> List[str]:
        """Every method the pixels support, strongest first."""
        return [m for m in self.ORDER if getattr(self, m, False)]

    def reason(self) -> str:
        """Why identification is not possible, in terms a person can act on."""
        if self.best:
            return ""
        if self.iod and self.iod < self.FACE_MIN_IOD:
            need = self.FACE_MIN_IOD / max(self.iod, 0.1)
            return (f"faces are {self.iod:.1f}px between the eyes, "
                    f"need {self.FACE_MIN_IOD:.0f} ({need:.0f}x more detail); "
                    f"person height {self.height:.0f}px, "
                    f"need {self.REID_MIN_H:.0f} for appearance matching")
        return (f"person height {self.height:.0f}px, "
                f"need {self.REID_MIN_H:.0f} for appearance matching")


def measure_capability(box: np.ndarray,
                       keypoints: Optional[np.ndarray],
                       kp_conf: Optional[np.ndarray],
                       track_frames: int = 0) -> Capability:
    """Measure what this particular detection supports.

    keypoints are COCO pose order; 1 and 2 are the left and right eye.
    """
    height = float(box[3] - box[1])
    iod = 0.0
    if keypoints is not None and len(keypoints) > 2:
        ok = kp_conf is None or (kp_conf[1] > 0.3 and kp_conf[2] > 0.3)
        le, re = keypoints[1], keypoints[2]
        seen = not ((le[0] < 1 and le[1] < 1) or (re[0] < 1 and re[1] < 1))
        if ok and seen:
            iod = float(np.hypot(le[0] - re[0], le[1] - re[1]))
    return Capability(iod, height, track_frames)


# ══════════════════════════════════════════════════════════════
#  BACKENDS
# ══════════════════════════════════════════════════════════════
class Backend:
    """A source of comparable embeddings. Absent dependencies disable it."""

    name = "base"
    available = False

    def embed(self, frame: np.ndarray, box: np.ndarray) -> Optional[np.ndarray]:
        raise NotImplementedError

    @staticmethod
    def similarity(a: np.ndarray, b: np.ndarray) -> float:
        """Cosine similarity in [0, 1]."""
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        if na < 1e-9 or nb < 1e-9:
            return 0.0
        return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0) * 0.5 + 0.5)


# Where the eyes, nose tip and mouth corners of a 112x112 face belong for
# ArcFace (InsightFace's arcface_dst). Image left first: the subject's right eye.
ARCFACE_TEMPLATE = np.array([[38.2946, 51.6963], [73.5318, 51.5014],
                             [56.0252, 71.7366], [41.5493, 92.3655],
                             [70.7299, 92.2041]], dtype=np.float32)


def similarity_transform(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """2x3 matrix of the rotation, uniform scale and shift that best takes the
    src points onto dst (Umeyama, least squares, no reflection) — what
    InsightFace's own alignment computes."""
    src = np.asarray(src, np.float64)
    dst = np.asarray(dst, np.float64)
    mu_s, mu_d = src.mean(0), dst.mean(0)
    sc, dc = src - mu_s, dst - mu_d
    U, S, Vt = np.linalg.svd(dc.T @ sc / len(src))
    d = np.array([1.0, 1.0 if np.linalg.det(U) * np.linalg.det(Vt) > 0 else -1.0])
    R = U @ np.diag(d) @ Vt
    var = (sc ** 2).sum() / len(src)
    scale = float((S * d).sum() / var) if var > 1e-12 else 1.0
    t = mu_d - scale * (R @ mu_s)
    return np.hstack([scale * R, t[:, None]]).astype(np.float32)


def align_face(img: np.ndarray, landmarks5: np.ndarray) -> np.ndarray:
    """The 112x112 face ArcFace expects, from five landmarks in img."""
    M = similarity_transform(landmarks5, ARCFACE_TEMPLATE)
    return cv2.warpAffine(img, M, (112, 112), borderMode=cv2.BORDER_CONSTANT)


class _TensorRTModel:
    """A one-input, one-output TensorRT engine, fed numpy, run on CUDA."""

    def __init__(self, path: str):
        import tensorrt as trt
        import torch
        self._torch = torch
        with open(path, "rb") as f:
            self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f"cannot deserialise {path}")
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inp = next(n for n in names
                        if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT)
        self.out = next(n for n in names
                        if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT)
        # the largest batch the engine was built for (its optimisation profile)
        self.max_batch = int(self.engine.get_tensor_profile_shape(self.inp, 0)[2][0])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if len(x) > self.max_batch:
            return np.concatenate([self(x[i:i + self.max_batch])
                                   for i in range(0, len(x), self.max_batch)])
        torch = self._torch
        t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).cuda()
        if not self.ctx.set_input_shape(self.inp, tuple(t.shape)):
            raise ValueError(f"input shape {tuple(t.shape)} is outside what the engine was built for")
        out = torch.empty(tuple(self.ctx.get_tensor_shape(self.out)),
                          dtype=torch.float32, device="cuda")
        self.ctx.set_tensor_address(self.inp, t.data_ptr())
        self.ctx.set_tensor_address(self.out, out.data_ptr())
        stream = torch.cuda.current_stream()
        self.ctx.execute_async_v3(stream.cuda_stream)
        stream.synchronize()
        return out.cpu().numpy()


class FaceBackend(Backend):
    """Face embeddings: find the face, align it, and embed it with ArcFace.

    Built in, with no extra package: OpenCV's YuNet detector
    (face_detection_yunet_2023mar.onnx, MIT) finds the face and its five
    landmarks inside the head region of the body box; the face is aligned to
    the 112x112 ArcFace template and embedded by w600k_r50, the recogniser of
    InsightFace's buffalo_l pack — through its TensorRT engine when one has
    been built (tools/export_face_trt.py), otherwise ONNX Runtime on the CPU.
    If the insightface package is installed instead, its FaceAnalysis is used.

    The buffalo_l weights are licensed by InsightFace for non-commercial
    research only. They are not bundled: download them deliberately. Face
    identification is the highest-consequence part of this system, and an
    explicit step keeps it from being switched on without a decision.
    """

    name = "face"
    DET_MODEL = "face_detection_yunet_2023mar.onnx"
    REC_MODEL = "w600k_r50.onnx"
    MIN_DET_SCORE = 0.6
    HEAD_FRACTION = 0.4        # the top of the body box searched for a face

    def __init__(self, device: str = "cuda", logger=None, root: str = ""):
        self.app = None
        self.det = None
        self.rec = None
        self.how = ""
        self.available = False
        root = root or os.path.dirname(os.path.abspath(__file__))
        det_path = os.path.join(root, os.getenv("CROWD_MASTER_FACE_DET", self.DET_MODEL))
        rec_path = os.path.join(root, os.getenv("CROWD_MASTER_FACE_REC", self.REC_MODEL))
        if os.path.exists(det_path) and os.path.exists(rec_path):
            try:
                self.det = cv2.FaceDetectorYN.create(det_path, "", (320, 320),
                                                     self.MIN_DET_SCORE, 0.3, 20)
                engine = os.path.splitext(rec_path)[0] + ".engine"
                if (str(device).startswith("cuda") and os.path.exists(engine)
                        and os.getenv("CROWD_MASTER_TRT", "1") != "0"):
                    self.rec = _TensorRTModel(engine)
                    self.how = f"ArcFace on the GPU (TensorRT engine {os.path.basename(engine)})"
                else:
                    import onnxruntime as ort
                    sess = ort.InferenceSession(rec_path, providers=["CPUExecutionProvider"])
                    in_name = sess.get_inputs()[0].name
                    self.rec = lambda x: sess.run(None, {in_name: x})[0]
                    self.how = "ArcFace on the CPU (ONNX Runtime)"
                self.available = True
                return
            except Exception as e:
                self.det = self.rec = None
                if logger:
                    logger.info(f"Identity: built-in face models unusable ({e})")
        try:
            from insightface.app import FaceAnalysis
            providers = (["CUDAExecutionProvider", "CPUExecutionProvider"]
                         if device == "cuda" else ["CPUExecutionProvider"])
            self.app = FaceAnalysis(name="buffalo_l", providers=providers)
            self.app.prepare(ctx_id=0 if device == "cuda" else -1, det_size=(640, 640))
            self.how = "insightface FaceAnalysis (buffalo_l)"
            self.available = True
        except Exception:
            self.available = False

    def head_region(self, frame: np.ndarray, box: np.ndarray) -> Tuple[int, int, int, int]:
        """Pixel rectangle searched for the face: the top of the body box,
        widened a little, since a turned head can stick out of it."""
        H, W = frame.shape[:2]
        bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
        x0 = int(max(0, box[0] - 0.1 * bw))
        x1 = int(min(W, box[2] + 0.1 * bw))
        y0 = int(max(0, box[1] - 0.05 * bh))
        y1 = int(min(H, box[1] + self.HEAD_FRACTION * bh))
        return x0, y0, x1, y1

    def detect(self, frame: np.ndarray, box: np.ndarray) -> Optional[Tuple[np.ndarray, float]]:
        """Five landmarks (frame coordinates) and the detector's score for the
        face in this person's head region, or None."""
        if self.det is None:
            return None
        x0, y0, x1, y1 = self.head_region(frame, box)
        if x1 - x0 < 12 or y1 - y0 < 12:
            return None
        crop = frame[y0:y1, x0:x1]
        self.det.setInputSize((crop.shape[1], crop.shape[0]))
        _, faces = self.det.detect(crop)
        if faces is None or len(faces) == 0:
            return None
        # Of several faces (a neighbour's can be in the region too), the one
        # most centred on this person's box, then the most confident.
        cx = (box[0] + box[2]) / 2 - x0
        f = min(faces, key=lambda r: (abs(r[0] + r[2] / 2 - cx) / max(1.0, x1 - x0), -r[14]))
        pts = f[4:14].reshape(5, 2) + np.array([x0, y0], np.float32)
        return pts.astype(np.float32), float(f[14])

    def embed_aligned(self, faces112: List[np.ndarray]) -> np.ndarray:
        """L2-normalised ArcFace embeddings for aligned 112x112 BGR faces."""
        blob = cv2.dnn.blobFromImages(faces112, 1.0 / 127.5, (112, 112),
                                      (127.5, 127.5, 127.5), swapRB=True)
        out = np.asarray(self.rec(blob), dtype=np.float32).reshape(len(faces112), -1)
        return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)

    def embed(self, frame: np.ndarray, box: np.ndarray) -> Optional[np.ndarray]:
        if not self.available:
            return None
        if self.app is not None:
            x0, y0, x1, y1 = self.head_region(frame, box)
            crop = frame[y0:y1, x0:x1]
            if crop.size == 0:
                return None
            faces = self.app.get(crop)
            if not faces:
                return None
            best = max(faces, key=lambda f: getattr(f, "det_score", 0.0))
            emb = getattr(best, "normed_embedding", None)
            return None if emb is None else np.asarray(emb, dtype=np.float32)
        found = self.detect(frame, box)
        if found is None:
            return None
        # The face itself must have the detail the gate asked for: the pose
        # keypoints that opened the gate can belong to a neighbour, or blur.
        pts = found[0]
        if float(np.linalg.norm(pts[1] - pts[0])) < Capability.FACE_MIN_IOD:
            return None
        return self.embed_aligned([align_face(frame, pts)])[0]

    PHOTO_MAX_SIDE = 1920      # reference photos are searched at most this large

    def embed_photo(self, img: np.ndarray) -> Optional[np.ndarray]:
        """The embedding of a reference photo's subject — its largest face —
        searched for anywhere in the picture, for enrolment and photo search.
        A head-and-shoulders photo has its face in the middle, where the
        top-of-the-body search the live path uses would cut through it."""
        if not self.available:
            return None
        if self.app is not None:
            faces = self.app.get(img)
            if not faces:
                return None
            best = max(faces, key=lambda f: float((f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1])))
            emb = getattr(best, "normed_embedding", None)
            return None if emb is None else np.asarray(emb, dtype=np.float32)
        h, w = img.shape[:2]
        k = min(1.0, self.PHOTO_MAX_SIDE / max(h, w))
        small = cv2.resize(img, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else img
        self.det.setInputSize((small.shape[1], small.shape[0]))
        _, faces = self.det.detect(small)
        if faces is None or len(faces) == 0:
            return None
        f = max(faces, key=lambda r: float(r[2] * r[3]))
        pts = (f[4:14].reshape(5, 2) / k).astype(np.float32)
        if float(np.linalg.norm(pts[1] - pts[0])) < Capability.FACE_MIN_IOD:
            return None                    # the reference itself is too small
        return self.embed_aligned([align_face(img, pts)])[0]

    @staticmethod
    def install_hint() -> str:
        return ("put face_detection_yunet_2023mar.onnx and w600k_r50.onnx next to "
                "identity.py (see IDENTITY.md); face identification is off until then")


class ReIDBackend(Backend):
    """Whole-body appearance embeddings from a purpose-trained ReID network.

    Answers "is this the same person I saw before", not "who is this". Robust to
    distance in a way face recognition is not, and useless across a change of
    clothes.
    """

    name = "reid"

    def __init__(self, model: str = "yolo26s-reid.onnx", device: str = "cuda",
                 allow_cpu: bool = False, logger=None):
        """Load the ReID network, but refuse a CPU-only install by default.

        Measured on this machine, twice, and both numbers are the reason for
        the refusal rather than a warning:

          * onnxruntime here has no CUDAExecutionProvider, so the model runs on
            the CPU at roughly 232 ms per inference. At the six checks a second
            this system budgets, that is more CPU time than there are seconds.
          * Merely *loading* it costs about 26 seconds of startup. On a 10 s
            test clip the run finished before detection began, which is how
            this was found: the feature did not degrade, it produced nothing
            at all while appearing to be switched on.

        This is a decision about cost, not about quality. An earlier version of
        this note said clothing "scored higher than ReID (0.991 against
        0.874)" — those were two self-match scores on a synthetic clip, which
        says nothing about telling people apart. Measured properly on real
        footage (tools/measure_real_pairs.py), ReID separates people better
        than clothing does: d' 2.34 against 1.76 per frame, 3.66 against 2.62
        over a burst, and fused with clothing it is the best method this
        system has. It is skipped only because the CPU build cannot afford it.
        Install the GPU build to get it:  pip install onnxruntime-gpu

        Set CROWD_MASTER_ID_REID=1 to force it on anyway.
        """
        self.model = None
        self.available = False
        # A TensorRT engine next to the ONNX file (tools/export_reid_trt.py)
        # runs on the GPU without onnxruntime-gpu. Measured on 172 glasgow
        # crops: 10.6 ms per person against 47.4 ms for ONNX on the CPU, load
        # 0.4 s against 6.9 s, same embeddings (cosine >= 0.9999) and the same
        # pairs over the 0.80 threshold. CROWD_MASTER_TRT=0 turns it off.
        engine = os.path.splitext(model)[0] + ".engine"
        if (str(device).startswith("cuda") and os.path.exists(engine)
                and os.getenv("CROWD_MASTER_TRT", "1") != "0"):
            try:
                from ultralytics.trackers.utils.reid import ReID
                self.model = ReID(engine, device=device)
                self.available = True
                if logger:
                    logger.info("Identity: ReID on the GPU (TensorRT engine %s)", engine)
                return
            except Exception as e:
                self.model = None
                if logger:
                    logger.info(f"Identity: ReID engine {engine} unusable ({e})")
        try:
            import onnxruntime as ort
            providers = ort.get_available_providers()
        except Exception:
            providers = []
        has_gpu = any("CUDA" in p or "Tensorrt" in p for p in providers)
        if device == "cuda" and not has_gpu and not allow_cpu:
            if logger:
                logger.info(
                    "Identity: ReID skipped — onnxruntime has no GPU provider "
                    "here, so it would run on the CPU (~232 ms per inference, "
                    "~26 s to load). Measured on real footage it separates "
                    "people better than clothing does, so this is a loss: "
                    "pip install onnxruntime-gpu to get it, or force it on "
                    "the CPU with CROWD_MASTER_ID_REID=1")
            return
        try:
            from ultralytics.trackers.utils.reid import ReID
            # Asked for "cuda" with no GPU provider, Ultralytics tries to
            # install one (see no_runtime_installs). Ask for what will run.
            self.model = ReID(model, device=device if has_gpu else "cpu")
            self.available = True
        except Exception as e:
            self.available = False
            if logger:
                logger.info(f"Identity: ReID unavailable ({e})")

    def embed(self, frame: np.ndarray, box: np.ndarray) -> Optional[np.ndarray]:
        if not self.available:
            return None
        try:
            xywh = np.array([[(box[0] + box[2]) / 2, (box[1] + box[3]) / 2,
                              box[2] - box[0], box[3] - box[1]]], dtype=np.float32)
            feats = self.model(frame, xywh)
            if feats is None or len(feats) == 0 or feats[0] is None:
                return None
            return np.asarray(feats[0], dtype=np.float32).ravel()
        except Exception:
            return None


class GaitBackend(Backend):
    """Gait signature from how the box's width/height ratio oscillates with
    the stride. Not used by the live system.

    Measured on CUHK Avenue (tools/measure_gait.py, 83 people walking at 128 px
    or taller): two stretches of the same person's walk, a second apart, past
    the same camera, scored 0.945 on average; two different people 0.943. That
    is a separation of d' 0.05 — none — and 82% of strangers passed the 0.90
    threshold, as often as the right person did. A method strangers pass as
    often as the right person corroborates nothing, so IdentityEngine refuses
    to run it. The class stays so a better descriptor can be measured the same
    way before anything uses it.

    The box ratio was always a coarse stand-in for a silhouette: the median
    person on this project's own footage is 94 px tall, and loose clothing —
    the prayer-hall case — is gait recognition's documented worst case.
    """

    name = "gait"

    def __init__(self):
        self.available = True
        self._seq: Dict[int, deque] = defaultdict(lambda: deque(maxlen=60))

    def observe(self, track_id: int, box: np.ndarray) -> None:
        w = float(box[2] - box[0])
        h = float(box[3] - box[1])
        if h > 1:
            self._seq[track_id].append(w / h)      # aspect oscillates with stride

    def embed(self, frame: np.ndarray, box: np.ndarray) -> Optional[np.ndarray]:
        return None                                 # use signature() instead

    def signature(self, track_id: int) -> Optional[np.ndarray]:
        seq = self._seq.get(track_id)
        if seq is None or len(seq) < Capability.GAIT_MIN_FRAMES:
            return None
        a = np.asarray(seq, dtype=np.float32)
        a = a - a.mean()
        if np.allclose(a, 0):
            return None
        spec = np.abs(np.fft.rfft(a, n=64))[:16]    # stride frequency content
        n = np.linalg.norm(spec)
        return (spec / n).astype(np.float32) if n > 1e-9 else None

    def forget(self, track_id: int) -> None:
        self._seq.pop(track_id, None)


class _SceneStats:
    """Grey-world sums of one frame, so that each person's white balance —
    the scene minus that person — is a lookup, not a pass over the frame.

    ClothingBackend.scene_gains, per person, read the whole frame twice for
    every signature. Measured in the running app on a 1080p street with 19
    people in view: 62 ms per signature, six signatures a frame, 373 ms — the
    identity pass alone held detection to 1.9 frames a second, too few for any
    behaviour rule to see a runner. Summed-area tables give each person the
    same pixels and the same arithmetic from one pass per frame: 5 ms at 1080p
    with OpenCV's, 19 ms when numpy added them up, the same numbers.
    """

    S = 4                                    # as scene_gains: quarter resolution

    def __init__(self, frame: np.ndarray):
        small = np.ascontiguousarray(frame[::self.S, ::self.S])
        b, g, r = cv2.split(small)
        total = b.astype(np.uint16) + g + r
        # A mean between 25 and 235: clipped pixels carry no colour.
        ok = ((total > 3 * 25) & (total < 3 * 235)).astype(np.uint8)
        self.shape = frame.shape[:2]
        self.sums = cv2.integral(cv2.bitwise_and(small, small, mask=ok), sdepth=cv2.CV_64F)
        self.count = cv2.integral(ok, sdepth=cv2.CV_64F)

    def gains(self, box: np.ndarray) -> Optional[np.ndarray]:
        """ClothingBackend.scene_gains(frame, box), from the sums."""
        H, W = self.shape
        if W * H < 3.0 * max(float(box[2] - box[0]) * float(box[3] - box[1]), 1.0):
            return None                      # not enough scene to judge by
        s, h, w = self.S, self.count.shape[0] - 1, self.count.shape[1] - 1
        r0 = min(h, int(max(0, box[1]) // s))
        r1 = min(h, max(r0, int(box[3] // s) + 1))
        c0 = min(w, int(max(0, box[0]) // s))
        c1 = min(w, max(c0, int(box[2] // s) + 1))

        def inside(a):
            return a[r1, c1] - a[r0, c1] - a[r1, c0] + a[r0, c0]

        n = self.count[-1, -1] - inside(self.count)
        if n < 200:
            return None
        means = ((self.sums[-1, -1] - inside(self.sums)) / n).astype(np.float32)
        gains = means.mean() / np.maximum(means, 1e-3)
        return np.clip(gains, 0.6, 1.6).astype(np.float32)


class ClothingBackend(Backend):
    """Colour signature of what a person is wearing.

    Two histograms — upper body and lower body, hue and saturation only, so a
    person walking from sunlight into shade does not become a different person.

    This is the one appearance method that still works at the resolution this
    project's own footage supplies: it needs about 48 px of person, where ReID
    needs 96 and a usable face needs the equivalent of several hundred. That
    makes it the workhorse for "follow this person between gates" on ordinary
    CCTV, and it is why that feature works while face recognition does not.

    What it cannot do, ever, is identify anybody. Two men in white robes give
    near-identical signatures, which in a prayer hall is the normal case rather
    than the exception. It is scoped to one session, one camera, one lighting
    condition, and it is void the moment somebody takes a jacket off.
    """

    name = "clothing"
    H_BINS, S_BINS = 24, 8

    def __init__(self, center_frac: float = 1.0):
        self.available = True
        # Share of the box width the histogram is taken from, centred. Tried
        # because the one alert on real footage was a woman whose box held the
        # purple sleeve of the man beside her. Measured on the same footage it
        # changed nothing: frame d' 1.76 / 1.72 / 1.70 and burst d' 2.62 /
        # 2.58 / 2.50 at 100 / 60 / 40% — narrowing cuts the neighbour's
        # pixels and the person's own in about equal measure. Left at 1.0.
        self.center_frac = float(center_frac)
        self._scene: Optional[Tuple[np.ndarray, _SceneStats]] = None

    def look(self, frame: np.ndarray) -> None:
        """The one pass over a frame that every signature in it shares. The
        frame is kept, not its address: an address can be reused by the next
        frame, an object that is still referenced cannot."""
        if self._scene is None or self._scene[0] is not frame:
            self._scene = (frame, _SceneStats(frame))

    def gains(self, frame: np.ndarray, box: np.ndarray) -> Optional[np.ndarray]:
        """scene_gains, from one pass over a frame however many people it holds."""
        self.look(frame)
        return self._scene[1].gains(box)

    def embed(self, frame: np.ndarray, box: np.ndarray) -> Optional[np.ndarray]:
        bx1, bx2 = float(box[0]), float(box[2])
        if self.center_frac < 1.0:
            cx, half = (bx1 + bx2) / 2.0, (bx2 - bx1) * self.center_frac / 2.0
            bx1, bx2 = cx - half, cx + half
        x1 = int(max(0, bx1)); y1 = int(max(0, box[1]))
        x2 = int(min(frame.shape[1], bx2)); y2 = int(min(frame.shape[0], box[3]))
        if x2 - x1 < 8 or y2 - y1 < 16:
            return None
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        h = crop.shape[0]
        # Skip the head (top 15%): hair and skin are not clothing, and including
        # them makes every bare-headed person look alike.
        parts = [crop[int(h * 0.15):int(h * 0.55)], crop[int(h * 0.55):]]
        vecs = []
        for part in parts:
            if part.size == 0:
                return None
            hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV)
            # Drop near-black and near-white pixels: their hue is numerical
            # noise, and a shadowed edge would otherwise dominate the signature.
            mask = cv2.inRange(hsv, (0, 30, 40), (180, 255, 245))
            hist = cv2.calcHist([hsv], [0, 1], mask,
                                [self.H_BINS, self.S_BINS], [0, 180, 0, 256])
            hist = hist.ravel().astype(np.float32)
            total = float(hist.sum())
            if total < 20:                       # too few usable pixels
                return None
            vecs.append(hist / total)
        vec = np.concatenate(vecs)
        n = float(np.linalg.norm(vec))
        return (vec / n).astype(np.float32) if n > 1e-9 else None

    # ── lighting ─────────────────────────────────────────────
    # Measured on this project's test footage: the same person, with only the
    # colour of the light changed, dropped from 1.000 to 0.551 under warm indoor
    # light — far under the 0.93 threshold. Brightness alone is harmless (30%
    # darker still scored 0.964); colour temperature is what breaks it. That is
    # exactly what differs between a sunlit doorway and a lamp-lit hall, so
    # without a correction the wanted person goes silent the moment he walks
    # from one gate's lighting into another's.
    #
    # The correction is grey-world white balance, estimated from the scene
    # AROUND the person rather than from the person. Estimating it from the
    # clothes would neutralise the very colour being matched — a red shirt
    # would be corrected to grey. Measured with the correction:
    #
    #     same person, scene under warm light     0.551 -> 0.997
    #     different-coloured clothes, same light  stays 0.62-0.65 (still low)
    #     real strangers in the sample image      max 0.822 -> 0.772
    #
    # It only works like-for-like. A reference cropped tight from a photo has
    # no scene to estimate light from, and comparing an uncorrected reference
    # with a corrected sighting measured 1.000 -> 0.633 — worse than doing
    # nothing. So balanced signatures are stored under their own key
    # ("clothing_wb"), only ever from a full frame, and only ever compared with
    # each other.

    def embed_balanced(self, frame: np.ndarray, box: np.ndarray
                       ) -> Optional[np.ndarray]:
        """Clothing signature after removing the scene's colour cast.

        Returns None when there is not enough scene around the person to judge
        the light from — a tight crop, or someone filling the frame. Returning
        a plain signature under the balanced name would silently break the
        like-for-like rule above.
        """
        g = self.gains(frame, box)
        if g is None:
            return None
        # Correct only the pixels the histogram will read. This used to convert
        # the whole frame to float, scale and clip it, once per person: on a
        # 720p street with about 19 people in view that made the identity pass
        # cost ~600 ms a frame. The result is pixel-for-pixel the same — the
        # gains are per channel, so a pixel's corrected value does not depend
        # on any other pixel.
        H, W = frame.shape[:2]
        x0, y0 = int(max(0, box[0])), int(max(0, box[1]))
        x1 = int(min(W, math.ceil(float(box[2]))))
        y1 = int(min(H, math.ceil(float(box[3]))))
        if x1 - x0 < 1 or y1 - y0 < 1:
            return None
        sub = np.clip(frame[y0:y1, x0:x1].astype(np.float32) * g, 0, 255).astype(np.uint8)
        local = np.array([box[0] - x0, box[1] - y0, box[2] - x0, box[3] - y0],
                         dtype=np.float32)
        return self.embed(sub, local)

    @staticmethod
    def scene_gains(frame: np.ndarray, box: np.ndarray) -> Optional[np.ndarray]:
        """Per-channel grey-world gains from everything except the person."""
        H, W = frame.shape[:2]
        bw = float(box[2] - box[0])
        bh = float(box[3] - box[1])
        if W * H < 3.0 * max(bw * bh, 1.0):
            return None                          # not enough scene to judge by
        s = 4                                    # quarter resolution is plenty
        small = frame[::s, ::s].astype(np.float32)
        keep = np.ones(small.shape[:2], bool)
        keep[int(max(0, box[1]) // s):int(box[3] // s) + 1,
             int(max(0, box[0]) // s):int(box[2] // s) + 1] = False
        px = small[keep]
        lum = px.mean(axis=1)
        px = px[(lum > 25) & (lum < 235)]        # clipped pixels carry no colour
        if len(px) < 200:
            return None
        means = px.mean(axis=0)
        gains = means.mean() / np.maximum(means, 1e-3)
        # A scene that really is one colour (a green wall, a red carpet) would
        # otherwise be corrected into grey along with everyone standing in it.
        return np.clip(gains, 0.6, 1.6).astype(np.float32)


# ══════════════════════════════════════════════════════════════
#  WATCHLIST
# ══════════════════════════════════════════════════════════════
# ── embedding fingerprints ───────────────────────────────────
# A stored embedding can only be compared with one made the same way: by the
# same network AND the same code preparing its input. A library update can
# change the second without a word, and Ultralytics 8.4.99 -> 8.4.239 did: the
# old version handed the ReID network its crops in BGR order, the new one in
# RGB, as the network was trained. A watchlist entry enrolled before the update
# then scored the same woman, in the same clip, under the alert threshold. The
# alert stopped, and nothing said why.
#
# So every method embeds one fixed synthetic scene, and the result — a
# fingerprint of the model and its input path together — is stored with what
# that method made. Measured on this project's models: swapping the colour
# channels moves the fingerprint to cosine 0.72 (ReID), 0.86 (face) and 0.06
# (clothing); the TensorRT engines against their ONNX originals stay at 0.99995
# or above. PROBE_MIN_COSINE sits between the two.
PROBE_MIN_COSINE = 0.99
BUILTIN_PROBES = Path(__file__).with_name("identity_probes.json")


def probe_scene() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The fixed scene, person box and aligned face every method is
    fingerprinted on. Built from formulas rather than read from a file, so
    every install produces the same pixels; saturated, because clothing
    ignores grey; and different in every colour channel, so a swap shows."""
    y, x = np.mgrid[0:360, 0:640].astype(np.float32)
    img = np.dstack([128 + 100 * np.sin(x / 19.0 + y / 41.0),
                     128 + 100 * np.sin(y / 13.0),
                     40 + 0.3 * x + 0.2 * y])
    img = np.clip(img, 0, 255).astype(np.uint8)
    img[52:180, 256:384] = (40, 40, 200)            # a red top
    img[52:180:8, 256:384] = (40, 200, 200)         # with yellow stripes
    img[180:308, 256:384] = (200, 60, 30)           # blue trousers
    fy, fx = np.mgrid[0:112, 0:112].astype(np.float32)
    face = np.dstack([60 + 1.5 * fx, 200 - 1.2 * fy,
                      128 + 90 * np.sin(fx / 9.0) * np.cos(fy / 11.0)])
    return (img, np.array([256, 52, 384, 308], np.float32),
            np.clip(face, 0, 255).astype(np.uint8))


def embedding_probes(backends: Dict[str, "Backend"]) -> Dict[str, np.ndarray]:
    """Each available method's embedding of probe_scene(), keyed the way the
    watchlist keys its embeddings."""
    img, box, face = probe_scene()
    out: Dict[str, Any] = {}
    if backends.get("reid") is not None:
        out["reid"] = backends["reid"].embed(img, box)
    cloth = backends.get("clothing")
    if cloth is not None:
        out["clothing"] = cloth.embed(img, box)
        out["clothing_wb"] = cloth.embed_balanced(img, box)
    fb = backends.get("face")
    if fb is not None and getattr(fb, "rec", None) is not None:
        out["face"] = fb.embed_aligned([face])[0]   # the built-in recogniser only
    return {k: np.asarray(v, np.float32).ravel() for k, v in out.items() if v is not None}


def probe_matches(stored: Any, current: np.ndarray) -> bool:
    """True when a stored fingerprint was made the way `current` was."""
    a = np.asarray(stored, np.float32).ravel()
    if a.shape != current.shape:
        return False
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(current))
    return na > 1e-9 and nb > 1e-9 and float(a @ current) / (na * nb) >= PROBE_MIN_COSINE


def builtin_probes() -> Dict[str, List[float]]:
    """Fingerprints of the models and code the built-in calibration below was
    measured with (identity_probes.json, written by tools/write_probes.py)."""
    try:
        return json.loads(BUILTIN_PROBES.read_text(encoding="utf-8")).get("probes", {})
    except Exception:
        return {}


@dataclass
class WatchlistEntry:
    person_id: str
    label: str
    note: str = ""
    added: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    embeddings: Dict[str, List[List[float]]] = field(default_factory=dict)
    # Fingerprint of the method that made each kind of embedding, so that a
    # later version of it is noticed instead of trusted (embedding_probes).
    probes: Dict[str, List[float]] = field(default_factory=dict)

    def add_embedding(self, method: str, vec: np.ndarray) -> None:
        self.embeddings.setdefault(method, []).append([float(v) for v in vec])

    def vectors(self, method: str) -> List[np.ndarray]:
        if method in self.__dict__.get("_stale", ()):
            return []        # made by another version of the method: not comparable
        return [np.asarray(v, dtype=np.float32)
                for v in self.embeddings.get(method, [])]


@dataclass
class Candidate:
    """A possible match, for a person to confirm or reject. Never an assertion."""
    track_id: int
    person_id: str
    label: str
    method: str
    score: float
    capability: str
    at: str = field(default_factory=lambda: datetime.now().isoformat(timespec="seconds"))
    frame_id: int = 0
    confirmed: Optional[bool] = None


class AutoZoom:
    """Re-inspect a person at the camera's native resolution.

    Detection runs on a downscaled frame (960x540 by default, less when the
    frame rate drops). A person 94 px tall there may be 280 px tall in the
    original 4K frame — pixels that were captured, thrown away for speed, and
    are still sitting in memory. This class goes back for them.

    Measured on this machine, on a 1280x720 source, using eye-to-eye distance
    as the yardstick (tools/measure_zoom.py reproduces it on any camera):

        same scene, downscaled to 640x360     30.1 px
        cropped from the native frame         60.7 px

    Exactly double, which is exactly the downscale ratio — the detail was
    thrown away by the resize and is recovered by going back for it. That is
    the whole of the benefit, and it is real.

    Upscaling the crop afterwards is NOT part of it. That was assumed here at
    first and the measurement did not support it:

        native crop                           60.7 px
        native crop enlarged 3x                 same
        native crop at imgsz=1280             53.8 px  (worse)

    The models resize their input to a fixed size regardless, so enlarging
    beforehand is a no-op, and forcing a larger inference size made the estimate
    worse. Upscaling is therefore off by default; `max_upscale` is kept for a
    backend with a genuine minimum input size, and should be justified by a
    measurement before it is turned up.

    On a 640x360 camera there is nothing to go back for, and this correctly
    changes nothing.
    """

    def __init__(self, min_native_width: int = 1280, target_h: int = 384,
                 max_upscale: float = 1.0, pad: float = 0.12):
        self.min_native_width = min_native_width
        self.target_h = target_h
        self.max_upscale = max_upscale
        self.pad = pad

    def worthwhile(self, native_w: int, infer_w: int) -> bool:
        """True when the native frame holds detail the inference frame lost."""
        return native_w >= self.min_native_width and native_w > infer_w * 1.2

    def crop(self, native_frame: np.ndarray, box_native: np.ndarray
             ) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
        """Return (enlarged crop, box within that crop, scale applied)."""
        h, w = native_frame.shape[:2]
        bw = float(box_native[2] - box_native[0])
        bh = float(box_native[3] - box_native[1])
        if bw < 4 or bh < 8:
            return None
        px, py = bw * self.pad, bh * self.pad
        x1 = int(max(0, box_native[0] - px)); y1 = int(max(0, box_native[1] - py))
        x2 = int(min(w, box_native[2] + px)); y2 = int(min(h, box_native[3] + py))
        crop = native_frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        scale = min(self.max_upscale,
                    max(1.0, self.target_h / max(crop.shape[0], 1)))
        if scale > 1.01:
            crop = cv2.resize(crop, None, fx=scale, fy=scale,
                              interpolation=cv2.INTER_CUBIC)
        box_in_crop = np.array([
            (box_native[0] - x1) * scale, (box_native[1] - y1) * scale,
            (box_native[2] - x1) * scale, (box_native[3] - y1) * scale,
        ], dtype=np.float32)
        return crop, box_in_crop, scale


# Sightings in a burst are taken about this many times a second. The burst
# thresholds were calibrated on sightings 2 frames apart at 24 fps, i.e. 1/12 s.
SIGHTINGS_PER_SEC = 12.0


def burst_frame_step(fps: float) -> int:
    """Frames between burst sightings at this frame rate (about 1/12 s).

    A fixed step of 2 frames made a six-sighting burst last 0.2 s on a 60 fps
    camera and 1.2 s on a 10 fps one — and the thresholds it is judged against
    were measured on half-second bursts. Footage in this project runs at 10 to
    60 fps, so the step follows the frame rate.
    """
    if not fps or fps <= 0:
        return 2
    return max(1, int(round(fps / SIGHTINGS_PER_SEC)))


def _mean_unit(vecs) -> Optional[np.ndarray]:
    """Mean of unit-normalised vectors, renormalised. None if nothing usable."""
    vecs = [np.asarray(v, np.float32) for v in vecs if v is not None]
    if not vecs or any(v.shape != vecs[0].shape for v in vecs):
        return None
    m = np.mean([v / max(float(np.linalg.norm(v)), 1e-9) for v in vecs], axis=0)
    n = float(np.linalg.norm(m))
    return (m / n).astype(np.float32) if n > 1e-9 else None


# ══════════════════════════════════════════════════════════════
#  ENGINE
# ══════════════════════════════════════════════════════════════
class IdentityEngine:
    """Watchlist matching, gated on measured capability, human-confirmed.

    The face threshold is calibrated on public footage; the others are set
    from this project's own measurements. None of them is calibrated on the
    camera it will run on: measure the false-accept rate there before anyone
    acts on the output, and until then treat every candidate as a suggestion.
    """

    # Cosine similarity a match must clear, per method. Deliberately not equal:
    # a clothing histogram will hit 0.80 on two strangers in similar shirts, so
    # it is held far higher than ReID, which is held higher than face.
    # Face is calibrated (tools/measure_faces.py, ChokePoint): at 0.72 none of
    # 81,792 comparisons between different people passed, and every true match
    # from 30 px between the eyes did. The 0.62 it replaced let 0.4% through —
    # tens of strangers an hour on a busy camera.
    # "gait" is kept for tools/measure_gait.py; the live system does not use it.
    THRESHOLDS = {"face": 0.72, "reid": 0.80, "clothing": 0.93, "gait": 0.90}

    # How much a method's score is worth as evidence, shown to the operator
    # beside the raw number. A clothing hit at 0.95 is not 95% certainty that
    # this is the wanted man; it is a strong hint that two crops match.
    EVIDENCE = {
        "face":          "identification",
        "reid":          "same body seen before",
        "reid+clothing": "same body and clothing seen before",
        "clothing":      "same clothing, this session only",
        "gait":          "corroboration only",
    }

    # ── decisions over a burst of sightings ──────────────────
    # Measured on real footage (tools/measure_real_pairs.py, four distinct
    # 640x360 promenade clips, 2,633 person crops, 2026-12-15). Ground truth
    # needed no labelling: two people in the same frame are different people,
    # and the same track half a second later is almost always the same one.
    #
    # Deciding on a single crop separated people poorly — d' 1.76 for clothing,
    # 2.20 for ReID — and holding false accepts to 1% then missed the real
    # person in 52-67% of comparisons. Averaging six sightings taken two frames
    # apart (about half a second) and fusing ReID with white-balanced clothing
    # raised separation to d' 3.74 and cut the misses to 27% at the same 1%.
    #
    # Re-measured on 2026-12-15, when Ultralytics 8.4.239 began handing the
    # ReID network RGB crops; 8.4.99 had handed it BGR, and the first
    # measurement (2026-10-17) was made that way. The stranger spread narrowed
    # (ReID 0.6692 +- 0.0688, was 0.6736 +- 0.0735), burst separation rose
    # (ReID d' 3.66, was 3.29; fused 3.74, was 3.61), and the fused threshold
    # holding 1% rose from 2.262 to 2.490, with misses at it from 17.5% to 27%.
    # That 1% point rests on about ten stranger pairs, so its move is partly
    # noise. Clothing is computed by this file and did not change.
    #
    # The thresholds below are the values that held false accepts to 1% per
    # decision in that measurement. They come from one scene and 33 seconds of
    # video. They are a better starting point than the placeholders were, and
    # they are still not a calibration of YOUR camera: run
    #     tools/measure_real_pairs.py <clips> --reid --tracklet 6
    #         --write-calibration DATA/identity_calibration.json
    # on footage from it, and the file it writes overrides these.
    TRACKLET_SIGHTINGS = 6
    TRACKLET_THRESHOLDS = {"clothing": 0.949, "clothing_wb": 0.937,
                           "reid": 0.863, "fused": 2.490}
    # Mean and spread of stranger-to-stranger similarity, used to put ReID and
    # clothing on one scale before adding them. Fused scores are in units of
    # "standard deviations above a typical stranger", not similarities.
    FUSION_NORM = {"clothing_wb": (0.7516, 0.0850), "reid": (0.6692, 0.0688),
                   "clothing": (0.7858, 0.0787),
                   # ChokePoint, 81,792 stranger pairs (tools/measure_faces.py).
                   # The right person at >= 30 px between the eyes averaged
                   # 12.5 sd above this, the weakest 7.0; the highest stranger 6.8.
                   "face": (0.5197, 0.0293)}
    CALIBRATION_SOURCE = ("built-in: 4 real 640x360 clips, 2,633 crops, "
                          "false accepts held to 1% per decision, 2026-12-15")

    def __init__(self, data_dir: str, device: str = "cuda",
                 enable_face: bool = True, enable_reid: bool = True,
                 enable_gait: bool = False, enable_clothing: bool = True,
                 force_reid: bool = False, on_candidate=None, logger=None,
                 watchlist_path: str = ""):
        self.dir = Path(data_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = logger
        self.watchlist: Dict[str, WatchlistEntry] = {}
        self.candidates: List[Candidate] = []
        self._recent: Dict[Tuple[int, str], float] = {}
        self._lock = threading.Lock()
        self._audit = self.dir / "identity_audit.csv"
        # The cameras of a site share one list (CROWD_MASTER_SITE): it is read
        # again when another process changes it (reload_if_changed).
        self._wl_path = Path(watchlist_path) if watchlist_path else self.dir / "watchlist.json"
        self._wl_mtime: Optional[int] = None
        self._wl_checked = -1e9
        self._refs: List[np.ndarray] = []       # each entry's mean clothing (likeness)
        self._ref_marks: Optional[list] = None  # and what it was worked out from

        self.backends: Dict[str, Backend] = {}
        if enable_reid:
            b = ReIDBackend(device=device, allow_cpu=force_reid, logger=logger)
            if b.available:
                self.backends["reid"] = b
        if enable_face:
            b = FaceBackend(device=device, logger=self.log)
            if b.available:
                self.backends["face"] = b
                if self.log:
                    self.log.info("Identity: face matching with %s", b.how)
            elif self.log:
                self.log.info("Identity: face matching unavailable — %s",
                              FaceBackend.install_hint())
        if enable_clothing:
            self.backends["clothing"] = ClothingBackend()
        if enable_gait and self.log:
            # Measured, it cannot tell people apart (see GaitBackend), so it
            # does not run even when asked for.
            self.log.warning("Identity: gait matching is not available — measured on CUHK "
                             "Avenue, strangers pass it as often as the right person "
                             "(IDENTITY.md, 'Gait — measured')")
        # Called with each new Candidate. The engine still takes no action of
        # its own; this is how the application gets told to raise an alert.
        self.on_candidate = on_candidate

        self.probes = embedding_probes(self.backends)
        self._load()
        self.tracklet_thresholds = dict(self.TRACKLET_THRESHOLDS)
        self.fusion_norm = dict(self.FUSION_NORM)
        self.calibration_source = self.CALIBRATION_SOURCE
        self._calibrated: set = set()       # methods a calibration file covers
        self._load_calibration()
        self._check_probes()
        if self.log:
            self.log.info("Identity: backends %s | watchlist %d | thresholds %s",
                          sorted(self.backends) or "none", len(self.watchlist),
                          self.calibration_source)

    # ── watchlist ────────────────────────────────────────────
    def enrol(self, person_id: str, label: str, images: List[np.ndarray],
              note: str = "") -> Dict[str, int]:
        """Register a person from reference images. Returns embeddings per method."""
        entry = self.watchlist.get(person_id) or WatchlistEntry(person_id, label, note)
        counts: Dict[str, int] = {}
        for img in images:
            box = np.array([0, 0, img.shape[1], img.shape[0]], dtype=np.float32)
            # A clothing or ReID reference is only meaningful from a full-body
            # photo. A head-and-shoulders mugshot would still produce one — a
            # histogram of skin, hair and background, a body embedding of a
            # face — to be compared with whole people. Refuse it instead.
            full_body = img.shape[0] >= 1.5 * img.shape[1]
            for name, backend in self.backends.items():
                if name == "gait":
                    continue                       # gait needs video, not stills
                if name in ("clothing", "reid") and not full_body:
                    continue
                vec = (backend.embed_photo(img) if name == "face"
                       else backend.embed(img, box))
                if vec is not None:
                    self._add(entry, name, vec)
                    counts[name] = counts.get(name, 0) + 1
        self.watchlist[person_id] = entry
        self._save()
        self._write_audit("enrol", person_id, label, "", 0.0,
                          f"{len(images)} images -> {counts}")
        return counts

    def enrol_from_frame(self, person_id: str, label: str, frame: np.ndarray,
                         box: np.ndarray, note: str = "") -> Dict[str, int]:
        """Register a person from a sighting in this camera's own footage.

        Better than a standalone photo in two measured ways: the reference
        shares the camera's optics and resolution, and because the whole frame
        is available the clothing signature can also be stored white-balanced,
        which is what lets the match survive the person walking into different
        light later. A standalone photo cannot offer that — there is no scene in
        it to judge the light from.
        """
        entry = self.watchlist.get(person_id) or WatchlistEntry(person_id, label, note)
        counts: Dict[str, int] = {}
        box = np.asarray(box, dtype=np.float32)
        for name, backend in self.backends.items():
            if name == "gait":
                continue
            if name == "clothing":
                for key, vec in (("clothing", backend.embed(frame, box)),
                                 ("clothing_wb", backend.embed_balanced(frame, box))):
                    if vec is not None:
                        self._add(entry, key, vec)
                        counts[key] = counts.get(key, 0) + 1
                continue
            vec = backend.embed(frame, box)
            if vec is not None:
                self._add(entry, name, vec)
                counts[name] = counts.get(name, 0) + 1
        self.watchlist[person_id] = entry
        self._save()
        self._write_audit("enrol", person_id, label, "", 0.0,
                          f"from frame box={[int(v) for v in box]} -> {counts}")
        return counts

    def enrol_from_frames(self, person_id: str, label: str,
                          frames_boxes: List[Tuple[np.ndarray, np.ndarray]],
                          note: str = "") -> Dict[str, int]:
        """Register a person from several consecutive sightings in the footage.

        Live decisions average a burst of sightings, so the reference should be
        built the same way — a single crop carries one pose and one moment of
        occlusion, and the measured separation was obtained tracklet against
        tracklet. Each sighting is stored; matching uses their mean.
        """
        entry = self.watchlist.get(person_id) or WatchlistEntry(person_id, label, note)
        counts: Dict[str, int] = {}
        for frame, box in frames_boxes:
            for key, vec in self.sighting(frame, np.asarray(box, np.float32)).items():
                self._add(entry, key, vec)
                counts[key] = counts.get(key, 0) + 1
        self.watchlist[person_id] = entry
        self._save()
        self._write_audit("enrol", person_id, label, "", 0.0,
                          f"from {len(frames_boxes)} frames -> {counts}")
        return counts

    def _add(self, entry: WatchlistEntry, key: str, vec: np.ndarray) -> None:
        """Add a reference embedding, made now, to an entry.

        References of the same kind made by another version of the method, or
        of unknown origin from before fingerprints were kept, are replaced
        rather than joined: an average of the two kinds matches neither.
        """
        cur = self.probes.get(key)
        if cur is not None and not probe_matches(entry.probes.get(key, ()), cur):
            entry.embeddings.pop(key, None)
            entry.probes[key] = [round(float(v), 6) for v in cur]
            entry.__dict__.get("_stale", set()).discard(key)
        entry.add_embedding(key, vec)

    def _check_probes(self) -> None:
        """Set aside references made by another version of a method, and say
        where the thresholds no longer hold (see embedding_probes)."""
        unknown = 0
        for e in self.watchlist.values():
            e._stale = {k for k, cur in self.probes.items()
                        if e.embeddings.get(k) and k in e.probes
                        and not probe_matches(e.probes[k], cur)}
            if e._stale and self.log:
                self.log.warning(
                    "Identity: %s (%s) — its %s reference was made by another version "
                    "of the model or of the code preparing its input, so it is not "
                    "used: scores against it would be wrong with nothing to show it. "
                    "Enrol the person again to restore it.",
                    e.label, e.person_id, "/".join(sorted(e._stale)))
            unknown += any(e.embeddings.get(k) and k not in e.probes for k in self.probes)
        if unknown and self.log:
            self.log.info("Identity: %d watchlist entr%s enrolled before fingerprints were "
                          "kept cannot be checked; if the software or its libraries were "
                          "updated since, enrol them again", unknown,
                          "y was" if unknown == 1 else "ies were")
        ref = builtin_probes()
        self.builtin_mismatch = sorted(
            k for k, cur in self.probes.items()
            if k in ref and k not in self._calibrated and not probe_matches(ref[k], cur))
        if self.builtin_mismatch and self.log:
            self.log.warning(
                "Identity: the built-in %s thresholds were measured with another version "
                "of the model or of the code preparing its input, and do not hold here "
                "until this camera is measured (tools/measure_real_pairs.py "
                "--write-calibration)", "/".join(self.builtin_mismatch))

    def remove(self, person_id: str) -> bool:
        e = self.watchlist.pop(person_id, None)
        if e:
            self._save()
            self._write_audit("remove", person_id, e.label, "", 0.0, "")
        return e is not None

    # ── matching ─────────────────────────────────────────────
    def check(self, frame: np.ndarray, box: np.ndarray, track_id: int,
              cap: Capability, frame_id: int = 0) -> Optional[Candidate]:
        """Test one detection against the watchlist.

        Returns a candidate for human review, or None. Returns None whenever the
        pixels do not support any method — silence is the correct output for a
        camera that cannot see well enough, rather than a low-confidence guess.
        """
        supported = cap.methods()
        if not self.watchlist or not supported:
            return None

        # Try every method the pixels support, strongest first, and stop at the
        # first one that clears its own threshold. Falling through to a weaker
        # method is the point: on a camera where faces are 3 px wide, clothing
        # is the only thing left, and saying so honestly beats saying nothing.
        method, best_id, best_label, best_score = None, None, "", 0.0
        for m in supported:
            backend = self.backends.get(m)
            if backend is None:
                continue
            vec = (backend.signature(track_id) if m == "gait"
                   else backend.embed(frame, box))
            # Clothing is scored twice, each strictly like-for-like: plain
            # sighting against plain references, balanced sighting against
            # balanced references. The better of the two stands. Mixing them
            # measured worse than either alone — see ClothingBackend.
            vec_wb = (backend.embed_balanced(frame, box)
                      if m == "clothing" else None)
            if vec is None and vec_wb is None:
                continue
            m_id, m_label, m_score = None, "", 0.0
            for entry in self.watchlist.values():
                pairs = [(vec, entry.vectors(m))]
                if vec_wb is not None:
                    pairs.append((vec_wb, entry.vectors("clothing_wb")))
                for live, refs in pairs:
                    if live is None:
                        continue
                    for ref in refs:
                        if ref.shape != live.shape:
                            continue
                        sim = Backend.similarity(live, ref)
                        if sim > m_score:
                            m_id, m_label, m_score = entry.person_id, entry.label, sim
            if m_id is not None and m_score >= self.THRESHOLDS.get(m, 0.9):
                method, best_id, best_label, best_score = m, m_id, m_label, m_score
                break

        if best_id is None:
            return None
        return self._emit(track_id, best_id, best_label, method, best_score,
                          f"single frame iod={cap.iod:.1f} h={cap.height:.0f}",
                          frame, box, frame_id)

    def _emit(self, track_id: int, person_id: str, label: str, method: str,
              score: float, detail: str, frame, box, frame_id: int
              ) -> Optional[Candidate]:
        """Record one candidate, at most once per track and person per 30 s."""
        key = (track_id, person_id)
        now = time.monotonic()
        with self._lock:
            if now - self._recent.get(key, -1e9) < 30.0:
                return None
            self._recent[key] = now
            cand = Candidate(track_id, person_id, label, method, round(score, 4),
                             self.EVIDENCE.get(method, method), frame_id=frame_id)
            self.candidates.append(cand)
        self._write_audit("candidate", person_id, label, method, score,
                          f"track={track_id} frame={frame_id} {detail}")
        if self.log:
            self.log.warning(
                "Identity CANDIDATE (unconfirmed): %s via %s score=%.3f track=%d",
                label, method, score, track_id)
        if self.on_candidate is not None:
            try:
                self.on_candidate(cand, frame, box)
            except Exception as e:                  # an alert must never stop detection
                if self.log:
                    self.log.warning(f"Identity: candidate hook failed: {e}")
        return cand

    # ── burst decisions ──────────────────────────────────────
    def sighting(self, frame: np.ndarray, box: np.ndarray) -> Dict[str, np.ndarray]:
        """Every appearance vector this detection supports, keyed by method."""
        out: Dict[str, np.ndarray] = {}
        cloth = self.backends.get("clothing")
        if cloth is not None and (box[3] - box[1]) >= Capability.CLOTH_MIN_H:
            v = cloth.embed(frame, box)
            if v is not None:
                out["clothing"] = v
            v = cloth.embed_balanced(frame, box)
            if v is not None:
                out["clothing_wb"] = v
        reid = self.backends.get("reid")
        if reid is not None and (box[3] - box[1]) >= Capability.REID_MIN_H:
            v = reid.embed(frame, box)
            if v is not None:
                out["reid"] = v
        return out

    def decide_tracklet(self, track_id: int, sightings: List[Dict[str, np.ndarray]],
                        frame=None, box=None, frame_id: int = 0
                        ) -> Optional[Candidate]:
        """Compare the average of a burst of sightings with the watchlist.

        The strongest evidence available decides, and it decides alone. If
        ReID and white-balanced clothing are both present, only their fused
        score counts — a weaker method that happens to clear its own threshold
        after the fused score has refused is not allowed to overrule it, since
        that would re-admit exactly the strangers the fusion was there to stop.
        """
        if len(sightings) < self.TRACKLET_SIGHTINGS or not self.watchlist:
            return None
        live = {k: _mean_unit([s.get(k) for s in sightings])
                for k in ("clothing", "clothing_wb", "reid")}
        T, N = self.tracklet_thresholds, self.fusion_norm
        best = None                      # (score_for_ranking, entry, method, score)
        for entry in self.watchlist.values():
            sims = {}
            for k, v in live.items():
                ref = _mean_unit(entry.vectors(k))
                if v is not None and ref is not None and v.shape == ref.shape:
                    sims[k] = Backend.similarity(v, ref)
            if "reid" in sims and "clothing_wb" in sims:
                z = ((sims["reid"] - N["reid"][0]) / N["reid"][1]
                     + (sims["clothing_wb"] - N["clothing_wb"][0])
                     / N["clothing_wb"][1]) / 2.0
                hit = ("reid+clothing", z) if z >= T["fused"] else None
            elif "reid" in sims:
                hit = ("reid", sims["reid"]) if sims["reid"] >= T["reid"] else None
            elif "clothing_wb" in sims:
                hit = (("clothing", sims["clothing_wb"])
                       if sims["clothing_wb"] >= T["clothing_wb"] else None)
            elif "clothing" in sims:
                hit = (("clothing", sims["clothing"])
                       if sims["clothing"] >= T["clothing"] else None)
            else:
                hit = None
            if hit is None:
                continue
            # Rank across entries by margin over the rule's own threshold, so a
            # fused z and a similarity are never compared directly.
            rule = "fused" if hit[0] == "reid+clothing" else (
                "reid" if hit[0] == "reid" else
                ("clothing_wb" if "clothing_wb" in sims else "clothing"))
            margin = hit[1] - T[rule]
            if best is None or margin > best[0]:
                best = (margin, entry, hit[0], hit[1])
        if best is None:
            return None
        _, entry, method, score = best
        return self._emit(track_id, entry.person_id, entry.label, method, score,
                          f"burst of {len(sightings)} sightings "
                          f"[{self.calibration_source}]", frame, box, frame_id)

    def score_tracklet(self, sightings: List[Dict[str, np.ndarray]],
                       entry: "WatchlistEntry") -> Optional[Tuple[float, str]]:
        """How far a burst sits above a typical stranger, for RANKING.

        Thresholding failed on real footage once more than a second or two
        separated the reference from the sighting; ranking held up far better
        (the real person was in the top five 77% of the time at 2-4 s, against
        a 25% chance level). This is the score a search orders by: the mean, over
        the methods available, of standard deviations above the stranger
        average. White-balanced clothing is used in place of plain when both
        exist — they carry the same information, and counting both would
        weight clothing twice.
        """
        # A face, where the burst has one and so does the entry, ranks alone:
        # it is far stronger evidence than appearance, and averaging it with
        # clothing would let a matching shirt lift a stranger's face.
        face, ref = (_mean_unit([s.get("face") for s in sightings]),
                     _mean_unit(entry.vectors("face")))
        if face is not None and ref is not None and face.shape == ref.shape:
            mu, sd = self.fusion_norm.get("face", self.FUSION_NORM["face"])
            return float((Backend.similarity(face, ref) - mu) / sd), "face"
        live = {k: _mean_unit([s.get(k) for s in sightings])
                for k in ("clothing", "clothing_wb", "reid")}
        zs, used = [], []
        for key in ("reid", "clothing_wb", "clothing"):
            if key == "clothing" and "clothing_wb" in used:
                continue
            v, ref = live.get(key), _mean_unit(entry.vectors(key))
            if v is None or ref is None or v.shape != ref.shape:
                continue
            mu, sd = self.fusion_norm.get(key, self.FUSION_NORM[key])
            zs.append((Backend.similarity(v, ref) - mu) / sd)
            used.append(key)
        if not zs:
            return None
        return float(np.mean(zs)), "+".join(used)

    def _load_calibration(self) -> None:
        """Per-camera thresholds written by tools/measure_real_pairs.py."""
        path = self.dir / "identity_calibration.json"
        if not path.exists():
            return
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
            probes = d.get("probes", {})
            off = sorted(k for k, v in probes.items()
                         if k in self.probes and not probe_matches(v, self.probes[k]))
            if off:
                if self.log:
                    self.log.warning(
                        "Identity: calibration file ignored — its %s numbers were measured "
                        "with another version of the model or of the code preparing its "
                        "input. Measure again with tools/measure_real_pairs.py.",
                        "/".join(off))
                return
            self._calibrated = set(probes) or {"clothing", "clothing_wb", "reid"}
            self.tracklet_thresholds.update(
                {k: float(v) for k, v in d.get("thresholds", {}).items()})
            for k, v in d.get("fusion_norm", {}).items():
                self.fusion_norm[k] = (float(v[0]), float(v[1]))
            self.calibration_source = d.get("source", str(path))
        except Exception as e:
            if self.log:
                self.log.warning(f"Identity: calibration file ignored ({e})")

    def signature(self, frame: np.ndarray, box: np.ndarray) -> Optional[np.ndarray]:
        """Appearance vector for linking track fragments to one another.

        Not a watchlist operation — this is what the journey tracker uses to
        decide that the track that just appeared is the person whose track was
        lost two seconds ago. Clothing is preferred over ReID here because it
        survives the small crops that cause most of the ID churn in the first
        place.
        """
        # Balanced clothing first: stitching compares a person with themselves
        # across time, often across a change of lighting between zones, which
        # is precisely what the correction repairs. The journey EMA would be
        # corrupted by mixing balanced and plain vectors; a person whose box
        # fills the frame gets plain signatures, consistently, from the start.
        #
        # One kind of vector per session. This used to fall back to ReID when a
        # box was too small for clothing, so one person's journey could receive
        # a 384-value clothing vector and then a 512-value ReID one. Blending
        # the two raised, the exception took down the whole identity pass, and
        # it went on failing every frame after: on a busy street, matching and
        # journeys stopped 19 s into the clip. ReID is used only when there is
        # no clothing backend at all.
        cloth = self.backends.get("clothing")
        if cloth is not None:
            vec = cloth.embed_balanced(frame, box)
            return vec if vec is not None else cloth.embed(frame, box)
        reid = self.backends.get("reid")
        return reid.embed(frame, box) if reid is not None else None

    def likeness(self, look: Optional[np.ndarray]) -> float:
        """How near one look at somebody's clothing comes to the nearest entry,
        in spreads above a typical stranger. It says whom to compare first, and
        nothing else: a burst decides (decide_tracklet)."""
        entries = list(self.watchlist.values())
        # The lists themselves, not their ids: an id is handed on once its
        # entry is gone, and the next person would be looked for as the last.
        marks = [(v, len(v), "_stale" in e.__dict__) for e in entries
                 for v in (e.embeddings.get("clothing_wb", ()),)]
        if marks != self._ref_marks:
            refs = [_mean_unit(e.vectors("clothing_wb")) for e in entries]
            self._refs, self._ref_marks = [r for r in refs if r is not None], marks
        mu, sd = self.fusion_norm["clothing_wb"]
        near = [Backend.similarity(look, r) for r in self._refs if look is not None and r.shape == look.shape]
        return (max(near) - mu) / sd if near else float("-inf")

    def confirm(self, index: int, is_match: bool, operator: str = "") -> bool:
        """Record a human decision. Nothing downstream should act before this."""
        with self._lock:
            if not 0 <= index < len(self.candidates):
                return False
            c = self.candidates[index]
            c.confirmed = is_match
        self._write_audit("confirmed" if is_match else "rejected",
                          c.person_id, c.label, c.method, c.score,
                          f"track={c.track_id} operator={operator or 'unspecified'}")
        return True

    def pending(self) -> List[Candidate]:
        with self._lock:
            return [c for c in self.candidates if c.confirmed is None]

    # ── persistence ──────────────────────────────────────────
    def _load(self) -> None:
        if not self._wl_path.exists():
            return
        try:
            self._wl_mtime = self._wl_path.stat().st_mtime_ns
            for d in json.loads(self._wl_path.read_text(encoding="utf-8")):
                self.watchlist[d["person_id"]] = WatchlistEntry(**d)
        except Exception as e:
            if self.log:
                self.log.warning(f"Identity: watchlist load failed: {e}")

    def reload_if_changed(self, every_sec: float = 2.0) -> bool:
        """Take in a list another process changed: tools/enrol.py, or another
        camera of the site. Checked at most every few seconds."""
        now = time.monotonic()
        if now - self._wl_checked < every_sec:
            return False
        self._wl_checked = now
        try:
            m: Optional[int] = self._wl_path.stat().st_mtime_ns
        except OSError:
            m = None
        if m == self._wl_mtime:
            return False
        fresh: Dict[str, WatchlistEntry] = {}
        if m is not None:
            try:
                for d in json.loads(self._wl_path.read_text(encoding="utf-8")):
                    fresh[d["person_id"]] = WatchlistEntry(**d)
            except Exception as e:                 # caught mid-write: next time
                if self.log:
                    self.log.warning(f"Identity: the changed watchlist could not be read yet ({e})")
                return False
        with self._lock:
            before = set(self.watchlist)
            self.watchlist = fresh
        self._wl_mtime = m
        self._check_probes()
        if self.log:
            added, gone = sorted(set(fresh) - before), sorted(before - set(fresh))
            self.log.info("Identity: watchlist changed on disk — %d people%s%s", len(fresh),
                          f"; added {', '.join(added)}" if added else "",
                          f"; removed {', '.join(gone)}" if gone else "")
        return True

    def _save(self) -> None:
        """Written whole and then put in place: another process may be reading."""
        tmp = self._wl_path.with_name(f".{self._wl_path.name}.{os.getpid()}")
        try:
            tmp.write_text(
                json.dumps([asdict(e) for e in self.watchlist.values()], indent=2),
                encoding="utf-8")
            for i in range(20):
                try:
                    os.replace(tmp, self._wl_path)
                    break
                except PermissionError:            # Windows: somebody has it open
                    if i == 19:
                        raise
                    time.sleep(0.05)
            self._wl_mtime = self._wl_path.stat().st_mtime_ns
        except Exception as e:
            if self.log:
                self.log.warning(f"Identity: watchlist save failed: {e}")

    def _write_audit(self, action: str, person_id: str, label: str,
                     method: str, score: float, detail: str) -> None:
        """Append-only record of every enrolment, candidate and decision."""
        try:
            new = not self._audit.exists()
            with open(self._audit, "a", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["timestamp", "action", "person_id", "label",
                                "method", "score", "detail"])
                w.writerow([datetime.now().isoformat(timespec="seconds"), action,
                            person_id, label, method, f"{score:.4f}", detail])
        except Exception:
            pass


# ══════════════════════════════════════════════════════════════
#  RUNTIME SUPERVISOR
# ══════════════════════════════════════════════════════════════
class IdentitySupervisor:
    """Runs the engine inside the detection loop, on a budget.

    Checking every tracked person against the watchlist on every frame is not
    affordable: each check is a crop, a resize and an embedding, and the whole
    frame budget on this machine is about 43 ms. So this class does three things
    the engine deliberately does not:

      * Spends a fixed number of checks per second: first on whoever looks like
        somebody on the list, then on the tracks that have gone longest without
        one, who always keep a place. Nobody is starved, and the cost stays
        flat whether the scene holds three people or forty.
      * Measures capability at the camera's native resolution rather than on the
        downscaled detection frame, and looks at the person there: on a
        high-resolution source the crop carries real detail the detection
        frame threw away (enlarging it further measured as no gain — AutoZoom).
      * Feeds the journey tracker, so a candidate arrives attached to a route
        through the building rather than to a bare track id that lasts a second
        and a half.
    """

    SIGNATURE_EVERY_SEC = 0.5     # appearance refresh per track, for stitching
    # At most this many journey signatures per frame, longest-waiting first.
    # Without a cap the cost fed itself: once a frame took longer than 0.5 s,
    # every person in view was due a signature on every frame, which kept the
    # frame slow.
    MAX_SIGNATURES_PER_FRAME = 6
    # A burst is six sightings about 1/12 s apart — half a second, inside the
    # ~1.5 s a tracker id survives on crowded footage. Spacing them further
    # apart measured no better and most tracks did not live long enough to
    # finish. Several bursts run at once so a crowd is not served one person
    # at a time. Both intervals are times, converted with the video's frame
    # rate: as frame counts they meant different things on every camera.
    # Three: a fourth took 8 ms more of every pass and found nobody new.
    MAX_BURSTS = 3
    BURST_TIMEOUT_SEC = 1.0       # a burst whose track vanishes is abandoned
    # Waiting in turn, the right person could be out of the picture before
    # theirs came: in a street twenty others stand in line, and the far crowd's
    # broken tracks join it at the front all the time. So whoever looks like an
    # entry at one look (engine.likeness, on the signature the journeys take
    # anyway) goes first, and again soon. One place stays the line's all the
    # same, so that many look-alikes cannot keep everybody else waiting.
    ALIKE = 1.0                   # spreads above a typical stranger
    ALIKE_AGAIN_SEC = 1.0
    FACE_EVERY_SEC = 1.0          # face stays single-frame: it identifies

    def __init__(self, engine: "IdentityEngine", journey=None, alerts=None,
                 checks_per_sec: float = 6.0, autozoom: Optional[AutoZoom] = None,
                 logger=None, video_fps: float = 24.0):
        self.engine = engine
        self.burst_step = burst_frame_step(video_fps)
        self.burst_timeout = max(2, int(round(
            (video_fps if video_fps and video_fps > 0 else 24.0) * self.BURST_TIMEOUT_SEC)))
        self.journey = journey
        self.alerts = alerts
        self.autozoom = autozoom
        self.log = logger
        self.checks_per_sec = max(0.5, float(checks_per_sec))
        self._budget = 0.0
        self._last_tick = time.monotonic()
        self._last_check: Dict[int, float] = {}
        self._last_sig: Dict[int, float] = {}
        self._seen_frames: Dict[int, int] = defaultdict(int)
        self._bursts: Dict[int, Dict[str, Any]] = {}
        self._last_face: Dict[int, float] = {}
        self._alike: Dict[int, float] = {}
        self.checks = 0               # decisions made
        self.candidates = 0
        self.zoomed = 0
        self.bursts_abandoned = 0
        self._signed = False          # did the last pass take a signature?
        # Called with (candidate, track id, alert or None) after each one is
        # handled: how the other cameras of a site get told (handover.py).
        self.on_hit = None

    def look(self, frame: np.ndarray) -> None:
        """What the signatures need of the whole picture, ahead of process():
        the app does it beside the networks, on another thread. Only after a
        pass that took a signature, as in a crowd nearly every one does."""
        clothing = self.engine.backends.get("clothing")
        if self._signed and clothing is not None:
            clothing.look(frame)

    # ── per-frame entry point ────────────────────────────────
    def process(self, frame: np.ndarray, boxes: np.ndarray,
                track_ids: Optional[np.ndarray],
                pose: Optional[Tuple] = None,
                pose_scale: Tuple[float, float] = (1.0, 1.0),
                frame_id: int = 0,
                zone_of=None) -> Dict[str, Any]:
        """One pass over the tracked people. Returns state for the HUD and API."""
        out: Dict[str, Any] = {
            "capability": {}, "track_person": {}, "flagged": {},
            "checks": self.checks, "candidates": self.candidates,
            "zoomed": self.zoomed,
        }
        try:
            self.engine.reload_if_changed()
        except Exception as e:
            if self.log:
                self.log.warning(f"Identity: watchlist reload failed: {e}")
        if track_ids is None or len(boxes) == 0:
            return out

        now = time.monotonic()
        self._budget = min(
            self.checks_per_sec,                       # never bank more than 1 s
            self._budget + (now - self._last_tick) * self.checks_per_sec)
        self._last_tick = now

        tracked = [(i, int(t)) for i, t in enumerate(track_ids) if int(t) >= 0]
        cap_counts: Dict[str, int] = {}
        queue: List[Tuple[float, int, int]] = []       # (last check, idx, tid)
        due = sorted((self._last_sig.get(tid, -1e9), tid) for _, tid in tracked
                     if now - self._last_sig.get(tid, -1e9) >= self.SIGNATURE_EVERY_SEC)
        sign_now = {tid for _, tid in due[:self.MAX_SIGNATURES_PER_FRAME]}
        self._signed = bool(sign_now)

        for i, tid in tracked:
            self._seen_frames[tid] += 1
            cap = self._capability(boxes[i], tid, pose, pose_scale)
            best = cap.best or ("clothing" if cap.clothing else "none")
            cap_counts[best] = cap_counts.get(best, 0) + 1

            if self.journey is not None:
                sig = None
                if tid in sign_now:
                    self._last_sig[tid] = now
                    sig = self.engine.signature(frame, boxes[i])
                    if self.engine.watchlist:
                        self._alike[tid] = self.engine.likeness(sig)
                zone = zone_of(boxes[i]) if zone_of else ""
                uid = self.journey.observe(tid, boxes[i], frame_id,
                                           zone=zone, signature=sig)
                out["track_person"][tid] = uid
                person = self.journey.person(uid)
                if person is not None and person.label:
                    out["flagged"][tid] = person.label

            if not self.engine.watchlist:
                continue
            # Face identifies from one good frame, and averaging it has not
            # been measured here, so it keeps its single-frame path.
            if (cap.face and "face" in self.engine.backends
                    and now - self._last_face.get(tid, -1e9) >= self.FACE_EVERY_SEC):
                self._last_face[tid] = now
                self._check_one(frame, boxes[i], tid, frame_id, iod=cap.iod)
            if tid in self._bursts:
                self._advance(tid, frame, boxes[i], frame_id)
            elif cap.clothing or cap.reid:
                queue.append((self._last_check.get(tid, -1e9), i, tid))

        # Start new bursts: whoever looks like an entry first, then the least
        # recently decided — someone standing at the back is not ignored forever
        # because newer tracks keep arriving. A burst whose track is not in this
        # picture costs nothing now, so it does not keep anybody waiting.
        here = {tid for _, tid in tracked}
        running = [b["alike"] for tid, b in self._bursts.items() if tid in here]
        line = [(i, tid, False) for _, i, tid in sorted(queue, key=lambda c: c[0])]
        alike = [(i, tid, True) for _, i, tid in
                 sorted((-self._alike.get(tid, -1e9), i, tid) for last, i, tid in queue
                        if self._alike.get(tid, -1e9) >= self.ALIKE and now - last >= self.ALIKE_AGAIN_SEC)]
        # The line's own place is filled before any other.
        for i, tid, by_look in (*(line[:1] if all(running) else ()), *alike, *line):
            if self._budget < 1.0 or len(running) >= self.MAX_BURSTS:
                break
            if tid in self._bursts or (by_look and sum(running) >= self.MAX_BURSTS - 1):
                continue
            self._budget -= 1.0
            self._last_check[tid] = now
            self._bursts[tid] = {"sightings": [], "last": -10 ** 9, "alike": by_look}
            running.append(by_look)
            self._advance(tid, frame, boxes[i], frame_id)

        for tid in [t for t, b in self._bursts.items()
                    if frame_id - b["last"] > self.burst_timeout]:
            self._bursts.pop(tid, None)
            self.bursts_abandoned += 1

        self._forget(t for _, t in tracked)
        out.update(capability=cap_counts, checks=self.checks,
                   candidates=self.candidates, zoomed=self.zoomed)
        return out

    def _advance(self, tid: int, frame: np.ndarray, box: np.ndarray,
                 frame_id: int) -> None:
        """Add a sighting to a running burst; decide when it is complete."""
        b = self._bursts[tid]
        if frame_id - b["last"] < self.burst_step:
            return
        b["last"] = frame_id
        s = self.engine.sighting(frame, box)
        if s:
            b["sightings"].append(s)
        if len(b["sightings"]) < self.engine.TRACKLET_SIGHTINGS:
            return
        self._bursts.pop(tid, None)
        self.checks += 1
        cand = self.engine.decide_tracklet(tid, b["sightings"], frame, box, frame_id)
        if cand is not None:
            self._handle(cand, frame, box, tid, frame_id)

    # ── one person ───────────────────────────────────────────
    def _check_one(self, frame: np.ndarray, box: np.ndarray, tid: int,
                   frame_id: int, iod: float = 0.0) -> None:
        self.checks += 1
        sub, sub_box, scale = frame, box, 1.0
        # With upscaling off (the measured default) the zoom crop is only a
        # padded native crop of the frame this already is — and cropping would
        # discard the scene the clothing white balance is estimated from.
        if self.autozoom is not None and self.autozoom.max_upscale > 1.0:
            z = self.autozoom.crop(frame, box)
            if z is not None:
                sub, sub_box, scale = z
                if scale > 1.01:
                    self.zoomed += 1

        # Capability is re-measured for the crop, because that is the image the
        # backends will actually see. The eye distance comes from the pose pass
        # (already in this frame's pixels) times the crop's enlargement. It
        # used to be re-measured here without the pose keypoints, which read
        # 0 px and switched face matching off for everyone it had just let in.
        cap = Capability(iod * scale, float(sub_box[3] - sub_box[1]),
                         self._seen_frames[tid])
        cand = self.engine.check(sub, sub_box, tid, cap, frame_id=frame_id)
        if cand is not None:
            self._handle(cand, frame, box, tid, frame_id)

    def _handle(self, cand: "Candidate", frame, box, tid: int, frame_id: int) -> None:
        """Attach a candidate to its journey and raise the alert."""
        self.candidates += 1

        uid, route = 0, ""
        if self.journey is not None:
            uid = self.journey.on_match(tid, cand.label, cand.method,
                                        cand.score, frame_id) or 0
            person = self.journey.person(uid)
            route = person.summary(so_far=True) if person is not None else ""

        alert = None
        if self.alerts is not None:
            alert = self.alerts.raise_alert(
                label=cand.label, person_id=cand.person_id, method=cand.method,
                score=cand.score, track_id=tid, frame=frame, box=box,
                person_uid=uid, frame_id=frame_id, journey=route)
        if self.on_hit is not None:
            try:
                self.on_hit(cand, tid, alert)
            except Exception as e:
                if self.log:
                    self.log.warning(f"Identity: telling the other cameras failed: {e}")

    def _capability(self, box: np.ndarray, tid: int, pose, pose_scale
                    ) -> Capability:
        """What this detection supports, in the frame it was taken from."""
        iod = self._iod_for(box, pose, pose_scale) if pose is not None else 0.0
        return Capability(iod, float(box[3] - box[1]), self._seen_frames[tid])

    @staticmethod
    def _iod_for(box: np.ndarray, pose, pose_scale) -> float:
        """Eye-to-eye distance for whichever pose detection covers this box.

        The pose pass runs on the downscaled frame, so its keypoints are scaled
        up to the frame the box lives in before the distance is taken. Measuring
        it in the small frame would understate the available detail by exactly
        the downscale factor, and the gate would then refuse methods the camera
        can actually support.
        """
        pboxes, kps_all, kps_conf = pose
        if pboxes is None or kps_all is None or len(kps_all) == 0:
            return 0.0
        sx, sy = pose_scale
        cx = (box[0] + box[2]) / 2.0
        cy = (box[1] + box[3]) / 2.0
        best_i, best_d = -1, float("inf")
        for i, pb in enumerate(pboxes):
            pcx = (pb[0] + pb[2]) / 2.0 * sx
            pcy = (pb[1] + pb[3]) / 2.0 * sy
            d = math.hypot(pcx - cx, pcy - cy)
            if d < best_d:
                best_i, best_d = i, d
        if best_i < 0 or best_d > max(float(box[2] - box[0]), 20.0):
            return 0.0
        kps = kps_all[best_i]
        if len(kps) < 3:
            return 0.0
        conf = kps_conf[best_i] if kps_conf is not None else None
        if conf is not None and (conf[1] < 0.3 or conf[2] < 0.3):
            return 0.0
        le, re = kps[1], kps[2]
        if (le[0] < 1 and le[1] < 1) or (re[0] < 1 and re[1] < 1):
            return 0.0
        return float(math.hypot((le[0] - re[0]) * sx, (le[1] - re[1]) * sy))

    def _forget(self, live_ids) -> None:
        """Bounded bookkeeping — tracker ids climb forever on a live camera."""
        if len(self._seen_frames) < 500:
            return
        live = set(live_ids)
        for d in (self._last_check, self._last_sig, self._seen_frames, self._alike):
            for k in [k for k in d if k not in live]:
                d.pop(k, None)
