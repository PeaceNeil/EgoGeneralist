import numpy as np


UPPER_BODY = [
    "hip",
    "spine1",
    "spine2",
    "spine3",
    "spine4",
    "spine5",
    "spine6",
    "spine7",
    "neck1",
    "neck2",
    "neck3",
    "neck4",
    "leftShoulder",
    "leftArm",
    "leftForearm",
    "leftHand",
    "rightShoulder",
    "rightArm",
    "rightForearm",
    "rightHand",
]

RIGHT_LITTLE = [
    "rightLittleFingerMetacarpal",
    "rightLittleFingerKnuckle",
    "rightLittleFingerIntermediateBase",
    "rightLittleFingerIntermediateTip",
    "rightLittleFingerTip",
]
RIGHT_RING = [
    "rightRingFingerMetacarpal",
    "rightRingFingerKnuckle",
    "rightRingFingerIntermediateBase",
    "rightRingFingerIntermediateTip",
    "rightRingFingerTip",
]
RIGHT_MIDDLE = [
    "rightMiddleFingerMetacarpal",
    "rightMiddleFingerKnuckle",
    "rightMiddleFingerIntermediateBase",
    "rightMiddleFingerIntermediateTip",
    "rightMiddleFingerTip",
]
RIGHT_INDEX = [
    "rightIndexFingerMetacarpal",
    "rightIndexFingerKnuckle",
    "rightIndexFingerIntermediateBase",
    "rightIndexFingerIntermediateTip",
    "rightIndexFingerTip",
]
RIGHT_THUMB = [
    "rightThumbKnuckle",
    "rightThumbIntermediateBase",
    "rightThumbIntermediateTip",
    "rightThumbTip",
]

LEFT_LITTLE = [name.replace("right", "left", 1) for name in RIGHT_LITTLE]
LEFT_RING = [name.replace("right", "left", 1) for name in RIGHT_RING]
LEFT_MIDDLE = [name.replace("right", "left", 1) for name in RIGHT_MIDDLE]
LEFT_INDEX = [name.replace("right", "left", 1) for name in RIGHT_INDEX]
LEFT_THUMB = [name.replace("right", "left", 1) for name in RIGHT_THUMB]

EGODEX_UPPER_BODY_HANDS = (
    UPPER_BODY
    + LEFT_LITTLE
    + LEFT_RING
    + LEFT_MIDDLE
    + LEFT_INDEX
    + LEFT_THUMB
    + RIGHT_LITTLE
    + RIGHT_RING
    + RIGHT_MIDDLE
    + RIGHT_INDEX
    + RIGHT_THUMB
)

EGODEX_ARMS_HANDS = (
    [
        "leftShoulder",
        "leftArm",
        "leftForearm",
        "leftHand",
        "rightShoulder",
        "rightArm",
        "rightForearm",
        "rightHand",
    ]
    + LEFT_LITTLE
    + LEFT_RING
    + LEFT_MIDDLE
    + LEFT_INDEX
    + LEFT_THUMB
    + RIGHT_LITTLE
    + RIGHT_RING
    + RIGHT_MIDDLE
    + RIGHT_INDEX
    + RIGHT_THUMB
)

# The only retained torso point connects both shoulder chains for a coherent
# rendered/decoded graph; the remaining torso and neck joints are excluded.
EGODEX_SHOULDER_ARMS_HANDS = tuple(["spine7"] + list(EGODEX_ARMS_HANDS))

JOINT_PRESETS = {
    "egodex_upper_body_hands": EGODEX_UPPER_BODY_HANDS,
    "egodex_arms_hands": EGODEX_ARMS_HANDS,
    "egodex_shoulder_arms_hands": EGODEX_SHOULDER_ARMS_HANDS,
}


def _normalize(v: np.ndarray, eps: float = 1e-8) -> np.ndarray | None:
    norm = float(np.linalg.norm(v))
    if norm < eps:
        return None
    return v / norm


def _mean_joint_position(data: np.lib.npyio.NpzFile, joint_name: str, num_frames: int) -> np.ndarray | None:
    if joint_name not in data.files:
        return None
    value = data[joint_name][:num_frames]
    pts = value[:, :3, 3] if value.ndim == 3 else value[:, :3]
    valid = np.isfinite(pts).all(axis=1)
    if not np.any(valid):
        return None
    return np.mean(pts[valid], axis=0)


def _mean_joint_vector(data: np.lib.npyio.NpzFile, joint_a: str, joint_b: str, num_frames: int) -> np.ndarray | None:
    a = _mean_joint_position(data, joint_a, num_frames)
    b = _mean_joint_position(data, joint_b, num_frames)
    if a is None or b is None:
        return None
    return b - a


def build_spine6_canonical_frame(data: np.lib.npyio.NpzFile, num_frames: int) -> dict[str, np.ndarray]:
    origin = _mean_joint_position(data, "spine6", num_frames)
    if origin is None:
        for fallback in ["spine5", "spine7", "spine4", "spine3", "hip"]:
            origin = _mean_joint_position(data, fallback, num_frames)
            if origin is not None:
                break
    if origin is None:
        origin = np.zeros(3, dtype=np.float32)

    up_candidates = []
    for lower, upper in [
        ("hip", "neck4"),
        ("hip", "spine7"),
        ("spine1", "neck4"),
        ("spine3", "spine6"),
        ("spine4", "neck4"),
    ]:
        vec = _mean_joint_vector(data, lower, upper, num_frames)
        if vec is not None:
            up_candidates.append(vec)
    up = _normalize(np.mean(up_candidates, axis=0)) if up_candidates else None
    if up is None:
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    right = _mean_joint_vector(data, "leftShoulder", "rightShoulder", num_frames)
    if right is None:
        right = _mean_joint_vector(data, "leftHand", "rightHand", num_frames)
    if right is None:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    right = right - np.dot(right, up) * up
    right = _normalize(right)
    if right is None:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(right, up))) > 0.9:
            right = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        right = _normalize(right - np.dot(right, up) * up)

    forward = _normalize(np.cross(right, up))
    if forward is None:
        forward = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    right = _normalize(np.cross(up, forward))

    axes = np.stack([right, up, forward], axis=0).astype(np.float32)
    return {
        "origin": origin.astype(np.float32),
        "axes": axes,
    }


def matrix_to_rotation_6d(matrix: np.ndarray) -> np.ndarray:
    return matrix[..., :3, :2].reshape(*matrix.shape[:-2], 6)
