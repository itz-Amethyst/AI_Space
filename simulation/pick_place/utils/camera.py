import numpy as np
import cv2

def depth_to_rgb(depth):
    depth = depth.astype(np.float32)

    valid = np.isfinite(depth)

    if valid.sum() == 0:
        return np.zeros((*depth.shape, 3), dtype=np.uint8)

    d_min = depth[valid].min()
    d_max = depth[valid].max()

    depth_norm = (depth - d_min) / (d_max - d_min + 1e-8)
    depth_vis = (255 * (1.0 - depth_norm)).astype(np.uint8)

    return cv2.cvtColor(depth_vis, cv2.COLOR_GRAY2RGB)


def save_video(frames, filename, fps=60):
    if len(frames) == 0:
        return

    h, w = frames[0].shape[:2]

    writer = cv2.VideoWriter(
        filename,
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (w, h),
    )

    for frame in frames:
        writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    writer.release()
