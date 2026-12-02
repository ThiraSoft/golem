"""Measures the jump where clips of a video join.

    python ref/wan/joins.py video.mp4 JOIN [JOIN...]

JOIN is the index of the first frame of a new clip. For every pair of
frames side by side, the mean absolute difference of their luma (0 to 255);
printed: the difference into each join, the median of all the others, and
the three before and after each join. A clip that goes on without a "stop
and go" has its joins near the median.
"""

import subprocess
import sys

import numpy as np


def frames(path):
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=width,height", "-of", "csv=p=0", path], capture_output=True, text=True, check=True)
    w, h = map(int, probe.stdout.strip().split(","))
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w).astype(np.float32)


def main():
    path, joins = sys.argv[1], [int(j) for j in sys.argv[2:]]
    f = frames(path)
    d = np.abs(f[1:] - f[:-1]).mean(axis=(1, 2))  # d[i]: frame i to i + 1
    into = {j - 1 for j in joins}
    others = [v for i, v in enumerate(d) if i not in into]
    med = float(np.median(others))
    print("%s: %d frames, median difference %.2f" % (path, len(f), med))
    for j in joins:
        around = " ".join("%.2f" % v for v in d[max(j - 4, 0):j + 3])
        print("  join at %d: %.2f (%.1f× the median); around: %s" % (j, d[j - 1], d[j - 1] / med, around))


if __name__ == "__main__":
    main()
