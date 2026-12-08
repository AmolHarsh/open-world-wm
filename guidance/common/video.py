"""Video frames as RGB uint8 arrays, decoded with OpenCV. Shared by all models."""


def iter_video(path):
    """The frames of a video, one by one."""
    import cv2
    cap = cv2.VideoCapture(path)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        yield cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)


def read_video(path):
    """All frames of a video as a list."""
    return list(iter_video(path))
