import numpy as np

from hybrid_av.sensors.dvs import events_to_frame


def test_events_to_frame_counts():
    ev = np.array([[5, 7, 1.0, 1], [5, 7, 1.0, 1], [5, 7, 0.95, 1], [5, 7, 0.5, 1], [2, 3, 1.0, -1]], float)
    f = events_to_frame(ev, (20, 30), 0.1)
    assert f.shape == (20, 30, 2) and f.dtype == np.float32
    assert f[7, 5, 0] == 3  # the t = 0.5 event is outside the window
    assert f[3, 2, 1] == 1


def test_events_to_frame_empty():
    f = events_to_frame(np.zeros((0, 4)), (20, 30), 0.1)
    assert f.shape == (20, 30, 2) and not f.any()
