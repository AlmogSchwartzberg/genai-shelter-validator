"""Run: pytest Code/test_faster_rcnn.py  (no torch: only the box conversion and the matching)."""
from pathlib import Path

import numpy as np

import faster_rcnn


def test_labels_become_pixel_boxes():
    classes, boxes = faster_rcnn.to_xyxy("1 0.5 0.5 0.2 0.4\n0 0.1 0.1 0.2 0.2\n", 1000, 500)
    assert classes.tolist() == [1, 0]
    np.testing.assert_allclose(boxes, [[400, 150, 600, 350], [0, 0, 200, 100]], atol=1e-3)


def test_photo_with_no_boxes():
    classes, boxes = faster_rcnn.to_xyxy("", 960, 960)
    assert classes.shape == (0,) and boxes.shape == (0, 4)


def test_label_file_in_both_folder_layouts():
    # the test photos: <part>/images/x.png; a fold: images/<part>/x.png
    assert faster_rcnn.label_file("data/test/images/a.jpg.png") == Path("data/test/labels/a.jpg.txt")
    assert faster_rcnn.label_file("cv/fold_0/images/val/a.png") == Path("cv/fold_0/labels/val/a.txt")


def hits(pred_classes, pred_boxes, true_classes, true_boxes):
    """How many of the 10 IoU levels (0.50 ... 0.95) each detection passes."""
    return faster_rcnn.match(pred_classes, pred_boxes, true_classes, true_boxes).sum(1).tolist()


def test_one_object_is_matched_once():
    assert hits([0, 0], [[0, 0, 10, 10], [0, 0, 10, 10]], [0], [[0, 0, 10, 10]]) == [10, 0]


def test_looser_box_passes_only_the_low_levels():
    assert hits([0], [[0, 0, 10, 6.2]], [0], [[0, 0, 10, 10]]) == [3]  # IoU 0.62: 0.50, 0.55, 0.60


def test_wrong_class_or_no_object_is_not_a_hit():
    assert hits([1], [[0, 0, 10, 10]], [0], [[0, 0, 10, 10]]) == [0]
    assert hits([0], [[0, 0, 10, 10]], [], []) == [0]


def test_later_detection_takes_the_level_the_first_one_missed():
    # the more confident box is loose (IoU 0.62), the second is exact: it gets the levels above 0.60
    assert hits([0, 0], [[0, 0, 10, 6.2], [0, 0, 10, 10]], [0], [[0, 0, 10, 10]]) == [3, 7]
