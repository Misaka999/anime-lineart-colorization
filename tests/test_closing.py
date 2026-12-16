"""Exercise the segmentation barriers without loading a model or dataset."""

import unittest

import numpy as np
from scipy.ndimage import label

from BasicPBC.paint.closing import assign_bridge_labels, closing_bridges


class ClosingTests(unittest.TestCase):
    def test_short_gap_separates_regions_without_drawing_a_new_stroke(self):
        line = np.zeros((11, 11, 4), dtype=np.uint8)
        line[:, 5, 3] = 255
        line[5, 5, 3] = 0
        original = line.copy()
        fill = line[:, :, 3] < 127
        self.assertEqual(label(fill)[1], 1)

        bridges = closing_bridges(line)
        np.testing.assert_array_equal(np.argwhere(bridges), [[5, 5]])
        labels, count = label(fill & ~bridges)
        self.assertEqual(count, 2)
        assign_bridge_labels(labels, bridges)
        self.assertIn(labels[5, 5], (1, 2))
        self.assertNotEqual(labels[5, 4], labels[5, 6])
        self.assertTrue((labels[~fill] == 0).all())
        np.testing.assert_array_equal(line, original)

    def test_kernel_controls_gap_size(self):
        line = np.zeros((15, 15, 4), dtype=np.uint8)
        line[:, 7, 3] = 127
        line[6:9, 7, 3] = 126
        self.assertFalse(closing_bridges(line, size=3).any())
        self.assertEqual(closing_bridges(line, size=5).sum(), 3)
        with self.assertRaises(ValueError):
            closing_bridges(line, size=2)

    def test_only_bridges_receive_nearest_nonzero_label(self):
        labels = np.array([[6, 0, 0, 0, 9]])
        bridges = np.array([[False, True, False, True, False]])
        assign_bridge_labels(labels, bridges)
        np.testing.assert_array_equal(labels, [[6, 6, 0, 9, 9]])

    def test_no_surviving_region(self):
        labels = np.zeros((4, 4), dtype=int)
        assign_bridge_labels(labels, np.ones_like(labels, dtype=bool))
        self.assertFalse(labels.any())
