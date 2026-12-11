import unittest
import numpy as np
from stitch import blend, crop, features, largest_valid_rectangle


class StitchTests(unittest.TestCase):
    def test_rectangle(self):
        mask = np.array([[0, 1, 1], [1, 1, 1]], bool)
        self.assertEqual(largest_valid_rectangle(mask), (1, 0, 2, 2))

    def test_empty_scene(self):
        with self.assertRaises(ValueError):
            features(np.zeros((100, 100, 3), np.uint8))

    def test_black_is_valid(self):
        black = np.zeros((32, 48, 3), np.uint8)
        image, mask = blend(black, black, np.eye(3))
        self.assertTrue(mask.all())
        self.assertEqual(crop(image, mask, 0).shape, black.shape)

    def test_translation(self):
        pixels = np.full((24, 32, 3), 128, np.uint8)
        transform = np.eye(3)
        transform[0, 2] = -12
        image, mask = blend(pixels, pixels, transform)
        self.assertEqual(crop(image, mask, 0).shape, (24, 44, 3))
