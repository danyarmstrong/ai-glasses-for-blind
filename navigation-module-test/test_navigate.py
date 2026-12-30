"""Tests of the decisions, without models. Run: python -m unittest -v"""

import unittest

import numpy as np

import navigate

CONFIG = {"path_width": 1.0, "side_width": 1.5, "max_distance": 5, "camera_view": 70}


class JudgeTest(unittest.TestCase):
    """A made-up view of 20 x 60 cells: every direction is 20 cells wide."""

    def setUp(self):
        self.names = np.full((20, 60), "floor", dtype="<U20")
        self.depth = np.full((20, 60), 3.0)
        self.right = np.tile(np.repeat([-1.0, 0.0, 1.0], 20), (20, 1))
        self.below = np.full((20, 60), 1.0)

    def put(self, name, rows, columns, meters, below=1.0):
        self.names[rows, columns] = name
        self.depth[rows, columns] = meters
        self.below[rows, columns] = below

    def say(self):
        ways, warnings, _ = navigate.judge(
            self.names, self.depth, self.right, self.below, CONFIG)
        return navigate.describe(ways, warnings)

    def test_nothing_in_the_way(self):
        self.assertEqual(self.say(), "Ahead: no obstacle seen, check for steps. "
                                     "Left: no obstacle seen. Right: no obstacle seen.")

    def test_nearest_obstacle_per_direction(self):
        self.put("chair", slice(0, 5), slice(22, 30), 2)
        self.put("wall", slice(5, 10), slice(22, 30), 4)
        self.put("door", slice(0, 5), slice(45, 50), 1)
        self.assertEqual(self.say(), "Ahead: chair, 2 meters. Left: no obstacle seen. "
                                     "Right: door, 1 meter.")

    def test_warnings_come_first_and_nearest_first(self):
        self.put("road", slice(0, 5), slice(42, 50), 4)
        self.put("stairs", slice(0, 5), slice(10, 30), 2)
        self.assertTrue(self.say().startswith(
            "Warning: stairs ahead and on the left, 2 meters. "
            "Warning: road on the right, 4 meters. Ahead: no obstacle seen. "))

    def test_too_far_away(self):
        self.put("car", slice(0, 5), slice(22, 30), 5.5)
        self.assertNotIn("car", self.say())

    def test_head_height_counts_but_not_above_the_head(self):
        self.put("tree", slice(0, 5), slice(22, 30), 2, below=-0.2)
        self.assertIn("Ahead: tree", self.say())
        self.put("tree", slice(0, 5), slice(22, 30), 2, below=-1.0)
        self.assertNotIn("tree", self.say())

    def test_single_odd_cells_are_ignored(self):
        self.put("person", slice(0, 1), slice(22, 25), 1)
        self.assertNotIn("person", self.say())

    def test_never_guesses_without_ground(self):
        self.put("sky", slice(None), slice(20, 40), 3)
        self.assertIn("Ahead: not sure.", self.say())
        self.names[:] = "sky"
        self.assertEqual(self.say(), "Cannot see the ground. Look down a little and try again.")

    def test_place_from_distance(self):
        depth = np.full((3, 3), 2.0)
        x = y = np.array([0.0, 0.5, 1.0])
        right, below = navigate.locate(depth, x, y, (100, 100), {"camera_view": 90})
        np.testing.assert_allclose(right[0], [-2, 0, 2], atol=1e-9)
        np.testing.assert_allclose(below[:, 0], [-2, 0, 2], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
