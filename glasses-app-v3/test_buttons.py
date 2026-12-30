"""Tests of short, long and double presses, without models. Run: python -m unittest -v"""

import threading
import time
import unittest
from unittest import mock

from gpiozero import Device
from gpiozero.pins.mock import MockFactory

import glasses  # makes the modules next to this folder importable
from buttons import DOUBLE, LONG, SHORT, GpioPressButton, SimulatedPressButton


class GpioTest(unittest.TestCase):
    def setUp(self):
        Device.pin_factory = MockFactory()
        self.button = GpioPressButton(17, long_press_seconds=0.5, double_press_seconds=0.4)
        self.pin = Device.pin_factory.pin(17)

    def tearDown(self):
        self.button.close()
        Device.pin_factory.reset()

    def hold(self, seconds):
        """Press now and release later. Returns (kind of press, seconds until known)."""
        self.pin.drive_low()
        release = threading.Timer(seconds, self.pin.drive_high)
        release.start()
        start = time.monotonic()
        kind = self.button.wait_for_press()
        known = time.monotonic() - start
        self.button.wait_for_release()
        release.join()
        return kind, known

    def test_short_press(self):
        self.assertEqual(self.hold(0.15)[0], SHORT)

    def test_long_press_is_known_before_release(self):
        kind, known = self.hold(1.5)
        self.assertEqual(kind, LONG)
        self.assertLess(known, 1.2)

    def tap_twice(self, pause, second=0.12):
        """Press twice. Returns the kinds of press that were understood."""
        steps = ((0, self.pin.drive_low), (0.12, self.pin.drive_high),
                 (0.12 + pause, self.pin.drive_low), (0.12 + pause + second, self.pin.drive_high))
        timers = [threading.Timer(0.05 + seconds, step) for seconds, step in steps]
        for timer in timers:
            timer.start()
        kinds = [self.button.wait_for_press()]
        self.button.wait_for_release()
        if any(timer.is_alive() for timer in timers):
            kinds.append(self.button.wait_for_press())
            self.button.wait_for_release()
        for timer in timers:
            timer.join()
        return kinds

    def test_double_press(self):
        self.assertEqual(self.tap_twice(pause=0.15), [DOUBLE])

    def test_second_press_may_be_held(self):
        self.assertEqual(self.tap_twice(pause=0.15, second=1), [DOUBLE])

    def test_slow_second_press_is_a_new_press(self):
        self.assertEqual(self.tap_twice(pause=0.8), [SHORT, SHORT])

    def test_holding_counts_once(self):
        self.assertEqual(self.hold(1)[0], LONG)
        self.assertEqual(self.hold(0.15)[0], SHORT)


class SimulatedTest(unittest.TestCase):
    def test_keys(self):
        with mock.patch("builtins.input", side_effect=["", "L", "x", "d", "q", EOFError]):
            button = SimulatedPressButton()
            self.assertEqual([button.wait_for_press() for _ in range(5)],
                             [SHORT, LONG, DOUBLE, None, None])


if __name__ == "__main__":
    unittest.main()
