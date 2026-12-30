"""The buttons of device-module-test, able to tell short, long and double presses apart."""

from devices import GpioButton, SimulatedButton

SHORT, LONG, DOUBLE = "short", "long", "double"


class SimulatedPressButton(SimulatedButton):
    """The Enter key, with l + Enter as the long and d + Enter as the double press."""

    def wait_for_press(self):
        """Return SHORT, LONG or DOUBLE, None when the user wants to quit."""
        while True:
            try:
                key = input("\nEnter = objects, l + Enter = describe scene, "
                            "d + Enter = guide, q + Enter = quit: ").strip().lower()
            except EOFError:
                return None
            if key in ("", "l", "d", "q"):
                return {"": SHORT, "l": LONG, "d": DOUBLE, "q": None}[key]


class GpioPressButton(GpioButton):
    def __init__(self, gpio, long_press_seconds, double_press_seconds):
        super().__init__(gpio)
        self.long_press_seconds = long_press_seconds
        self.double_press_seconds = double_press_seconds

    def wait_for_press(self):
        """Return LONG or DOUBLE as soon as it is certain, SHORT after the time in
        which a second press could have followed."""
        self.button.wait_for_press()
        if not self.button.wait_for_release(self.long_press_seconds):
            return LONG
        return DOUBLE if self.button.wait_for_press(self.double_press_seconds) else SHORT


def create_button(devices, long_press_seconds, double_press_seconds):
    if devices["button"] == "simulated":
        return SimulatedPressButton()
    return GpioPressButton(devices["button_gpio"], long_press_seconds, double_press_seconds)
