"""The buttons of device-module-test, able to tell short and long presses apart."""

from devices import GpioButton, SimulatedButton

SHORT, LONG = "short", "long"


class SimulatedPressButton(SimulatedButton):
    """The Enter key, with l + Enter as the long press."""

    def wait_for_press(self):
        """Return SHORT or LONG, None when the user wants to quit."""
        while True:
            try:
                key = input("\nEnter = objects, l + Enter = describe scene, "
                            "q + Enter = quit: ").strip().lower()
            except EOFError:
                return None
            if key in ("", "l", "q"):
                return {"": SHORT, "l": LONG, "q": None}[key]


class GpioPressButton(GpioButton):
    def __init__(self, gpio, long_press_seconds):
        super().__init__(gpio)
        self.long_press_seconds = long_press_seconds

    def wait_for_press(self):
        """Return SHORT on release, or LONG as soon as it was held long enough."""
        self.button.wait_for_press()
        released = self.button.wait_for_release(self.long_press_seconds)
        return SHORT if released else LONG


def create_button(devices, long_press_seconds):
    if devices["button"] == "simulated":
        return SimulatedPressButton()
    return GpioPressButton(devices["button_gpio"], long_press_seconds)
