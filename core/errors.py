"""Errors shown to the user as they are (no GUI, no robot code: the G1 agent imports this too)."""


class StepError(ValueError):
    """A step cannot be built, or a robot action is refused; the message is shown to the user as is."""
