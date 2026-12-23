"""Training sets. Each arm is a list of (dataset, first episode, last episode). Every arm trains with the same steps and settings."""

REAL = [("demos", 0, 6)]
ARMS = {
    "A6": REAL,  # the 6 accepted takes
    "B50": [("demos", 0, 50)],  # the same 6 + 44 adapted copies
}
CAMERAS = ("overhead", "wrist_left", "wrist_right")
W, H, EVERY, CHUNK, EXECUTE = (
    224,
    168,
    3,
    90,
    30,
)  # image, observation stride, steps predicted, steps executed at 30 Hz
