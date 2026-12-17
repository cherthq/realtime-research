"""Locked development portraits and previously used transfer portraits."""

DEVELOPMENT = ("call02", "call07")
TRANSFER = tuple(
    "call%02d" % i for i in range(1, 11) if "call%02d" % i not in DEVELOPMENT
)
