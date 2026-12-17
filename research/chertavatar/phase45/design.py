"""Locked development portraits and previously used transfer portraits."""

DEVELOPMENT = ("call02", "call07")
TRANSFER = tuple(
    f"call{i:02d}" for i in range(1, 11) if f"call{i:02d}" not in DEVELOPMENT
)
