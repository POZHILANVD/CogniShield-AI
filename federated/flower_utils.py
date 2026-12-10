"""Validation helpers for the intentionally loopback-only Flower runner."""

import ipaddress


def validate_loopback_address(address: str) -> str:
    """Reject non-loopback Flower endpoints until TLS/authentication are implemented."""
    host, separator, raw_port = address.rpartition(":")
    host = host.strip("[]").lower()
    if not separator or not host:
        raise ValueError("Flower address must use host:port syntax.")

    try:
        port = int(raw_port)
    except ValueError as exc:
        raise ValueError("Flower address must include a numeric TCP port.") from exc
    if not 1 <= port <= 65535:
        raise ValueError("Flower TCP port must be between 1 and 65535.")

    if host != "localhost":
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError as exc:
            raise ValueError(
                "Flower is currently restricted to localhost/loopback addresses."
            ) from exc
        if not is_loopback:
            raise ValueError(
                "Flower is currently restricted to localhost/loopback addresses."
            )
    return address
