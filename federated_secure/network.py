"""Fail-closed network policy for Flower federated runs."""

from dataclasses import dataclass
import ipaddress
from pathlib import Path


@dataclass(frozen=True)
class FlowerTransportSecurity:
    """External Flower transport settings required for a non-loopback run.

    Flower's SuperNode authentication is key-based; it is separate from TLS.
    These paths describe credentials configured on the Flower runtime and are
    never sent as application configuration.
    """

    server_ca_certificate: Path | None = None
    server_certificate: Path | None = None
    server_private_key: Path | None = None
    supernode_private_key: Path | None = None
    superlink_auth_enabled: bool = False

    def is_authenticated_tls_configured(self) -> bool:
        credential_paths = (
            self.server_ca_certificate,
            self.server_certificate,
            self.server_private_key,
            self.supernode_private_key,
        )
        return self.superlink_auth_enabled and all(
            path is not None and Path(path).is_file() for path in credential_paths
        )


def validate_flower_address(
    address: str,
    security: FlowerTransportSecurity | None = None,
) -> str:
    """Allow loopback freely; require TLS and authenticated SuperNodes remotely."""
    host, separator, raw_port = address.rpartition(":")
    host = host.strip().strip("[]").lower()
    if not separator or not host:
        raise ValueError("Flower address must use host:port syntax.")

    try:
        port = int(raw_port)
    except ValueError as exc:
        raise ValueError("Flower address must include a numeric TCP port.") from exc
    if not 1 <= port <= 65535:
        raise ValueError("Flower TCP port must be between 1 and 65535.")

    is_loopback = host == "localhost"
    if not is_loopback:
        try:
            is_loopback = ipaddress.ip_address(host).is_loopback
        except ValueError:
            is_loopback = False

    if not is_loopback and not (
        security and security.is_authenticated_tls_configured()
    ):
        raise ValueError(
            "Non-loopback Flower addresses require TLS certificates and "
            "Flower SuperNode authentication."
        )
    return address
