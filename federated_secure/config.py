"""Validated configuration for the isolated Flower secure runner."""

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping

from core.config import DATA_DIR, MODEL_DIR, RESULT_DIR

from .network import FlowerTransportSecurity, validate_flower_address
from .privacy import RoundPrivacyBudget, allocate_round_budget


def _get(values: Mapping[str, Any], key: str, default: Any) -> Any:
    if key in values:
        return values[key]
    return values.get(key.replace("_", "-"), default)


def _read_int(values: Mapping[str, Any], key: str, default: int) -> int:
    value = _get(values, key, default)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{key} must be an integer.")
    return value


@dataclass(frozen=True)
class SecureRunnerConfig:
    data_dir: Path = Path(DATA_DIR)
    model_dir: Path = Path(MODEL_DIR)
    result_dir: Path = Path(RESULT_DIR)
    server_address: str = "127.0.0.1:8080"
    num_clients: int = 5
    num_rounds: int = 5
    local_epochs: int = 1
    batch_size: int = 128
    learning_rate: float = 0.001
    clipping_norm: float = 1.0
    total_epsilon: float = 1.0
    total_delta: float = 1e-5
    max_weight: float = 100_000.0
    transport_security: FlowerTransportSecurity | None = None

    def __post_init__(self) -> None:
        for field_name in ("num_clients", "num_rounds", "local_epochs", "batch_size"):
            value = getattr(self, field_name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{field_name} must be a positive integer.")
        if self.batch_size < 2:
            raise ValueError("batch_size must be at least two for IDSNet BatchNorm.")
        if self.num_clients < 3:
            raise ValueError("SecAgg+ requires at least three participating clients.")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive.")
        if not math.isfinite(self.clipping_norm) or self.clipping_norm <= 0:
            raise ValueError("clipping_norm must be finite and positive.")
        if not math.isfinite(self.max_weight) or self.max_weight <= 0:
            raise ValueError("max_weight must be finite and positive.")
        allocate_round_budget(
            self.total_epsilon, self.total_delta, self.num_rounds
        )
        validate_flower_address(self.server_address, self.transport_security)

    @property
    def round_privacy_budget(self) -> RoundPrivacyBudget:
        return allocate_round_budget(
            self.total_epsilon, self.total_delta, self.num_rounds
        )

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "SecureRunnerConfig":
        security_fields = {
            "server_ca_certificate": _get(
                values, "server_ca_certificate", None
            ),
            "server_certificate": _get(values, "server_certificate", None),
            "server_private_key": _get(values, "server_private_key", None),
            "supernode_private_key": _get(values, "supernode_private_key", None),
        }
        security_enabled = _get(values, "superlink_auth_enabled", False)
        if not isinstance(security_enabled, bool):
            raise ValueError("superlink_auth_enabled must be a boolean.")
        security = None
        if any(value is not None for value in security_fields.values()) or security_enabled:
            security = FlowerTransportSecurity(
                **{
                    name: Path(value).expanduser() if value is not None else None
                    for name, value in security_fields.items()
                },
                superlink_auth_enabled=security_enabled,
            )
        return cls(
            data_dir=Path(_get(values, "data_dir", DATA_DIR)).expanduser(),
            model_dir=Path(_get(values, "model_dir", MODEL_DIR)).expanduser(),
            result_dir=Path(_get(values, "result_dir", RESULT_DIR)).expanduser(),
            server_address=str(_get(values, "server_address", "127.0.0.1:8080")),
            num_clients=_read_int(values, "num_clients", 5),
            num_rounds=_read_int(values, "num_rounds", 5),
            local_epochs=_read_int(values, "local_epochs", 1),
            batch_size=_read_int(values, "batch_size", 128),
            learning_rate=float(_get(values, "learning_rate", 0.001)),
            clipping_norm=float(_get(values, "clipping_norm", 1.0)),
            total_epsilon=float(_get(values, "total_epsilon", 1.0)),
            total_delta=float(_get(values, "total_delta", 1e-5)),
            max_weight=float(_get(values, "max_weight", 100_000.0)),
            transport_security=security,
        )


def validate_transport_address(
    address: str, security: FlowerTransportSecurity | None = None
) -> str:
    """Public validation hook for local or TLS/authenticated Flower deployments."""
    return validate_flower_address(address, security)
