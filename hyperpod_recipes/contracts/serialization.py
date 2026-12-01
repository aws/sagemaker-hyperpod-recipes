"""Serialize contracts deterministically and verify their content with SHA 256 digests."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Type, TypeVar, Union

from pydantic import BaseModel

ContractType = TypeVar("ContractType", bound=BaseModel)


def _json_value(value: Any) -> Any:
    """Convert contract models to JSON compatible values before encoding."""

    if isinstance(value, BaseModel):
        return value.model_dump(mode="json", by_alias=True)
    return value


def canonical_json(value: Any) -> str:
    """Return the stable JSON representation used for contract digests."""

    return json.dumps(
        _json_value(value),
        allow_nan=False,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    )


def canonical_json_bytes(value: Any) -> bytes:
    """Return the canonical JSON representation as UTF 8 bytes."""

    return canonical_json(value).encode("utf-8")


def sha256_digest(value: Union[Any, bytes, str]) -> str:
    """Hash raw file content directly and structured values canonically."""

    if isinstance(value, bytes):
        payload = value
    elif isinstance(value, str):
        payload = value.encode("utf-8")
    else:
        payload = canonical_json_bytes(value)
    return f"sha256:{hashlib.sha256(payload).hexdigest()}"


def parse_contract_json(payload: Union[str, bytes], contract_type: Type[ContractType]) -> ContractType:
    """Parse persisted JSON through the requested strict compiler contract."""

    return contract_type.model_validate_json(payload)
