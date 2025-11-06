from __future__ import annotations

import json
import os
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, ValidationError, field_validator

from .errors import ConfigError


class EmbeddingConfig(BaseModel):
    """Embedding configuration placeholder.

    This model describes parameters for text-to-vector providers; no provider
    logic is implemented at this stage.
    """

    provider: Optional[str] = None
    model_name: Optional[str] = None
    device: str = "auto"
    batch_size: int = 64
    normalize: bool = True
    dimension: Optional[int] = None


class RetryConfig(BaseModel):
    """Retry/backoff configuration placeholder."""

    retries: int = 2
    backoff_factor: float = 0.5
    jitter: float = 0.0


class TTLConfig(BaseModel):
    """TTL policy configuration placeholder."""

    enabled: bool = False
    field: str = "expire_at_ts"


class VectorDBConfig(BaseModel):
    """统一配置模型（最小草案）。

    说明：
    - 仅保障导入与基础字段校验通过；文件/ENV 加载提供最小能力，后续将按《开发计划》增强。
    - 字段命名与取值应与《概要与架构设计》保持一致（provider/index_name/dimension/metric 等）。
    """

    provider: Literal["chroma", "pinecone", "weaviate"] = "chroma"
    index_name: str = "default"
    dimension: Optional[int] = None
    metric: Literal["cosine", "dot", "euclidean"] = "cosine"

    # 连接/鉴权可选项（不同 provider 使用子集）
    api_key: Optional[str] = None
    environment: Optional[str] = None
    namespace: Optional[str] = None

    # 通用运行参数（退避/限时等后续细化）
    timeout_ms: int = 10000
    retries: int = 2

    # 复合配置（可选）
    embedding: Optional[EmbeddingConfig] = None
    retry_config: Optional[RetryConfig] = None
    ttl: Optional[TTLConfig] = None
    # 检索相关可选参数（与《概要》5.2/附录 C 对齐）：例如 {"candidate_k": 200}
    search: Dict[str, Any] = {}

    # 预留扩展，便于向下兼容
    extras: Dict[str, Any] = {}

    # --- validators ---
    @field_validator("index_name")
    @classmethod
    def _validate_index_name(cls, value: str) -> str:
        """Ensure index_name is non-empty after trimming whitespace.

        Parameters
        ----------
        value: str
            The index name to validate.

        Returns
        -------
        str
            The original value if valid.

        Raises
        ------
        ValueError
            If the value is empty after stripping whitespace.
        """
        if isinstance(value, str) and value.strip() == "":
            raise ValueError("index_name must be a non-empty string")
        return value


def config_from_dict(config_data: Dict[str, Any]) -> VectorDBConfig:
    """从字典加载配置并进行校验。"""
    # 预处理：兼容 distance → metric 的别名与取值归一（dotproduct → dot）
    normalized: Dict[str, Any] = dict(config_data)
    if "metric" not in normalized and "distance" in normalized:
        normalized["metric"] = str(normalized.pop("distance")).lower()
    if "metric" in normalized and isinstance(normalized["metric"], str):
        m = normalized["metric"].lower()
        if m == "dotproduct":
            m = "dot"
        normalized["metric"] = m
    try:
        return VectorDBConfig(**normalized)
    except ValidationError as exc:
        raise ConfigError(str(exc)) from exc


def load_config_from_env(prefix: str = "VECDB_") -> VectorDBConfig:
    """从环境变量加载最小配置。

    已支持键（大小写不敏感）：
    - VECDB_PROVIDER, VECDB_INDEX_NAME, VECDB_DIMENSION, VECDB_METRIC
    - VECDB_API_KEY, VECDB_ENVIRONMENT, VECDB_NAMESPACE
    - VECDB_TIMEOUT_MS, VECDB_RETRIES
    - VECDB_EXTRAS（JSON 字符串）
    """
    def _get(name: str) -> Optional[str]:
        return os.getenv(name) or os.getenv(name.lower())

    data: Dict[str, Any] = {}
    if (v := _get(f"{prefix}PROVIDER")):
        data["provider"] = v.lower()
    if (v := _get(f"{prefix}INDEX_NAME")):
        data["index_name"] = v
    if (v := _get(f"{prefix}DIMENSION")):
        try:
            data["dimension"] = int(v)
        except ValueError:
            raise ConfigError(f"Invalid DIMENSION value: {v}")
    if (v := _get(f"{prefix}METRIC")):
        data["metric"] = v.lower()

    if (v := _get(f"{prefix}API_KEY")):
        data["api_key"] = v
    if (v := _get(f"{prefix}ENVIRONMENT")):
        data["environment"] = v
    if (v := _get(f"{prefix}NAMESPACE")):
        data["namespace"] = v

    if (v := _get(f"{prefix}TIMEOUT_MS")):
        try:
            data["timeout_ms"] = int(v)
        except ValueError:
            raise ConfigError(f"Invalid TIMEOUT_MS value: {v}")
    if (v := _get(f"{prefix}RETRIES")):
        try:
            data["retries"] = int(v)
        except ValueError:
            raise ConfigError(f"Invalid RETRIES value: {v}")

    if (v := _get(f"{prefix}EXTRAS")):
        try:
            data["extras"] = json.loads(v)
        except json.JSONDecodeError as exc:
            raise ConfigError("VECDB_EXTRAS must be valid JSON") from exc

    return config_from_dict(data)


def load_config_from_file(path: str) -> VectorDBConfig:
    """从文件加载配置（最小实现：支持 .json；.yaml/.yml 需可选依赖）。"""
    if path.endswith(".json"):
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception as exc:  # noqa: BLE001  最小实现：直接透传为配置错误
            raise ConfigError(f"Failed to read JSON config: {exc}") from exc
        return config_from_dict(data)

    if path.endswith(".yaml") or path.endswith(".yml"):
        try:
            import yaml  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise ConfigError(
                "YAML support requires PyYAML; please install it or use JSON"
            ) from exc
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
        except Exception as exc:  # noqa: BLE001
            raise ConfigError(f"Failed to read YAML config: {exc}") from exc
        if not isinstance(data, dict):
            raise ConfigError("YAML root must be a mapping")
        return config_from_dict(data)

    raise ConfigError("Unsupported config file format. Use .json or .yaml/.yml")


__all__ = [
    "EmbeddingConfig",
    "RetryConfig",
    "TTLConfig",
    "VectorDBConfig",
    "config_from_dict",
    "load_config_from_env",
    "load_config_from_file",
]


