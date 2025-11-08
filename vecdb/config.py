from __future__ import annotations

import json
import os
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, ValidationError, field_validator, model_validator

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


class ChunkingConfig(BaseModel):
    """文本分块配置。

    参数与校验遵循《概要与架构设计.md》7.2：
    - 当同时提供 overlap_tokens 与 overlap_ratio 时，以 overlap_tokens 为准；
    - 约束：enabled 为真时，必须满足 chunk_size_tokens > overlap_tokens（若提供）；
      overlap_ratio（若提供）需在 (0, 1) 开区间内。
    """

    enabled: bool = False
    chunk_size_tokens: int = 256
    overlap_tokens: Optional[int] = None
    overlap_ratio: Optional[float] = None
    prefer_sentence_boundary: bool = True
    tokenizer: Literal["auto", "sbert", "jieba", "whitespace"] = "auto"
    max_doc_tokens: Optional[int] = 16000

    @field_validator("chunk_size_tokens")
    @classmethod
    def _validate_chunk_size(cls, v: int) -> int:
        if int(v) <= 0:
            raise ValueError("chunk_size_tokens must be > 0")
        return int(v)

    @field_validator("overlap_tokens")
    @classmethod
    def _validate_overlap_tokens(cls, v: Optional[int]) -> Optional[int]:
        if v is None:
            return None
        if int(v) < 0:
            raise ValueError("overlap_tokens must be >= 0 when provided")
        return int(v)

    @field_validator("overlap_ratio")
    @classmethod
    def _validate_overlap_ratio(cls, v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        fv = float(v)
        if not (0.0 < fv < 1.0):
            raise ValueError("overlap_ratio must be in (0, 1) when provided")
        return fv

    @field_validator("max_doc_tokens")
    @classmethod
    def _validate_max_doc_tokens(cls, v: Optional[int]) -> Optional[int]:
        if v is None:
            return None
        if int(v) <= 0:
            raise ValueError("max_doc_tokens must be > 0 when provided")
        return int(v)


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
    chunking: Optional[ChunkingConfig] = None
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

    @model_validator(mode="after")
    def _validate_provider_specific(self) -> "VectorDBConfig":
        """Cross-field validation for provider-specific constraints.

        - Pinecone: index_name must match ^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$
          i.e., lowercase alphanumeric and hyphen only, not starting/ending with '-'
        """
        try:
            provider = (self.provider or "").lower()
            if provider == "pinecone":
                import re

                name = self.index_name or ""
                pattern = r"^[a-z0-9](?:[a-z0-9-]*[a-z0-9])?$"
                if not re.match(pattern, name):
                    raise ValueError(
                        "For provider 'pinecone', index_name must consist of lowercase "
                        "alphanumeric characters or '-' and cannot start or end with '-' "
                        f"(got: '{name}')"
                    )
            # Chunking constraints
            if self.chunking and self.chunking.enabled:
                if self.chunking.overlap_tokens is not None:
                    if self.chunking.overlap_tokens >= self.chunking.chunk_size_tokens:
                        raise ValueError(
                            "chunking.overlap_tokens must be < chunk_size_tokens when enabled"
                        )
                # ratio already validated to (0,1); no further cross-check required here
                if self.chunking.max_doc_tokens is not None:
                    if self.chunking.max_doc_tokens < self.chunking.chunk_size_tokens:
                        # 允许等于或更大；当更小将导致无法分块，视为配置错误
                        raise ValueError(
                            "chunking.max_doc_tokens must be >= chunk_size_tokens when provided"
                        )
        except Exception:
            # Re-raise as ValueError to be captured by Pydantic and turned into ConfigError upstream
            raise
        return self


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
    """从文件加载配置（支持 .json 与 .yaml/.yml），并在同目录优先加载 .env。

    说明
    ----
    - 优先级遵循《规范》：ENV > YAML/JSON > 默认值。
    - 为便于示例与本地开发，若存在与配置文件同目录的 `.env`，将在解析前使用
      python-dotenv 加载该文件到进程环境（不覆盖已存在的环境变量）。
      若同目录未找到，则尝试加载当前工作目录中的 `.env`（同样不覆盖）。
    """
    # Best-effort: load .env before reading file so providers can read API keys from ENV
    try:
        from dotenv import load_dotenv  # type: ignore

        cfg_dir = os.path.dirname(os.path.abspath(path))
        dotenv_path = os.path.join(cfg_dir, ".env")
        if os.path.isfile(dotenv_path):
            load_dotenv(dotenv_path, override=False)
        else:
            # Fallback to CWD .env without override
            load_dotenv(override=False)
    except Exception:
        # Keep silent if dotenv is not available or errors occur; config loading should proceed.
        pass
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


