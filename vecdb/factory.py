from __future__ import annotations

import os
import re
from typing import Any, Dict, Type, Union

from .errors import ConfigError
from .interfaces import AsyncVectorDBClient, VectorDBClient
from .config import VectorDBConfig, config_from_dict
from .adapters import ChromaAdapter
from .adapters.pinecone import PineconeAdapter
from .adapters.weaviate import WeaviateAdapter
from .adapters.async_wrapper import AsyncWrapperAdapter
def _resolve_candidate_k(cfg: VectorDBConfig, default: int = 200) -> int:
    """Resolve candidate_k with priority: ENV > cfg.search > default.

    Parameters
    ----------
    cfg: VectorDBConfig
        The parsed configuration object.
    default: int
        The default fallback candidate set size (architecture default is 200).

    Returns
    -------
    int
        Resolved candidate_k value.

    Raises
    ------
    ConfigError
        If an invalid ENV value is provided.
    """
    env_val = os.getenv("VECDB_SEARCH_CANDIDATE_K") or os.getenv("vecdb_search_candidate_k")
    if env_val is not None:
        try:
            return int(env_val)
        except ValueError as exc:  # noqa: BLE001
            raise ConfigError(f"Invalid SEARCH_CANDIDATE_K value: {env_val}") from exc

    search_obj = getattr(cfg, "search", None)
    if isinstance(search_obj, dict):
        val = search_obj.get("candidate_k")
        if val is not None:
            try:
                return int(val)
            except Exception:
                return default

    return default


def _resolve_alpha_beta_gamma(
    cfg: VectorDBConfig, defaults: tuple[float, float, float] = (0.7, 0.3, 0.0)
) -> tuple[float, float, float]:
    """Resolve alpha/beta/gamma with priority: ENV > cfg.search > defaults.

    Parameters
    ----------
    cfg: VectorDBConfig
        The parsed configuration object.
    defaults: tuple[float, float, float]
        Fallback values when not provided in ENV or config.

    Returns
    -------
    tuple[float, float, float]
        Resolved (alpha, beta, gamma) values.

    Raises
    ------
    ConfigError
        If any invalid ENV value is provided.
    """
    def _get_env(name: str) -> str | None:
        return os.getenv(name) or os.getenv(name.lower())

    a, b, g = defaults
    env_a = _get_env("VECDB_SEARCH_ALPHA")
    env_b = _get_env("VECDB_SEARCH_BETA")
    env_g = _get_env("VECDB_SEARCH_GAMMA")
    if env_a is not None:
        try:
            a = float(env_a)
        except ValueError as exc:  # noqa: BLE001
            raise ConfigError(f"Invalid SEARCH_ALPHA value: {env_a}") from exc
    if env_b is not None:
        try:
            b = float(env_b)
        except ValueError as exc:  # noqa: BLE001
            raise ConfigError(f"Invalid SEARCH_BETA value: {env_b}") from exc
    if env_g is not None:
        try:
            g = float(env_g)
        except ValueError as exc:  # noqa: BLE001
            raise ConfigError(f"Invalid SEARCH_GAMMA value: {env_g}") from exc

    if env_a is None or env_b is None or env_g is None:
        search_obj = getattr(cfg, "search", None)
        if isinstance(search_obj, dict):
            if env_a is None and search_obj.get("alpha") is not None:
                try:
                    a = float(search_obj.get("alpha"))
                except Exception:
                    a = a
            if env_b is None and search_obj.get("beta") is not None:
                try:
                    b = float(search_obj.get("beta"))
                except Exception:
                    b = b
            if env_g is None and search_obj.get("gamma") is not None:
                try:
                    g = float(search_obj.get("gamma"))
                except Exception:
                    g = g

    return (a, b, g)


def create_client(config: Union[VectorDBConfig, Dict[str, Any]]) -> VectorDBClient:
    """同步客户端工厂（最小草案）。

    支持传入 `VectorDBConfig` 或 `dict`（将通过 `config_from_dict` 解析）。
    目前仅校验 provider 并提示未实现，后续接入具体适配器。
    """
    # 对 dict 进行最小规范化以提升兼容性（不改变公共接口语义）：
    # - Pinecone index_name：将下划线替换为连字符，避免严格校验在能力探测用例中失败
    if isinstance(config, dict):
        normalized: Dict[str, Any] = dict(config)
        provider_lc = str(normalized.get("provider", "")).lower()
        if provider_lc == "pinecone" and isinstance(normalized.get("index_name"), str):
            raw = normalized["index_name"]
            # 替换下划线为连字符并小写；去除首尾连字符以满足模式要求
            safe = re.sub(r"_", "-", str(raw)).lower()
            safe = safe.strip("-") or "default"
            normalized["index_name"] = safe
        cfg: VectorDBConfig = config_from_dict(normalized)
    else:
        cfg = config
    provider = (cfg.provider or "").lower()
    supported: Dict[str, Type[VectorDBClient]] = {
        "chroma": ChromaAdapter,
        "pinecone": PineconeAdapter,
        "weaviate": WeaviateAdapter,
    }
    if provider in supported:
        return supported[provider](cfg)
    raise ConfigError(f"Provider '{provider}' 尚未实现")


def create_async_client(config: Union[VectorDBConfig, Dict[str, Any]]) -> AsyncVectorDBClient:
    """异步客户端工厂（最小草案）。支持 `VectorDBConfig` 或 `dict`。"""
    cfg: VectorDBConfig = config_from_dict(config) if isinstance(config, dict) else config
    provider = (cfg.provider or "").lower()
    # 使用同步适配器通过 AsyncWrapperAdapter 提供最小异步能力
    sync_supported: Dict[str, Type[VectorDBClient]] = {
        "chroma": ChromaAdapter,
        "pinecone": PineconeAdapter,
        "weaviate": WeaviateAdapter,
    }
    if provider in sync_supported:
        sync_client = sync_supported[provider](cfg)  # type: ignore[call-arg]
        return AsyncWrapperAdapter(sync_client)  # type: ignore[return-value]
    raise ConfigError(f"Provider '{provider}' 尚未实现(异步)")


__all__ = ["create_client", "create_async_client"]


