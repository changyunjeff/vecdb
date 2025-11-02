from __future__ import annotations

from typing import Any, Dict, Type, Union

from .errors import ConfigError
from .interfaces import AsyncVectorDBClient, VectorDBClient
from .config import VectorDBConfig, config_from_dict
from .adapters import ChromaAdapter


def create_client(config: Union[VectorDBConfig, Dict[str, Any]]) -> VectorDBClient:
    """同步客户端工厂（最小草案）。

    支持传入 `VectorDBConfig` 或 `dict`（将通过 `config_from_dict` 解析）。
    目前仅校验 provider 并提示未实现，后续接入具体适配器。
    """
    cfg: VectorDBConfig = config_from_dict(config) if isinstance(config, dict) else config
    provider = (cfg.provider or "").lower()
    supported: Dict[str, Type[VectorDBClient]] = {
        "chroma": ChromaAdapter,
    }
    if provider in supported:
        return supported[provider](cfg)
    raise ConfigError(f"Provider '{provider}' 尚未实现")


def create_async_client(config: Union[VectorDBConfig, Dict[str, Any]]) -> AsyncVectorDBClient:
    """异步客户端工厂（最小草案）。支持 `VectorDBConfig` 或 `dict`。"""
    cfg: VectorDBConfig = config_from_dict(config) if isinstance(config, dict) else config
    provider = (cfg.provider or "").lower()
    supported: Dict[str, Type[AsyncVectorDBClient]] = {}
    if provider in supported:
        # 预留：return supported[provider](config)
        raise ConfigError("Factory mapping not wired yet")
    raise ConfigError(f"Provider '{provider}' 尚未实现(异步)")


__all__ = ["create_client", "create_async_client"]


