class VectorDBError(Exception):
    pass


class ConfigError(VectorDBError):
    pass


class ConnectionError(VectorDBError):
    pass


class TimeoutError(VectorDBError):
    pass


class DimensionMismatchError(VectorDBError):
    pass


class DuplicateIdError(VectorDBError):
    pass


class NotFoundError(VectorDBError):
    pass


class RateLimitError(VectorDBError):
    pass


class RetryExhaustedError(VectorDBError):
    pass


__all__ = [
    "VectorDBError",
    "ConfigError",
    "ConnectionError",
    "TimeoutError",
    "DimensionMismatchError",
    "DuplicateIdError",
    "NotFoundError",
    "RateLimitError",
    "RetryExhaustedError",
]


