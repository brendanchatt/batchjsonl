"""batchjsonl: one config file, one rows file, provider batch JSONL out; provider results back to one normalized table.

Offline only. No network calls, no API keys.
"""
from .config import Config, ConfigError, from_dict, load_config
from .prepare import prepare, PrepareError
from .collect import collect, CollectResult

__version__ = "0.1.0"
__all__ = ["Config", "ConfigError", "load_config", "from_dict", "prepare", "PrepareError", "collect", "CollectResult", "__version__"]
