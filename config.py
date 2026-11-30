from pathlib import Path

import yaml

CONFIG_FILE = Path("config.yaml")

SETTINGS = {
    "use_bm25": "true or false",
    "use_vector": "true or false",
    "use_reranker": "true or false",
    "top_k": "a whole number",
    "candidates": "a whole number",
    "bm25_weight": "a number from 0.0 to 1.0",
    "chunk_size": "a whole number",
}


def load_config(path=CONFIG_FILE):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Create it with the settings: {', '.join(SETTINGS)}")
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    check_config(config)
    return config


def check_config(config):
    missing = [name for name in SETTINGS if name not in config]
    unknown = [name for name in config if name not in SETTINGS]
    if missing:
        raise ValueError(f"Missing setting(s) in the config: {', '.join(missing)}")
    if unknown:
        raise ValueError(f"Unknown setting(s) in the config: {', '.join(unknown)}")

    for name in ("use_bm25", "use_vector", "use_reranker"):
        if type(config[name]) is not bool:
            raise ValueError(f"{name} must be {SETTINGS[name]}")
    for name in ("top_k", "candidates", "chunk_size"):
        if type(config[name]) is not int or config[name] < 1:
            raise ValueError(f"{name} must be {SETTINGS[name]} above 0")
    if type(config["bm25_weight"]) not in (int, float) or not 0 <= config["bm25_weight"] <= 1:
        raise ValueError(f"bm25_weight must be {SETTINGS['bm25_weight']}")

    if not config["use_bm25"] and not config["use_vector"]:
        raise ValueError("Turn on use_bm25 or use_vector (or both)")
    if config["candidates"] < config["top_k"]:
        raise ValueError("candidates must be at least as big as top_k")
    if config["chunk_size"] < 100:
        raise ValueError("chunk_size must be at least 100 characters")


def describe(config):
    methods = [name for name, used in (("BM25", config["use_bm25"]), ("vector", config["use_vector"])) if used]
    reranker = "on" if config["use_reranker"] else "off"
    return f"{' + '.join(methods)} | reranker {reranker} | top_k {config['top_k']} | chunk_size {config['chunk_size']}"
