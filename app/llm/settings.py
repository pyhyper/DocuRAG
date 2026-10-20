"""Validate local model locations and persist settings before changing runtime state."""
import os
from pathlib import Path
import re
import tempfile

DEFAULT_MODEL_PATH = "./gemma-4-E4B-it-Q4_K_M.gguf"
DEFAULT_MODEL_TYPE = "gemma"


def normalize_model_path(value):
    p = Path(value).expanduser().resolve()
    if p.is_file() and p.suffix.lower() in {".safetensors", ".bin"} and (p.parent / "config.json").is_file():
        return str(p.parent.resolve())
    return str(p)


def detect_model_type(model_path: str) -> str:
    """Auto-detect model architecture from config.json (if directory) or file/folder name."""
    if not model_path:
        return DEFAULT_MODEL_TYPE

    try:
        path = Path(model_path).expanduser().resolve()
        # 1. Check config.json inside folder or next to file
        config_file = path / "config.json" if path.is_dir() else path.parent / "config.json"
        if config_file.is_file():
            import json
            cfg = json.loads(config_file.read_text(encoding="utf-8"))
            raw = (str(cfg.get("model_type", "")) + " " + " ".join(cfg.get("architectures", []))).lower()
            if "qwen" in raw or "deepseek" in raw:
                return "qwen"
            if "gemma" in raw:
                return "gemma"
            if "llama" in raw:
                return "llama"
            if "mistral" in raw or "mixtral" in raw:
                return "mistral"
    except Exception:
        pass

    # 2. Check filename and directory name
    name = (Path(model_path).name + " " + Path(model_path).parent.name).lower()
    if "qwen" in name or "deepseek" in name:
        return "qwen"
    if "gemma" in name:
        return "gemma"
    if "llama" in name:
        return "llama"
    if "mistral" in name or "mixtral" in name:
        return "mistral"

    return DEFAULT_MODEL_TYPE


def save_model_settings(model_path, model_type, env_file=None):
    if not isinstance(model_path, str) or not model_path.strip():
        raise ValueError("Model path cannot be empty.")
    if any(char in model_path for char in "\r\n\x00"):
        raise ValueError("Model path must be a single line.")
    if not isinstance(model_type, str) or model_type not in {"auto", "qwen", "gemma", "llama", "mistral"}:
        raise ValueError("Unsupported model architecture.")
    if model_type == "auto":
        model_type = detect_model_type(model_path)
    path = Path(normalize_model_path(model_path.strip()))
    if not path.exists():
        raise ValueError("Model path does not exist on the server.")
    if path.is_dir():
        if not (path / "config.json").is_file() or not (any(path.glob("*.safetensors")) or any(path.glob("*.bin"))):
            raise ValueError("Choose an MLX or Transformers model folder containing config.json and .safetensors weights.")
    elif not path.is_file() or path.suffix.lower() not in {".gguf", ".safetensors", ".bin", ".pt"}:
        raise ValueError("Choose a .gguf or .safetensors file, or a model folder.")

    settings = {"LOCAL_MODEL_PATH": str(path), "LOCAL_MODEL_TYPE": model_type}
    env_file = Path(env_file) if env_file else Path.cwd() / ".env"
    content = env_file.read_text(encoding="utf-8") if env_file.exists() else ""
    for key, value in settings.items():
        # Single-quoted dotenv values preserve spaces, #, and Windows backslashes.
        quoted = value.replace("\\", "\\\\").replace("'", "\\'")
        line = f"{key}='{quoted}'"
        pattern = rf"^(?:export\s+)?{key}\s*=.*$"
        if re.search(pattern, content, flags=re.MULTILINE):
            content = re.sub(pattern, lambda _: line, content, flags=re.MULTILINE)
        else:
            content = content.rstrip("\n") + "\n" + line + "\n"
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=env_file.parent, delete=False) as stream:
            temporary = stream.name
            stream.write(content)
        os.replace(temporary, env_file)
    finally:
        if temporary and os.path.exists(temporary):
            os.unlink(temporary)
    os.environ.update(settings)
    return settings
