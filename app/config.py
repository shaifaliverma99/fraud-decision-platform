import os
from dataclasses import dataclass, field

def _env(name, default): return field(default_factory=lambda: os.getenv(name, default))
def _env_int(name, default): return field(default_factory=lambda: int(os.getenv(name, str(default))))

def normalize_db_url(url: str) -> str:
    """Managed hosts (Render, Heroku) hand out postgres:// or postgresql:// URLs; SQLAlchemy needs the driver suffix."""
    for pre in ("postgres://", "postgresql://"):
        if url.startswith(pre): return "postgresql+psycopg2://" + url[len(pre):]
    return url

@dataclass(frozen=True)
class Settings:
    env: str = _env("APP_ENV", "development")
    api_key: str = _env("API_KEY", "dev-key-change-me")
    database_url: str = _env("DATABASE_URL", "sqlite:///data/app.db")
    rate_limit_per_min: int = _env_int("RATE_LIMIT_PER_MIN", 120)
    models_dir: str = _env("MODELS_DIR", "models")
    results_dir: str = _env("RESULTS_DIR", "results")
    data_dir: str = _env("DATA_DIR", "data")                   # scored-batch files; mount a volume here in production
    max_batch_rows: int = _env_int("MAX_BATCH_ROWS", 50000)
    max_upload_mb: int = _env_int("MAX_UPLOAD_MB", 40)
    log_level: str = _env("LOG_LEVEL", "INFO")
    cors_origins: str = _env("CORS_ORIGINS", "")                # comma-separated; empty = same-origin only (the dashboard needs none)
    demo_mode: bool = field(default_factory=lambda: os.getenv("DEMO_MODE", "false").lower() in ("1", "true", "yes"))  # GET routes need no key; POST still do

def get_settings() -> Settings:
    s = Settings()
    if s.env == "production" and s.api_key in ("", "dev-key-change-me"):
        raise RuntimeError("API_KEY must be set to a non-default value when APP_ENV=production")
    return s
