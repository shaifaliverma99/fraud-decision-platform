import os
from dataclasses import dataclass, field

@dataclass(frozen=True)
class Settings:
    env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))
    api_key: str = field(default_factory=lambda: os.getenv("API_KEY", "dev-key-change-me"))
    database_url: str = field(default_factory=lambda: os.getenv("DATABASE_URL", "sqlite:///data/app.db"))
    rate_limit_per_min: int = field(default_factory=lambda: int(os.getenv("RATE_LIMIT_PER_MIN", "120")))
    models_dir: str = field(default_factory=lambda: os.getenv("MODELS_DIR", "models"))
    results_dir: str = field(default_factory=lambda: os.getenv("RESULTS_DIR", "results"))
    max_batch_rows: int = field(default_factory=lambda: int(os.getenv("MAX_BATCH_ROWS", "50000")))
    max_upload_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_MB", "40")))

def get_settings() -> Settings:
    s = Settings()
    if s.env == "production" and s.api_key in ("", "dev-key-change-me"):
        raise RuntimeError("API_KEY must be set to a non-default value when APP_ENV=production")
    return s
