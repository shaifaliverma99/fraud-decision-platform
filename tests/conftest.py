import os, sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
os.environ.setdefault("API_KEY", "test-key"); os.environ.setdefault("DATABASE_URL", "sqlite:///:memory:"); os.environ.setdefault("RATE_LIMIT_PER_MIN", "100000")
