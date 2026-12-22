import time
from sqlalchemy import create_engine, String, Float, Integer, Boolean, ForeignKey, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker

class Base(DeclarativeBase): pass

class Prediction(Base):
    __tablename__ = "predictions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    transaction_id: Mapped[str] = mapped_column(String(64), index=True)
    created: Mapped[float] = mapped_column(Float, default=time.time)      # wall/virtual clock seconds
    amount: Mapped[float] = mapped_column(Float)
    raw_score: Mapped[float] = mapped_column(Float)
    risk: Mapped[float] = mapped_column(Float)
    decision: Mapped[str] = mapped_column(String(16), index=True)
    uncertain: Mapped[bool] = mapped_column(Boolean, default=False)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    sample_id: Mapped[int | None] = mapped_column(Integer, nullable=True)  # set when the row came from the labelled sample bank
    batch_id: Mapped[str | None] = mapped_column(String(32), nullable=True)

class Label(Base):
    __tablename__ = "labels"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    transaction_id: Mapped[str] = mapped_column(String(64), index=True)
    label: Mapped[int] = mapped_column(Integer)
    arrival: Mapped[float] = mapped_column(Float)                           # when the label becomes known (may be in the future = pending)
    source: Mapped[str] = mapped_column(String(16), default="api")

def make_session_factory(url: str):
    if url.startswith("sqlite:///") and ":memory:" not in url:
        import os; os.makedirs(os.path.dirname(url.replace("sqlite:///", "")) or ".", exist_ok=True)
    kw = {"connect_args": {"check_same_thread": False}} if url.startswith("sqlite") else {}
    if ":memory:" in url:
        from sqlalchemy.pool import StaticPool; kw["poolclass"] = StaticPool
    eng = create_engine(url, **kw); Base.metadata.create_all(eng)
    return sessionmaker(eng, expire_on_commit=False)
