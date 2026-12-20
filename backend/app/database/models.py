import uuid
from datetime import datetime, timezone
from sqlalchemy import (String, BigInteger, DateTime, Uuid, Integer)
from sqlalchemy.orm import Mapped, mapped_column


from app.database.config import Base


class Document(Base):

    __tablename__ = "files_metadata"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)

    filename: Mapped[str] = mapped_column(String(255), nullable=False)

    file_type: Mapped[str] = mapped_column(String(20), nullable=False)

    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False)

    chunks_count: Mapped[int] = mapped_column(Integer, nullable=False)

    uploaded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        nullable=False,
    )
