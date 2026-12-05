"""Read SQLAlchemy tables into data frames."""

from __future__ import annotations

import pandas as pd
from sqlalchemy.orm import Session


def read_frame(session: Session, model: type) -> pd.DataFrame:
    """Return every row of `model` as a data frame."""
    columns = [column.key for column in model.__table__.columns]
    rows = session.query(model).all()
    if not rows:
        return pd.DataFrame(columns=columns)
    return pd.DataFrame([{column: getattr(row, column) for column in columns} for row in rows])
