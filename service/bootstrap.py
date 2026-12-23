"""Create configured administrator and idempotently import saved research results."""

import json
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from .config import Settings
from .db import Experiment, User
from .security import find_user, passwords


def main() -> None:
    settings = Settings()
    engine = create_engine(settings.database_url)
    with Session(engine) as db:
        if find_user(db, settings.admin_username) is None:
            db.add(
                User(
                    username=settings.admin_username,
                    password_hash=passwords.hash(settings.admin_password.get_secret_value()),
                    role="admin",
                )
            )
        for line in settings.experiment_file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            db.merge(
                Experiment(id=row["run_id"], author=row["author"], model=row["model"], stage=row["stage"], payload=row)
            )
        db.commit()
    engine.dispose()


if __name__ == "__main__":
    main()
