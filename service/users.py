"""Create a non-administrator account from an interactive password prompt."""

import argparse
from getpass import getpass
from sqlalchemy import create_engine
from sqlalchemy.orm import Session
from .config import Settings
from .db import User
from .security import find_user, passwords


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username")
    args = parser.parse_args()
    if not 1 <= len(args.username) <= 100:
        parser.error("Username must contain 1..100 characters")
    password = getpass("Password: ")
    if not 12 <= len(password) <= 256 or password != getpass("Confirm password: "):
        parser.error("Passwords must match and contain 12..256 characters")
    engine = create_engine(Settings().database_url)
    with Session(engine) as db:
        if find_user(db, args.username) is not None:
            parser.error("User already exists")
        db.add(User(username=args.username, password_hash=passwords.hash(password), role="user"))
        db.commit()
    engine.dispose()
    print("User created")


if __name__ == "__main__":
    main()
