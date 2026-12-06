"""Named, versioned characters sharing the existing private asset store."""

from datetime import datetime, timezone
import re
import secrets

from .store import InvalidConfiguration, RevisionConflict, validate_prompt


def character_id(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[a-z0-9][a-z0-9-]{0,47}", value
    ):
        raise InvalidConfiguration(
            "Use a character ID of 1-48 lowercase letters, numbers or hyphens."
        )
    return value


def line_id(value):
    if not isinstance(value, str) or not re.fullmatch(
        r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}", value
    ):
        raise InvalidConfiguration("Invalid line ID.")
    return value


class CharacterRegistry:
    def __init__(self, store):
        self.store = store
        with store.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS characters (
                    id TEXT PRIMARY KEY, version_id TEXT NOT NULL REFERENCES versions(id),
                    voice TEXT NOT NULL, revision INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS line_characters (
                    line_id TEXT PRIMARY KEY, character_id TEXT NOT NULL REFERENCES characters(id)
                );
            """)

    def get(self, ident):
        character_id(ident)
        with self.store.connect() as db:
            row = db.execute("SELECT * FROM characters WHERE id=?", (ident,)).fetchone()
        if row is None:
            raise InvalidConfiguration("Character not found.")
        record = dict(row)
        record["version"] = self.store.get(record["version_id"])
        return record

    def list(self):
        with self.store.connect() as db:
            ids = [
                row[0] for row in db.execute("SELECT id FROM characters ORDER BY id")
            ]
        return [self.get(ident) for ident in ids]

    def put(self, ident, prompt, image_sha256, voice, expected_revision):
        character_id(ident)
        validate_prompt(prompt)
        self.store.image_path(image_sha256)
        # Extend only after validating support for the active Live model.
        if voice not in {"marin", "cedar"}:
            raise InvalidConfiguration(
                "Choose the supported Live voice marin or cedar."
            )
        if type(expected_revision) is not int or expected_revision < 0:
            raise InvalidConfiguration(
                "A character revision is required; use 0 for a new character."
            )
        version_id = secrets.token_hex(16)
        with self.store.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute(
                "SELECT revision FROM characters WHERE id=?", (ident,)
            ).fetchone()
            if (old[0] if old else 0) != expected_revision:
                raise RevisionConflict(
                    "Character changed. Reload its revision before publishing."
                )
            db.execute(
                "INSERT INTO versions VALUES(?,?,?,?,?,?)",
                (
                    version_id,
                    prompt,
                    image_sha256,
                    datetime.now(timezone.utc).isoformat(),
                    "character",
                    None,
                ),
            )
            db.execute(
                "INSERT INTO characters VALUES(?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                "version_id=excluded.version_id, voice=excluded.voice, revision=excluded.revision",
                (ident, version_id, voice, expected_revision + 1),
            )
        return self.get(ident)

    def use(self, ident, line="default"):
        line_id(line)
        self.get(ident)
        with self.store.connect() as db:
            db.execute(
                "INSERT INTO line_characters VALUES(?,?) ON CONFLICT(line_id) DO UPDATE SET "
                "character_id=excluded.character_id",
                (line, ident),
            )
        return {"line_id": line, "character_id": ident}

    def for_line(self, line="default"):
        line_id(line)
        with self.store.connect() as db:
            row = db.execute(
                "SELECT character_id FROM line_characters WHERE line_id=?", (line,)
            ).fetchone()
            if row is None and line != "default":
                row = db.execute(
                    "SELECT character_id FROM line_characters WHERE line_id='default'"
                ).fetchone()
        return self.get(row[0]) if row else None
