"""Initialize the GeoMemory SQLite database (idempotent).

Usage: PYTHONPATH=backend python3 -m app.memory.init_db
"""

from __future__ import annotations

from . import open_store


def main() -> None:
    store = open_store()
    stats = store.stats()
    print(f"database ready: {store.db_path}")
    print(f"  investigations={stats['investigations']} "
          f"memory_records={stats['memory_records']}")
    store.close()


if __name__ == "__main__":
    main()
