#!/usr/bin/env python3
"""
delete_simulation_results.py

Rekursives Löschen aller Dateien mit dem Namen 'simulations_results.html'
unterhalb eines angegebenen Wurzelverzeichnisses.
"""

import argparse
from pathlib import Path

def delete_simulation_results_html(root_dir: Path) -> None:
    """Durchsucht root_dir rekursiv und löscht alle simulations_results.html-Dateien."""
    for file_path in root_dir.rglob('simulation_results.html'):
        if file_path.is_file():
            print(f"Lösche: {file_path}")
            try:
                file_path.unlink()         # Datei entfernen
            except Exception as exc:
                print(f"   Fehler beim Löschen: {exc}")

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Suche und lösche alle 'simulations_results.html'-Dateien rekursiv."
    )
    parser.add_argument(
        "folder",
        type=Path,
        help="Pfad zum Wurzelverzeichnis, in dem gesucht werden soll"
    )
    args = parser.parse_args()
    root = args.folder.expanduser().resolve()

    if not root.is_dir():
        print(f"Fehler: '{root}' ist kein Verzeichnis.")
        return

    delete_simulation_results_html(root)

if __name__ == "__main__":
    delete_simulation_results_html(Path(r"C:\Users\leonf\Uni\Bachelorarbeit\BA_DE_MEER\ba_cellcontrol\data\results"))
