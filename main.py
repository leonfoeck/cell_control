from __future__ import annotations

import sys
import ast
from os import getcwd
from pathlib import Path
from typing import Any, Optional, Sequence

from src.simulations.simulation_pipeline import (
    run_simulations,
    build_reports,
    generate_graphs_from_parquet, generate_parquet_file, DEFAULT_THREADS,
)

# ───────────────────────── utilities ──────────────────────────
QUIT_TOKENS = {"q", "quit", "exit"}

# ─── accepted vocabulary for every filter dimension ────────────────
# ▶ PATCH 2  ───────────────────────────────────────────────────────────
_ALL_VALS = {
    "strategies":        {"centralized", "decentralized"},
    "benchmarks":        {"simbench", "cigre"},
    "failure_percents":  {0, 15, 30, 50},
    "failure_types":     {"device", "mixed", "comm",
                          "device_distributed", "mixed_distributed",
                          "comm_distributed"},
    "seasons":           {"winter", "summer", "fall", "spring"},
    "seeds":             set(range(35)),
    "scenario_choosers": {"normal", "request", "response",
                          "device", "random", "WLS"},
}

def _possible_failure_types(strategies, percents, benchmarks):
    ft = set(_ALL_VALS["failure_types"])

    if strategies and {"decentralized"} <= set(strategies):
        ft -= {"comm", "comm_distributed"}

    if percents and all(p == 0 for p in percents):
        ft -= {"mixed", "comm", "mixed_distributed", "comm_distributed", "device_distributed"}

    if benchmarks and "cigre" in benchmarks:
        ft -= {"device_distributed", "mixed_distributed", "comm_distributed"}

    return ft

def quit_now() -> None:  # one-liner so we can call it anywhere
    print("👋  Exiting…")
    sys.exit(0)

def ask_int(prompt: str,
            *,
            default: int | None = None,
            lower: int = 1,
            upper: int | None = None) -> int:
    """
    Ask for an integer (ENTER → default).  Rejects values outside [lower, upper].
    """
    while True:
        raw = ask(prompt)
        if raw == "":
            if default is None:
                print("  ❌  Please enter a number (or q to quit).")
                continue
            return default
        try:
            val = int(raw)
            if val < lower or (upper is not None and val > upper):
                raise ValueError
            return val
        except ValueError:
            rng = f"{lower}–{upper}" if upper else f">= {lower}"
            print(f"  ❌  Enter an integer in the range {rng} (or q to quit).")



def ask(prompt: str) -> str:
    """Wrapper around *input()* that aborts if the user types q/quit/exit."""
    raw = input(prompt).strip()
    if raw.lower() in QUIT_TOKENS:
        quit_now()
    return raw

def ask_bool(prompt: str, *, default: bool = False) -> bool:
    """
    Ask a yes/no question – ENTER picks *default*.
    Returns True for yes, False for no.
    """
    hint = "Y/n" if default else "y/N"
    while True:
        raw = ask(f"{prompt} [{hint}] › ").lower()
        if raw == "":
            return default
        if raw in {"y", "yes"}:
            return True
        if raw in {"n", "no"}:
            return False
        print("  ❌  Please answer y or n (or q to quit).")


def parse_list(prompt: str, cast: type) -> Optional[list[Any]]:
    """
    Ask for a *space-separated* list (blank → None). Handles Python literals too.

    Accepted inputs
    ---------------
    • space-separated tokens  ↠  `centralized decentralized`   `0 15 30`
    • Python list literal     ↠  `['centralized', 'decentralized']`
    • single value            ↠  `centralized`  `15`
    Typing **q / quit / exit** at any prompt quits immediately.
    """
    while True:
        raw = ask(prompt)
        if raw == "":
            return None  # means “all”

        # 1) whitespace-split tokens
        parts = raw.split()
        if parts:
            try:
                return [cast(p) for p in parts]
            except Exception:
                pass  # maybe the user pasted a literal – fall through

        # 2) Python literal evaluation
        try:
            lit = ast.literal_eval(raw)
            if isinstance(lit, list) and all(isinstance(el, cast) for el in lit):
                return lit
        except Exception:
            pass

        # 3) single bare value
        try:
            return [cast(raw)]
        except Exception as exc:
            print(f"  ❌  Invalid input → {exc}. Try again (or q to quit).")

# ▶ PATCH 1  ───────────────────────────────────────────────────────────
from difflib import get_close_matches

def _ask_choices(
    field: str,
    allowed: set,
    prompt: str,
    cast: type,                     # int or str
) -> list | None:
    """
    Prompt the user until every token is in *allowed*.
    ENTER → None  (meaning “all” for that dimension).
    """
    allowed_disp = ", ".join(map(str, sorted(allowed)))

    while True:
        raw = ask(prompt)
        if raw == "":
            return None                   # keep default = "all"

        # try Python literal first ([], [..], bare int/str)
        try:
            obj = ast.literal_eval(raw)
            tokens = obj if isinstance(obj, list) else [obj]
        except Exception:
            tokens = raw.split()          # whitespace fallback

        # cast & validate
        try:
            tokens = [cast(t) for t in tokens]
        except Exception:
            print("  ❌  Could not parse input – try again.")
            continue

        illegal = [t for t in tokens if t not in allowed]
        if illegal:
            bad = " ".join(map(str, illegal))
            hint = ""
            if len(illegal) == 1:
                close = get_close_matches(str(illegal[0]), map(str, allowed), n=1, cutoff=0.4)
                if close:
                    hint = f" – did you mean “{close[0]}”?"
            print(f"  {field} > {bad} — invalid (choose from: {allowed_disp}){hint}")
            continue
        return tokens

# ▶ PATCH 3  ───────────────────────────────────────────────────────────
def collect_filters() -> dict[str, Sequence[Any] | None]:
    print("Press ENTER to keep the default **all** for a dimension "
          "(type q at any time to quit).\n")

    # ── ask in an order that lets us prune later questions -------------
    benchmarks = _ask_choices(
        "benchmarks", _ALL_VALS["benchmarks"],
        "  benchmarks › ", str)

    # season only relevant for simbench
    seasons = None
    if not benchmarks or "simbench" in benchmarks:
        seasons = _ask_choices(
            "seasons", _ALL_VALS["seasons"],
            "  seasons › ", str)

    strategies = _ask_choices(
        "strategies", _ALL_VALS["strategies"],
        "  strategies › ", str)

    failure_percents = _ask_choices(
        "failure_percents", _ALL_VALS["failure_percents"],
        "  failure % › ", int)

    # failure-type catalogue depends on what we already know
    allowed_ft = _possible_failure_types(strategies, failure_percents, benchmarks)
    failure_types = _ask_choices(
        "failure_types", allowed_ft,
        "  failure types › ", str)

    seeds = _ask_choices(
        "seeds", _ALL_VALS["seeds"],
        "  seeds › ", int)

    # scenario_chooser catalogue depends on strategy & failure_percent
    allowed_sc = set(_ALL_VALS["scenario_choosers"])
    if strategies and {"decentralized"} <= set(strategies):
        allowed_sc = {"normal"}
    if failure_percents and all(p == 0 for p in failure_percents):
        allowed_sc = {"normal"}

    scenario_choosers = _ask_choices(
        "scenario_choosers", allowed_sc,
        "  scenario choosers › ", str)

    return {
        "strategies": strategies,
        "benchmarks": benchmarks,
        "failure_percents": failure_percents,
        "failure_types": failure_types,
        "seasons": seasons,
        "seeds": seeds,
        "scenario_choosers": scenario_choosers,
    }

def show_menu() -> None:
    print(
        """
╔════════════════════════════════════════╗
║   ⚡  Simulation Control Centre  ⚡      ║
╠════════════════════════════════════════╣
║ 1 – run  **all** simulations           ║
║ 2 – run  **some** simulations          ║
║ 3 – build KPIs/graphs for **all**      ║
║ 4 – build KPIs/graphs for **some**     ║
║ 5 – summary plots from parquet         ║
║ 6 – generate kpi parquet file          ║
║ q – quit                               ║
╚════════════════════════════════════════╝
"""
    )

# ───────────────────────── main loop ───────────────────────────
def main() -> None:
    cwd = Path(getcwd()).resolve()

    while True:
        show_menu()
        choice = ask("↪︎ select option › ").lower()

        if choice in {"1", "2"}:  # both simulation options
            # common questions
            run_parallel = ask_bool("Run in parallel?", default=True)  # ← NEW
            save_parquet = ask_bool("Save individual parquet files? (≈10 GB)", default=True)
            generate_graph = ask_bool("Generate graphs during run?", default=False)
            threads = ask_int("Gurobi threads per process  [ENTER = default 4] › ",
                              default=DEFAULT_THREADS, lower=1)

        if choice == "1":
            run_simulations(
                cwd,
                save_parquet=save_parquet,
                generate_graphs=generate_graph,
                threads=threads,
                parallel=run_parallel,  # ← pass flag
            )

        elif choice == "2":
            filters = collect_filters()
            run_simulations(
                cwd,
                save_parquet=save_parquet,
                generate_graphs=generate_graph,
                threads=threads,
                parallel=run_parallel,  # ← pass flag
                **filters
            )

        elif choice in {"3", "4"}:  # KPI/graph-only modes
            run_parallel = ask_bool("Run in parallel?", default=True)  # ← NEW
            if choice == "3":
                build_reports(cwd, parallel=run_parallel)
            else:
                filters = collect_filters()
                build_reports(cwd, parallel=run_parallel, **filters)

        elif choice == "5":
            parquet = ask("path to parquet [ENTER = default] › ")
            out_dir = ask("output folder      [ENTER = default] › ")
            generate_graphs_from_parquet(cwd,
                parquet_path=parquet or "data/results/kpi_master.parquet",
                out_base=out_dir or "data/results/summarized_data",
            )
        elif choice == "6":
            generate_parquet_file(cwd)

        elif choice in QUIT_TOKENS:
            quit_now()

        else:
            print("❓  Unknown option – try again.")

if __name__ == "__main__":
    main()