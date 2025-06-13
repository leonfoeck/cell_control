import math
import os
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from gurobipy import GRB, LinExpr, Model, Var, quicksum, GurobiError

from src.simulations.utils.der_state import DERState
from src.simulations.utils.simulator_attributes import SimulatorAttributes


class DCOptimalPowerFlow:
    """
    Defines and solves single- or multi-scenario DC-OPF problems with approximate line losses.
    """

    DEFAULT_LINE_LIMIT: float = 9999.0
    DEFAULT_STORAGE_P_MIN_FACTOR: float = -1.0

    def __init__(self, net: Any, objective: str) -> None:
        """
        Initialize a DCOptimalPowerFlow instance.

        Args:
            net: The pandapower-like network object.
            objective: The optimization objective, e.g., 'e_avg' or 'e_max'.
        """
        self.net = net
        self.objective = objective
        self.thread_count = 3

        # Model variables
        self.model = None
        self.bus_angle_vars = None
        self.bus_injection_vars = None
        self.power_from_to = None
        self.power_from_to_squared = None
        self.sgen_power_vars = None
        self.storage_power_vars = None
        self.currently_failed_der = set()

        # Bus / Slack
        self.number_of_buses: int = len(net.bus)
        self.slack_index: int = net.ext_grid.bus.iloc[0]

        # Data containers
        self.bus: Dict[int, Dict[str, Any]] = {}
        self.lines: Dict[str, Dict[str, Any]] = {}
        self.sgens: Dict[str, Dict[str, Any]] = {}
        self.storages: Dict[str, Dict[str, Any]] = {}
        self.loads: Dict[str, Dict[str, Any]] = {}
        self.der_base_values={}

        self.load_vector: np.ndarray = np.zeros(self.number_of_buses)
        self.max_line_loading: float = 0.0

        # Data extraction
        self._extract_bus_data()
        self._extract_line_and_trafo_data()
        self._extract_sgen_data()
        self._extract_storage_data()
        self._extract_load_data()

        self.branches: list[tuple[int, int]] = [
            (l["from_bus"], l["to_bus"]) for l in self.lines.values()
        ]

        from collections import defaultdict
        self.neighbours: dict[int, list[int]] = defaultdict(list)
        for i, j in self.branches:
            self.neighbours[i].append(j)
            self.neighbours[j].append(i)

        # Build admittance/resistance matrices
        self.B = np.zeros((self.number_of_buses, self.number_of_buses))
        self.R = np.zeros((self.number_of_buses, self.number_of_buses))
        self._build_b_and_r_matrices()

        # Piecewise linear approximation for flow^2
        num_steps = 20
        self._pwl_x_points = np.linspace(0, self.max_line_loading, num_steps + 1)
        self._pwl_y_points = self._pwl_x_points ** 2

    def set_der_base_values(self, der_base_values:Dict[str,float]):
        self.der_base_values = der_base_values

    # -------------------------------------------------------------------------
    # Data Extraction
    # -------------------------------------------------------------------------
    def _extract_bus_data(self) -> None:
        """
        Extract bus data into self.bus. Each bus stores a correction factor,
        whether it is slack, etc.
        """
        for bus_idx, row in self.net.bus.iterrows():
            self.bus[bus_idx] = {
                "id": bus_idx,
                "slack": (bus_idx == self.slack_index),
                "der": []
            }

    def _extract_line_and_trafo_data(self) -> None:
        """
        Extract both line and transformer data in a unified manner.
        Each entry is stored in self.lines.
        """
        # Lines
        line_df = getattr(self.net, "line", pd.DataFrame())
        switch_df = getattr(self.net, "switch", pd.DataFrame())

        # Create a set of line indices that have a closed switch connected
        closed_switch_lines = set(
            switch_row.element
            for _, switch_row in switch_df.iterrows()
            if switch_row.et == "l" and switch_row.closed
        )

        for line_idx, row in line_df.iterrows():
            # Skip lines with a closed switch connected
            if line_idx in closed_switch_lines:
                continue

            from_bus, to_bus = int(row.from_bus), int(row.to_bus)

            # Compute or fallback to default line limit
            line_limit = self._compute_line_limit(row)

            # Store line entry
            eid = f"{SimulatorAttributes.LINE_MODEL_STR}-{line_idx}"
            self.lines[eid] = {
                "id": line_idx,
                "from_bus": from_bus,
                "to_bus": to_bus,
                "line_limit": line_limit,
                "is_trafo": False,
            }

            self.max_line_loading = max(self.max_line_loading, line_limit)

        # Trafos
        trafo_df = getattr(self.net, "trafo", pd.DataFrame())
        if not trafo_df.empty:

            trafo_df_agg = self._aggregate_parallel_transformers(trafo_df)
            for trafo_idx, row in trafo_df_agg.iterrows():
                hv_bus = int(row.hv_bus)
                lv_bus = int(row.lv_bus)

                max_line_loading = 1.0
                # If there's a 'max_loading_percent' column in net.line,
                # and the trafo row has it
                if ("max_loading_percent" in line_df.columns
                        and not pd.isna(row.max_loading_percent)):
                    max_line_loading = round(row.max_loading_percent / 100.0, 2)

                trafo_limit = row.sn_mva * max_line_loading * row.df * row.parallel

                eid = f"{SimulatorAttributes.TRAFO_MODEL_STR}-{trafo_idx}"
                self.lines[eid] = {
                    "id": trafo_idx,
                    "from_bus": hv_bus,
                    "to_bus": lv_bus,
                    "line_limit": trafo_limit,
                    "is_trafo": True,
                }
                self.max_line_loading = max(self.max_line_loading, trafo_limit)

    def _aggregate_parallel_transformers(self, trafo_df: pd.DataFrame) -> pd.DataFrame:
        """
        Aggregates parallel transformers that share the same connection attributes
        into a single row with combined capacity.

        Assumes they have the same nominal voltages, etc., and differ
        mainly by 'sn_mva', 'parallel', or slight differences in R/X.
        For a simpler aggregator, we just sum 'sn_mva', sum 'parallel',
        and keep average R/X based on MVA weighting or parallel weighting.
        """
        if trafo_df.empty:
            return trafo_df

        # Define the columns that must match exactly for grouping.
        group_cols = [
            "hv_bus", "lv_bus",
            "vn_hv_kv", "vn_lv_kv",
            "df"  # degree of freedom, if used
        ]
        # Make sure they exist in trafo_df (some may not exist in older versions)
        group_cols = [c for c in group_cols if c in trafo_df.columns]

        # We'll do a groupby on these identical attributes.
        grouped = trafo_df.groupby(group_cols, dropna=False)

        # Now define how to aggregate each column:
        # - sum 'sn_mva' and 'parallel'
        # - compute a weighted average for 'vkr_percent', 'vk_percent' by MVA or parallel weighting
        #   (the details here are up to you — you could also do simpler merges)
        def agg_transformers(rows):
            # If you want a simpler aggregator, you can do something like:
            sn_sum = rows["sn_mva"].sum()
            parallel_sum = rows["parallel"].sum() / len(rows) if "parallel" in rows.columns else 1.0

            # Weighted average of vkr_percent and vk_percent by MVA
            # (So bigger transformers have bigger influence on the aggregated R/X).
            # If those columns don't exist or are NaN, set default or skip them.
            if "vkr_percent" in rows.columns and rows["vkr_percent"].notna().any():
                vkr_avg = (rows["vkr_percent"] * rows["sn_mva"]).sum() / sn_sum
            else:
                vkr_avg = 0.0

            if "vk_percent" in rows.columns and rows["vk_percent"].notna().any():
                vk_avg = (rows["vk_percent"] * rows["sn_mva"]).sum() / sn_sum
            else:
                vk_avg = 10.0  # e.g. default short-circuit voltage, purely as an example

            # (since they should be identical within a group).
            first = rows.iloc[0].copy()
            first["sn_mva"] = sn_sum
            first["parallel"] = parallel_sum
            first["vkr_percent"] = vkr_avg
            first["vk_percent"] = vk_avg

            # If there's a "max_loading_percent",
            # you might keep the smallest one, or do something custom.
            if "max_loading_percent" in rows.columns:
                first["max_loading_percent"] = rows["max_loading_percent"].min()

            return first

        # Apply aggregator
        aggregated_df = grouped.apply(agg_transformers).reset_index(drop=True)
        return aggregated_df

    def _compute_line_limit(self, row: Any) -> float:
        """
        Compute line limit from row data. If 'max_i_ka' is not available,
        use the default line limit.
        """
        if not pd.isna(row.max_i_ka):
            max_line_loading = 1.0
            # Some networks store max_loading_percent in line DataFrame*
            if "max_loading_percent" in self.net.line.columns and pd.notna(row.max_loading_percent):
                max_line_loading = round(row.max_loading_percent / 100.0, 2)

            from_bus = row.from_bus
            vn_kv = self.net.bus.loc[from_bus, "vn_kv"] * np.sqrt(3)
            return row.max_i_ka * vn_kv * max_line_loading * row.df * row.parallel

        return self.DEFAULT_LINE_LIMIT

    def _extract_sgen_data(self) -> None:
        """
        Extract static generator data, storing them in self.sgens.
        """
        sgen_df = getattr(self.net, "sgen", pd.DataFrame())
        for sgen_idx, row in sgen_df.iterrows():
            eid = f"{SimulatorAttributes.STATIC_GEN_MODEL_STR}-{sgen_idx}"
            self.bus[int(row.bus)]["der"].append(eid)
            self.sgens[eid] = {
                "id": sgen_idx,
                "bus": int(row.bus),
                "p_max": row.max_p_mw,
                "p_min": 0.0,
                "last_known_setpoint": 0.0,
            }

    def _extract_storage_data(self) -> None:
        """
        Extract storage data (if available), storing them in self.storages.
        """
        storage_df = getattr(self.net, "storage", pd.DataFrame())
        for storage_idx, row in storage_df.iterrows():
            eid = f"{SimulatorAttributes.STORAGE_MODEL_STR}-{storage_idx}"
            self.bus[int(row.bus)]["der"].append(eid)
            self.storages[eid] = {
                "id": storage_idx,
                "bus": int(row.bus),
                "min_p": row.min_p_mw,
                "max_p": row.max_p_mw,
                "last_known_setpoint": 0.0,
            }

    def _extract_load_data(self) -> None:
        """
        Extract loads and build the initial load_vector.
        """
        load_df = getattr(self.net, "load", pd.DataFrame())
        for load_idx, row in load_df.iterrows():
            eid = f"{SimulatorAttributes.LOAD_MODEL_STR}-{load_idx}"
            self.loads[eid] = {
                "id": load_idx,
                "bus": int(row.bus),
                "p_mw": row.p_mw,
            }

        all_buses = self.net.bus.index
        grouped_load = load_df.groupby("bus")["p_mw"].sum().reindex(all_buses, fill_value=0)
        self.load_vector = grouped_load.values

    # -------------------------------------------------------------------------
    # Matrix Building
    # -------------------------------------------------------------------------
    def _build_b_and_r_matrices(self) -> None:
        """
        Populate susceptance (B) and resistance (R) matrices from lines/transformers.
        """
        # Build from lines
        line_df = getattr(self.net, "line", pd.DataFrame())
        for _, row in line_df.iterrows():
            fb = int(row.from_bus)
            tb = int(row.to_bus)
            parallel_factor = row.parallel if row.parallel else 1.0
            r_ohm = row.r_ohm_per_km * (row.length_km / parallel_factor)
            x_ohm = row.x_ohm_per_km * (row.length_km / parallel_factor)
            z_base_grid = self.net.bus.loc[fb, "vn_kv"] ** 2 / self.net.sn_mva
            r_pu = r_ohm / z_base_grid
            x_pu = x_ohm / z_base_grid
            self._fill_b_and_r_matrices(x_pu, r_pu, fb, tb)

        trafo_df = getattr(self.net, "trafo", pd.DataFrame())
        if not trafo_df.empty:
            for _, row in trafo_df.iterrows():
                fb = int(row.hv_bus)
                tb = int(row.lv_bus)

                base_z_lv = row.sn_mva / (row.vn_lv_kv ** 2)

                z_ohm_hv = (row.vk_percent / 100) / base_z_lv
                r_ohm_hv = (row.vkr_percent / 100) / base_z_lv

                x_ohm_hv = math.sqrt(z_ohm_hv ** 2 - r_ohm_hv ** 2)

                base_z_grid = self.net.bus.loc[tb, "vn_kv"] ** 2 / self.net.sn_mva

                r_pu = r_ohm_hv / base_z_grid

                x_pu = x_ohm_hv / base_z_grid

                self._fill_b_and_r_matrices(x_pu, r_pu, fb, tb)

    def _fill_b_and_r_matrices(self, x: float, r: float, fb: int, tb: int) -> None:
        """
        Fill susceptance (B) and resistance (R) matrices for a branch.
        """
        self.B[fb, tb] = 1 / x
        self.B[tb, fb] = 1 / x

        self.R[fb, tb] = r
        self.R[tb, fb] = r

    # -------------------------------------------------------------------------
    # Update Methods
    # -------------------------------------------------------------------------
    def update_load_vector(self) -> None:
        """
        Reset the load_vector based on self.loads content.
        """
        new_load_vector = np.zeros(self.load_vector.size)
        for load_obj in self.loads.values():
            new_load_vector[load_obj["bus"]] += load_obj["p_mw"]
        self.load_vector = new_load_vector

    def update_load(self, eid: str, new_load: float) -> None:
        """
        Update the specified load's value (in MW).
        """
        if eid not in self.loads:
            raise ValueError(f"Load {eid} not found.")
        self.loads[eid]["p_mw"] = new_load

    def update_power_limits(self, eid: str,
                            new_min_p: float, new_max_p: float) -> None:
        """Change the stored limits and, if the model exists, tighten/loosen
        the variable bounds in place."""
        if SimulatorAttributes.STORAGE_MODEL_STR in eid:
            self.storages[eid]["min_p"] = new_min_p
            self.storages[eid]["max_p"] = new_max_p

        elif SimulatorAttributes.STATIC_GEN_MODEL_STR in eid:
            self.sgens[eid]["p_min"] = new_min_p
            self.sgens[eid]["p_max"] = new_max_p

        else:
            raise ValueError(f"Element {eid} not recognised as storage or static gen.")

        if self.model is not None:
            if SimulatorAttributes.STORAGE_MODEL_STR in eid:
                var = self.storage_power_vars[eid]
            else:
                var = self.sgen_power_vars[eid]
            var.setAttr("LB", new_min_p)
            var.setAttr("UB", new_max_p)

    # -------------------------------------------------------------------------
    # DC OPF Core
    # -------------------------------------------------------------------------
    def solve_dcopf(
            self,
            target_slack_injection: float,
            failed_der_states: Dict[str, DERState],
            last_outputs: Dict[str, Dict[str, float]]
    ) -> Dict[str, Dict]:
        """
        DC-OPF with device / communication failures.

        Returns
        -------
        {
          "slack_power": float,
          "sgens"     : {eid: p_set},
          "storages"  : {eid: p_set},
        }
        """
        # ------------------------------------------------------------------
        # 1 ─ Build the model once
        # ------------------------------------------------------------------
        if self.model is None:
            self.currently_failed_der = set(failed_der_states)

            self.model = Model("DCOPF")
            # Leave Threads untouched if the env variable is already set
            if "GRB_THREADS" not in os.environ:  # or any other logic you prefer
                self.model.setParam("Threads", 1)

            self.model.setParam("OutputFlag", 0)
            # ── variables & constraints
            self._create_bus_vars()
            self._create_line_vars()
            self._add_sgen_constraints(failed_der_states, last_outputs)
            self._add_storage_constraints(failed_der_states, last_outputs)

            self.model.addConstr(self.bus_angle_vars[self.slack_index] == 0,
                                 name="SlackAngle")

            self._add_power_balance_per_node()
            self._add_line_flow_equations()
            self._add_bus_balance_constraints()

            self._build_objective(target_slack_injection)

            # ─────────────────────────────────────────────────────────────────────────
            # after building the model …
            # ─────────────────────────────────────────────────────────────────────────


        # ------------------------------------------------------------------
        # 2 ─ Only update what changed since the last call
        # ------------------------------------------------------------------
        else:
            failed_now = set(failed_der_states)
            changed_der = failed_now ^ self.currently_failed_der
            self.currently_failed_der = failed_now

            if changed_der:
                vars_to_change, lb, ub = [], [], []
                for eid in changed_der:
                    var = (self.storage_power_vars if
                           SimulatorAttributes.STORAGE_MODEL_STR in eid
                           else self.sgen_power_vars)[eid]
                    bl, bu = self._bounds_from_state(
                        eid, failed_der_states.get(eid, DERState.FULLY_FUNCTIONAL),
                        last_outputs,
                    )
                    vars_to_change.append(var)
                    lb.append(bl)
                    ub.append(bu)

                self.model.setAttr("LB", vars_to_change, lb)
                self.model.setAttr("UB", vars_to_change, ub)

            # slack-injection target
            self.model.getConstrByName("SlackDeviation").setAttr(
                "RHS", target_slack_injection
            )

        # ------------------------------------------------------------------
        # 3 ─ Optimise & sanity-check
        # ------------------------------------------------------------------
        self.model.optimize()
        self._raise_infeasibility_if_needed(self.model, "DC-OPF")

        # ------------------------------------------------------------------
        # 4 ─ Collect results
        # ------------------------------------------------------------------
        return {
            "slack_power": self.bus_injection_vars[self.slack_index].X,
            "sgens": {eid: v.X for eid, v in self.sgen_power_vars.items()},
            "storages": {eid: v.X for eid, v in self.storage_power_vars.items()},
        }

    def _bounds_from_state(
            self,
            eid: str,
            der_state: DERState,
            last_outputs: Dict[str, Dict[str, float]],
    ) -> Tuple[float, float]:
        """
        Translate a DERState into new (LB, UB) bounds.
        """
        if der_state == DERState.REQUEST_FAILURE:
            lb = ub = last_outputs[eid]["old"]
        elif der_state == DERState.RESPONSE_FAILURE:
            lb = ub = last_outputs[eid]["new"]
        elif der_state == DERState.DEVICE_FAILURE:
            lb = ub = 0.0
        else:  # DERState.FULLY_FUNCTIONAL
            if SimulatorAttributes.STORAGE_MODEL_STR in eid:
                lb, ub = self.storages[eid]["min_p"], self.storages[eid]["max_p"]
            else:
                lb, ub = self.sgens[eid]["p_min"], self.sgens[eid]["p_max"]
        return lb, ub

    # -------------------------------------------------------------------------
    # Scenario Build Helpers
    # -------------------------------------------------------------------------
    def _create_bus_vars(self) -> None:
        """
        Create one angle and one net-injection variable for every bus.

        The variables are stored on the instance as
        ``self.bus_angle_vars`` and ``self.bus_injection_vars`` and are
        also returned so callers can keep a local handle.
        """
        # addVars is vectorised, so Gurobi builds all vars in one call
        angle_vars = self.model.addVars(
            self.number_of_buses,
            lb=-math.pi,
            ub=math.pi,
            name="Angle"
        )
        injection_vars = self.model.addVars(
            self.number_of_buses,
            lb=-GRB.INFINITY,
            ub=GRB.INFINITY,
            name="Injection"
        )

        # Keep references on the object for later use
        self.bus_angle_vars = angle_vars
        self.bus_injection_vars = injection_vars

    def _create_line_vars(self):
        """
        Vectorised creation of

        • P_uv   : flow  u→v      (0 … s_max)
        • P2_uv  : P_uv² via PWL  (0 … s_max²)
        • Z_ij   : binary selecting the active direction for each undirected line
        """
        directed_edges = []
        s_max = {}
        undirected_edges = set()

        for line in self.lines.values():
            i, j = line["from_bus"], line["to_bus"]
            limit = line["line_limit"]

            undirected_edges.add((i, j) if i < j else (j, i))

            for u, v in ((i, j), (j, i)):
                directed_edges.append((u, v))
                s_max[(u, v)] = limit

        lb = {e: 0.0 for e in directed_edges}
        ub = {e: s_max[e] for e in directed_edges}
        ub_sq = {e: s_max[e] ** 2 for e in directed_edges}

        P = self.model.addVars(directed_edges, lb=lb, ub=ub, name="P")
        P2 = self.model.addVars(directed_edges, lb=lb, ub=ub_sq, name="P2")
        Z = self.model.addVars(undirected_edges, vtype=GRB.BINARY, name="Dir")

        self.model.addConstrs(
            (P[(i, j)] <= s_max[(i, j)] * Z[(min(i, j), max(i, j))]  # fwd
             for i, j in directed_edges if i < j),
            name="DirFwd"
        )
        self.model.addConstrs(
            (P[(j, i)] <= s_max[(j, i)] * (1 - Z[(min(i, j), max(i, j))])  # bwd
             for i, j in directed_edges if i < j),
            name="DirBwd"
        )

        for u, v in directed_edges:
            self.model.addGenConstrPWL(
                P[(u, v)], P2[(u, v)],
                self._pwl_x_points,
                self._pwl_y_points,
                name=f"Square_{u}_{v}"
            )

        self.power_from_to = P
        self.power_from_to_squared = P2

    def _add_power_balance_per_node(self) -> None:
        """
        Linearised power-balance constraints à la Coffrin et al. Approximating Line Losses and Apparent power ....

        For every bus *i*:
            P_inj_i  =  Σ_j  B_ij·(θ_i − θ_j)  +  R_ij·P2_ji
        where P2_ji is the squared directed flow j → i.
        """

        # Pre-compute the *directed* incidence lists once; avoids O(n²) scanning
        incoming = {i: [] for i in self.bus}
        for (j, i) in self.power_from_to_squared:
            incoming[i].append(j)

        self.model.addConstrs(
            (
                self.bus_injection_vars[i] ==
                quicksum(
                    self.B[i, j] * (self.bus_angle_vars[i] - self.bus_angle_vars[j])
                    + self.R[i, j] * self.power_from_to_squared[(j, i)]
                    for j in incoming[i]
                )
                for i in self.bus
            ),
            name="PowerBalance"
        )

    def _add_line_flow_equations(self) -> None:
        """
        Enforce Kirchhoff-type AC-linear relation on every *directed* edge:

            P_ij – P_ji  =  B_ij · (θ_i – θ_j)

        where P_ij is the directed active-power flow i → j.

        Because (i,j) and (j,i) always appear together, we loop over the
        *undirected* edge set once and call **addConstrs** so the whole block
        crosses the Python → Gurobi boundary only a single time.
        """
        # Build the undirected edge list just once
        undirected_edges = {tuple(sorted((i, j)))  # (min, max)
                            for i, j in self.power_from_to}

        self.model.addConstrs(
            (
                self.power_from_to[(i, j)] - self.power_from_to[(j, i)]
                == self.B[i, j] * (self.bus_angle_vars[i] - self.bus_angle_vars[j])
                for i, j in undirected_edges
            ),
            name="LineFlow"
        )

    def _add_bus_balance_constraints(self) -> None:
        """
        For every **non-slack** bus i enforce

            P_inj_i  =  Σ sgen_i   −  Σ storage_i   −  P_load_i
        """
        # ------------------------------------------------------------------
        # Collect DER variables bus-wise once, so we don’t scan the list
        # for every bus.  (Assumes each sgen / storage dict has a "bus".)
        # ------------------------------------------------------------------
        sgen_by_bus = {i: [] for i in range(self.number_of_buses)}
        storage_by_bus = {i: [] for i in range(self.number_of_buses)}

        for eid, var in self.sgen_power_vars.items():
            sgen_by_bus[self.sgens[eid]["bus"]].append(var)

        for eid, var in self.storage_power_vars.items():
            storage_by_bus[self.storages[eid]["bus"]].append(var)

        # ------------------------------------------------------------------
        # Vectorised constraint block — one **addConstrs** call
        # ------------------------------------------------------------------
        self.model.addConstrs(
            (
                self.bus_injection_vars[i]
                == quicksum(sgen_by_bus[i])
                - quicksum(storage_by_bus[i])
                - self.load_vector[i]
                for i in range(self.number_of_buses) if i != self.slack_index
            ),
            name="BusBalance"
        )

    def _build_der_vars(
            self,
            devices: dict,
            failed: Dict[str, DERState],
            last: Dict[str, Dict[str, float]],
            min_key: str,
            max_key: str,
            name_prefix: str,
    ) -> Dict[str, Var]:
        """
        Vectorised creation of DER power variables.

        returns
        -------
        Dict[str, gp.Var]  keyed by external device id
        """
        lb, ub = {}, {}

        for eid, data in devices.items():
            state = failed.get(eid, DERState.FULLY_FUNCTIONAL)

            if state == DERState.REQUEST_FAILURE:
                lb[eid] = ub[eid] = last[eid]["old"]
            elif state == DERState.RESPONSE_FAILURE:
                lb[eid] = ub[eid] = last[eid]["new"]
            elif state == DERState.DEVICE_FAILURE:
                lb[eid] = ub[eid] = 0.0
            else:  # fully functional
                lb[eid] = data[min_key]
                ub[eid] = data[max_key]

        # One C-level call: all vars at once
        return self.model.addVars(
            list(devices),
            lb=lb,
            ub=ub,
            name=name_prefix,  # Gurobi will append [eid] automatically
        )

    def _add_sgen_constraints(
            self,
            failed_der_states: Dict[str, DERState],
            last_outputs: Dict[str, Dict[str, float]],
    ) -> None:
        """Create all static-generator (sgen) power variables in one shot."""
        self.sgen_power_vars = self._build_der_vars(
            devices=self.sgens,
            failed=failed_der_states,
            last=last_outputs,
            min_key="p_min",
            max_key="p_max",
            name_prefix="SGenPower",
        )

    def _add_storage_constraints(
            self,
            failed_der_states: Dict[str, DERState],
            last_outputs: Dict[str, Dict[str, float]],
    ) -> None:
        """Create all storage-unit power variables in one shot."""
        self.storage_power_vars = self._build_der_vars(
            devices=self.storages,
            failed=failed_der_states,
            last=last_outputs,
            min_key="min_p",
            max_key="max_p",
            name_prefix="StoragePower",
        )

    # -------------------------------------------------------------------------
    # Objective Construction
    # -------------------------------------------------------------------------
    def _add_line_losses_to_objective_scenarios(
            self,
            obj_expr: LinExpr
    ) -> None:
        """
        Add approximate line losses to the objective across all scenarios.
        Adjust weight_of_loss if you want to penalize line losses.
        """
        weight_of_loss = 0.01  # set to a positive number if you want to penalize losses
        for i, bus_i in self.bus.items():
            for j in range(self.number_of_buses):
                if i != j and (j, i) in self.power_from_to_squared:
                    obj_expr.addTerms(
                        weight_of_loss * self.R[i, j],
                        self.power_from_to_squared[(j, i)]
                    )

    def _add_activated_power_to_objective(self) -> None:
        """
        Penalise any deviation from the nominal set-points:

            • |P_sgen – P_base|  for each static generator
            • |P_storage|        for each storage unit   (charge or discharge)

        One general ABS constraint per device, then add
            weight * Σ |…|  to the objective.
        """
        weight = 1e-3  # positive penalty coefficient

        # ------------------------------------------------------------
        # 1)  Static generators
        # ------------------------------------------------------------
        sgen_ids = list(self.sgen_power_vars)
        diff = self.model.addVars(sgen_ids, lb=-GRB.INFINITY,
                                  name="ΔP_sgen")  # signed deviation
        abs_diff = self.model.addVars(sgen_ids, lb=0.0,
                                      name="|ΔP_sgen|")  # absolute value

        # vectorised linear equation:  Δ = P_base − P_var
        self.model.addConstrs(
            diff[eid] == self.der_base_values[eid] - self.sgen_power_vars[eid]
            for eid in sgen_ids
        )
        # ABS(Δ) = |Δ|
        for eid in sgen_ids:
            self.model.addGenConstrAbs(abs_diff[eid], diff[eid],
                                       name=f"AbsSGen_{eid}")

        # ------------------------------------------------------------
        # 2)  Storage units
        # ------------------------------------------------------------
        stor_ids = list(self.storage_power_vars)
        abs_stor = self.model.addVars(stor_ids, lb=0.0,
                                      name="|P_storage|")

        for eid in stor_ids:
            self.model.addGenConstrAbs(abs_stor[eid],
                                       self.storage_power_vars[eid],
                                       name=f"AbsStor_{eid}")

        # ------------------------------------------------------------
        # 3)  Single objective update
        # ------------------------------------------------------------
        obj_expr = weight * quicksum(abs_diff.values()) \
                    + weight * quicksum(abs_stor.values())

        return obj_expr

    def _build_objective(self, target_slack_injection: float) -> Var:
        """
        Minimise
            | P_slack − target |             (system-wide deviation)
          + activated-power penalties         (added by helper)

        Returns
        -------
        Var
            The top-level absolute-slack-deviation variable so callers
            can inspect or post-process it if needed.
        """

        # ------------------------------------------------------------------
        # 1.  Absolute deviation of slack-bus injection
        # ------------------------------------------------------------------
        abs_slack_dev = self.model.addVar(
            lb=0.0, ub=GRB.INFINITY, name="|ΔP_slack|"
        )

        # Signed deviation  ΔP_slack  =  P_slack − target
        delta = self.model.addVar(
            lb=-GRB.INFINITY, ub=GRB.INFINITY, name="ΔP_slack"
        )
        # The target_slack_injection has to stay alone at the right side so it can be updated better using warm-start
        self.model.addConstr(
            delta + self.bus_injection_vars[self.slack_index] == target_slack_injection,
            name="SlackDeviation"
        )
        self.model.addGenConstrAbs(abs_slack_dev, delta, name="AbsSlackDeviation")

        # ------------------------------------------------------------------
        # 2.  Build complete objective expression
        # ------------------------------------------------------------------
        obj_expr = abs_slack_dev + self._add_activated_power_to_objective()

        self.model.setObjective(obj_expr, GRB.MINIMIZE)
        return abs_slack_dev

    # -------------------------------------------------------------------------
    # Helper Methods
    # -------------------------------------------------------------------------
    @staticmethod
    def _raise_infeasibility_if_needed(model: Model, context: str,
                                       iis_file: str | None = "model_iis.ilp",
                                       preview_limit: int = 10) -> None:
        """
        Check the solver status and raise **InfeasibleModelError** unless
        `model.Status == GRB.OPTIMAL`.

        * If the model is **infeasible**, run an IIS, print a short summary and
          optionally write the IIS to *iis_file* (pass ``None`` to skip).
        * For all other non-optimal statuses, the exception still carries the
          numeric Gurobi status for upstream handling/logging.
        """
        status = model.Status

        if status == GRB.OPTIMAL:
            return

        # ------------------------------------------------------------------
        # Infeasible: compute IIS and provide a short human-readable report
        # ------------------------------------------------------------------
        if status == GRB.INFEASIBLE:
            print(f"[{context}] Model is infeasible – computing IIS …")
            model.computeIIS()

            bad_constr = [c.ConstrName for c in model.getConstrs() if c.IISConstr]
            bad_var_lb = [v.VarName for v in model.getVars() if v.IISLB]
            bad_var_ub = [v.VarName for v in model.getVars() if v.IISUB]

            n_con, n_vlb, n_vub = map(len, (bad_constr, bad_var_lb, bad_var_ub))
            print(f"  • {n_con} infeasible constraints")
            print(f"  • {n_vlb} infeasible lower bounds")
            print(f"  • {n_vub} infeasible upper bounds")

            def _preview(items):
                return ", ".join(items[:preview_limit]) + (" …" if len(items) > preview_limit else "")

            if n_con:
                print("    →", _preview(bad_constr))
            if n_vlb or n_vub:
                print("    →", _preview(bad_var_lb + bad_var_ub))

            # Write IIS file for exploration in Gurobi GUI / text editor
            if iis_file is not None:
                model.write(iis_file)
                print(f"  IIS written to: {iis_file}")

            raise InfeasibleModelError(f"[{context}] infeasible (IIS written).", status)

        # ------------------------------------------------------------------
        # Other non-optimal statuses (unbounded, interrupted, etc.)
        # ------------------------------------------------------------------
        status_name = {
            GRB.UNBOUNDED: "UNBOUNDED",
            GRB.INF_OR_UNBD: "INF_OR_UNBD",
            GRB.SUBOPTIMAL: "SUBOPTIMAL",
            GRB.INTERRUPTED: "INTERRUPTED",
            GRB.TIME_LIMIT: "TIME_LIMIT",
        }.get(status, f"STATUS_{status}")

        raise InfeasibleModelError(f"[{context}] model not optimal: {status_name}.", status)

class InfeasibleModelError(RuntimeError):
    """Raised when a model is not optimal; `status` holds the Gurobi code."""

    def __init__(self, msg: str, status: int) -> None:
        super().__init__(msg)
        self.status = status
