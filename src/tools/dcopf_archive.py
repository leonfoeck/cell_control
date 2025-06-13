import math
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from gurobipy import GRB, LinExpr, Model, Var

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
        self.flow_dir = None

        # Bus / Slack
        self.number_of_buses: int = len(net.bus)
        self.slack_index: int = net.ext_grid.bus.iloc[0]

        # Data containers
        self.bus: Dict[int, Dict[str, Any]] = {}
        self.lines: Dict[str, Dict[str, Any]] = {}
        self.sgens: Dict[str, Dict[str, Any]] = {}
        self.storages: Dict[str, Dict[str, Any]] = {}
        self.loads: Dict[str, Dict[str, Any]] = {}
        self.der_base_values = {}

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

    def set_der_base_values(self, der_base_values: Dict[str, float]):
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
        line_df = self.net.line
        closed = self.net.switch.query("et == 'l' and closed").element
        line_df = line_df[~line_df.index.isin(closed)]

        for line_idx, row in line_df.iterrows():
            # Skip lines with a closed switch connected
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
    def get_der_last_output(self, eid: str) -> float:
        """
        Retrieve the last known setpoint for a DER (storage or sgen).
        """
        if SimulatorAttributes.STORAGE_MODEL_STR in eid:
            return self.storages[eid]["last_known_setpoint"]
        if SimulatorAttributes.STATIC_GEN_MODEL_STR in eid:
            return self.sgens[eid]["last_known_setpoint"]
        raise ValueError(f"DER type not recognized in EID: {eid}")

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

    def update_power_limits(self, eid: str, new_min_p: float, new_max_p: float) -> None:
        """
        Update power limits for a generator or storage element.
        """
        if SimulatorAttributes.STORAGE_MODEL_STR in eid:
            self.storages[eid]["min_p"] = new_min_p
            self.storages[eid]["max_p"] = new_max_p
        elif SimulatorAttributes.STATIC_GEN_MODEL_STR in eid:
            self.sgens[eid]["p_min"] = new_min_p
            self.sgens[eid]["p_max"] = new_max_p
        else:
            raise ValueError(f"Element {eid} not recognized as storage or static gen.")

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
        Solve a multi-scenario DC-OPF considering device and communication failures.

        Args:
            target_slack_injection: Slack bus reference injection.

        Returns:
            A dictionary containing results for slack power, sgen setpoints, storage setpoints, etc.
        """
        if self.model is None:
            self.currently_failed_der = set(failed_der_states.keys())
            self.model = Model("DCOPF_Scenarios")
            # self.model.setParam("Method", 2)
            # self.model.setParam("Crossover", 0)
            # self.model.setParam("FuncNonlinear",0)
            # self.model.setParam("FuncPieces", 128)
            # self.model.setParam("TimeLimit", 4)
            # self.model.setParam("NonConvex", 2)
            # self.model.setParam("MIPFocus", 1)
            self.model.setParam("Threads", 4)
            self.model.setParam("OutputFlag", 0)
            # self.model.setParam(GRB.Param.QCPDual, 1)
            # Variables
            self._create_bus_vars()
            self._create_line_vars()
            self._add_sgen_constraints(failed_der_states, last_outputs)
            self._add_storage_constraints(failed_der_states, last_outputs)

            self.model.addConstr(self.bus_angle_vars[self.slack_index] == 0, name="SlackAngle")

            # Flow + losses constraints
            self._add_power_balance_per_node()
            self._add_line_flow_equations()

            # Bus power balance
            for bus_idx in range(self.number_of_buses):
                if bus_idx == self.slack_index:
                    continue
                expr = self._build_bus_balance_expr(bus_idx, self.load_vector)
                self.model.addConstr(
                    self.bus_injection_vars[bus_idx] == expr,
                    name=f"Bus_{bus_idx}_Injection"
                )

            # Objective
            obj_var = self._build_objective(target_slack_injection=target_slack_injection)
        else:
            failed_der_set = set(failed_der_states.keys())
            newly_failed_der = failed_der_set - self.currently_failed_der
            recovered_der = self.currently_failed_der - failed_der_set
            self.currently_failed_der = failed_der_set

            vars_to_change, new_lb, new_ub = [], [], []

            for eid in recovered_der | newly_failed_der:
                var = (
                    self.storage_power_vars[eid]
                    if SimulatorAttributes.STORAGE_MODEL_STR in eid
                    else self.sgen_power_vars[eid]
                )
                lb, ub = self._bounds_from_state(
                    eid,
                    failed_der_states.get(eid, DERState.FULLY_FUNCTIONAL),
                    last_outputs,
                )
                vars_to_change.append(var)
                new_lb.append(lb)
                new_ub.append(ub)

            # ── push the updates in bulk (no Python loop!) ────────────────
            if vars_to_change:  # guard against empty lists
                self.model.setAttr("LB", vars_to_change, new_lb)
                self.model.setAttr("UB", vars_to_change, new_ub)
            # --- 2│ refresh the slack-deviation helper constraint -----------
            self.model.getConstrByName("SlackDevHelperConstr").setAttr("RHS", target_slack_injection)

            # --- 3│ wipe and rebuild the objective --------------------------
            # main_obj_var = self.model.getVarByName(f"MainObjectiveVar_{self.objective}")

            # b) build fresh linear expression
            # obj_expr = LinExpr(main_obj_var)
            # self._add_activated_power_to_objective(obj_expr)

            # self.model.setObjective(obj_expr, GRB.MINIMIZE)  # overwrites old objective
            self.model.update()

        self.model.optimize()
        self._raise_infeasibility_if_needed(self.model, "Multi-scenario DCOPF")

        # Extract results
        print(target_slack_injection)
        print(self.bus_injection_vars[self.slack_index].X)
        results: Dict[str, Any] = {"slack_power": self.bus_injection_vars[self.slack_index].X, "sgens": {},
                                   "storages": {}}

        for sgen_eid, sgen_obj in self.sgens.items():
            results["sgens"][sgen_eid] = self.sgen_power_vars[sgen_eid].X

        # Storage results
        for st_eid, st_obj in self.storages.items():
            results["storages"][st_eid] = self.storage_power_vars[st_eid].X

        return results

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
        Create bus angle and injection variables for each scenario.

        Returns:
            (angle_vars, injection_vars): Each is keyed by (scenario, bus_index).
        """
        self.bus_angle_vars = {}
        self.bus_injection_vars = {}
        for bus_idx in range(self.number_of_buses):
            self.bus_angle_vars[bus_idx] = self.model.addVar(
                lb=-math.pi, ub=math.pi,
                name=f"Angle_{bus_idx}"
            )
            self.bus_injection_vars[bus_idx] = self.model.addVar(
                lb=-GRB.INFINITY, ub=GRB.INFINITY,
                name=f"Injection_{bus_idx}"
            )

    def _create_line_vars(self) -> None:
        """
        Create line flow and squared-flow variables for each scenario.

        Returns:
            (power_from_to, power_from_to_squared): Each keyed by
            (scenario, from_bus, to_bus).
        """
        self.power_from_to = {}
        self.power_from_to_squared = {}
        self.flow_dir = {}

        for line_obj in self.lines.values():
            fb, tb = line_obj["from_bus"], line_obj["to_bus"]
            s_max = line_obj["line_limit"]

            flow_var = self.model.addVar(
                lb=-s_max, ub=s_max,
                name=f"LineFlow_{fb}_{tb}",
            )
            abs_p = self.model.addVar(lb=0, ub=s_max, name=f"AbsFlow_{fb}_{tb}")
            self.model.addGenConstrAbs(abs_p, flow_var, name=f"AbsConstr_{fb}_{tb}")

            sq_flow_var = self.model.addVar(
                lb=0, ub=s_max ** 2,
                name=f"FlowSq_{fb}_{tb}",
            )

            num_steps = 20
            pwl_x_points = np.linspace(0, s_max, num_steps + 1, endpoint=True)
            pwl_y_points = np.square(pwl_x_points)
            self.model.addGenConstrPWL(abs_p, sq_flow_var, self._pwl_x_points, self._pwl_y_points,
                                       name=f"SquareFlow_{fb}_{tb}")
            # self.model.addGenConstrPow(flow_var, sq_flow_var, 2.0, name=f"{fb}_{tb}_sq")
            """
            self.model.addGenConstrPow(
                fwd_var,  # x
                sq_fwd_var,  # y
                2.0,  # exponent
                name=f"SquareFlow_{fb}_{tb}",
                options="FuncNonlinear=1"
            )


            bwd_var = self.model.addVar(
                lb=0, ub=s_max,
                name=f"LineFlow_{tb}_{fb}",
            )

            sq_bwd_var = self.model.addVar(
                lb=0, ub=s_max ** 2,
                name=f"FlowSq_{tb}_{fb}",
            )
            self.model.addGenConstrPWL(bwd_var, sq_bwd_var, self._pwl_x_points, self._pwl_y_points,name=f"SquareFlow_{tb}_{fb}")


            self.model.addGenConstrPow(
                bwd_var,
                sq_bwd_var,
                2.0,
                name=f"SquareFlow_{tb}_{fb}",
                options="FuncNonlinear=1"
            )
            """

            z = self.model.addVar(vtype=GRB.BINARY, name=f"FlowDirection_{fb}_{tb}")
            # Lower bound
            self.model.addConstr(flow_var >= -s_max * (1 - z),
                                 name=f"FlowLB_{fb}_{tb}")
            # Upper bound
            self.model.addConstr(flow_var <= s_max * z,
                                 name=f"FlowUB_{fb}_{tb}")

            # self.model.addConstr(bwd_var <= s_max * (1 - z), name=f"BwdDirConstr_{fb}_{tb}")

            # self.model.addConstr(fwd_var <= s_max, name=f"FwdDirConstr_{fb}_{tb}")
            # self.model.addConstr(bwd_var <= s_max, name=f"BwdDirConstr_{fb}_{tb}")

            # model.addConstr(fwd_var + bwd_var >= 0.1, name=f"Helper_{fb}_{tb}_scen_{omega}")

            # model.addConstr(fwd_var + bwd_var <= s_max, name=f"Helper_{fb}_{tb}_scen_{omega}")

            self.flow_dir[(fb, tb)] = z
            self.flow_dir[(tb, fb)] = z
            self.power_from_to[(fb, tb)] = flow_var
            self.power_from_to_squared[(fb, tb)] = sq_flow_var
            self.power_from_to[(tb, fb)] = flow_var
            self.power_from_to_squared[(tb, fb)] = sq_flow_var

    # -------------------------------------------------------------------------
    # Constraint Builders
    # -------------------------------------------------------------------------
    def _add_power_balance_per_node(self) -> None:
        """
        Approximate each bus's injection from:
            sum(B(i,j)*(theta_i - theta_j + R(i,j)*i_corr_factor*flow^2).
        """
        for i, bus_i in self.bus.items():
            expr = LinExpr()
            for j in range(self.number_of_buses):
                # We look for the "incoming" squared flow from j->i
                if i != j and (j, i) in self.power_from_to_squared:
                    theta_diff = (self.bus_angle_vars[i] - self.bus_angle_vars[j])
                    expr += self.B[i, j] * theta_diff
                    if (j, i) in self.branches:
                        expr += self.R[i, j] * self.power_from_to_squared[(i, j)] * self.flow_dir[(i, j)]
                    else:
                        expr += self.R[i, j] * self.power_from_to_squared[(i, j)] * (1 - self.flow_dir[(i, j)])

            self.model.addConstr(
                self.bus_injection_vars[i] == expr,
                name=f"Power_Balance_Lines_Bus_{i}"
            )

    def _add_line_flow_equations(self) -> None:
        """
        Enforce the forward/backward flow difference for each line to
        match B(i,j)*(theta_i - theta_j.
        """
        for (i, j), f_ij in self.power_from_to.items():
            if i < j:  # ensure each undirected line is handled once
                rhs = self.B[i, j] * (self.bus_angle_vars[i] - self.bus_angle_vars[j])
                self.model.addConstr(f_ij == rhs,
                                     name=f"Line_{i}_{j}_Flow")

    def _build_bus_balance_expr(
            self,
            bus_idx: int,
            load_array: np.ndarray
    ) -> LinExpr:
        """
        Create an expression for bus power balance: sum of
        sgen (or last setpoint if communication failure),
        minus storage (or last setpoint if failure),
        minus load.
        """
        expr = LinExpr(-load_array[bus_idx])

        for der_id in self.bus[bus_idx]["der"]:
            if SimulatorAttributes.STATIC_GEN_MODEL_STR in der_id:
                expr.addTerms(1.0, self.sgen_power_vars[der_id])
            elif SimulatorAttributes.STORAGE_MODEL_STR in der_id:
                expr.addTerms(-1.0, self.storage_power_vars[der_id])

        return expr

    def _add_sgen_constraints(self, failed_der_states: Dict[str, DERState],
                              last_outputs: Dict[str, Dict[str, float]]) -> None:
        """
        Create sgen variables with bounds, returning a dict keyed by sgen ID.
        """
        self.sgen_power_vars = {}
        for eid, sgen_data in self.sgens.items():
            if eid in failed_der_states:
                der_state = failed_der_states[eid]
            else:
                der_state = DERState.FULLY_FUNCTIONAL
            if der_state == DERState.REQUEST_FAILURE:
                lb = last_outputs[eid]["old"]
                ub = last_outputs[eid]["old"]
            elif der_state == DERState.RESPONSE_FAILURE:
                lb = last_outputs[eid]["new"]
                ub = last_outputs[eid]["new"]
            elif der_state == DERState.DEVICE_FAILURE:
                lb = 0.0
                ub = 0.0
            else:
                lb = sgen_data["p_min"]
                ub = sgen_data["p_max"]
            var = self.model.addVar(
                lb=lb,
                ub=ub,
                name=f"SGenPower_{sgen_data['bus']}_{sgen_data['id']}"
            )
            self.sgen_power_vars[eid] = var

    def _add_storage_constraints(self, failed_der_states: Dict[str, DERState],
                                 last_outputs: Dict[str, Dict[str, float]]) -> None:
        """
        Create storage variables with bounds, returning a dict keyed by storage ID.
        """
        self.storage_power_vars = {}
        for eid, st_data in self.storages.items():
            if eid in failed_der_states:
                der_state = failed_der_states[eid]
            else:
                der_state = DERState.FULLY_FUNCTIONAL
            if der_state == DERState.REQUEST_FAILURE:
                lb = last_outputs[eid]["old"]
                ub = last_outputs[eid]["old"]
            elif der_state == DERState.RESPONSE_FAILURE:
                lb = last_outputs[eid]["new"]
                ub = last_outputs[eid]["new"]
            elif der_state == DERState.DEVICE_FAILURE:
                lb = 0.0
                ub = 0.0
            else:
                lb = st_data["min_p"]
                ub = st_data["max_p"]
            var = self.model.addVar(
                lb=lb,
                ub=ub,
                name=f"StoragePower_{st_data['bus']}_{st_data['id']}"
            )
            self.storage_power_vars[eid] = var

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

    def _add_activated_power_to_objective(
            self,
            obj_expr: LinExpr,
    ) -> None:
        """
        Penalize activated power (deviation from base values and use of storage).
        Adds auxiliary variables for absolute deviation and includes them in the objective.
        """
        weight_of_activated_power = 0.001  # positive value to penalize

        for eid, var in self.sgen_power_vars.items():
            diff = self.model.addVar(lb=-GRB.INFINITY, ub=GRB.INFINITY, name=f"sgen_abs_{eid}")
            abs_diff = self.model.addVar(lb=0, ub=GRB.INFINITY, name=f"abs_diff_{eid}")
            self.model.addConstr(diff == self.der_base_values[eid] - var, name=f"sgen_diff_{eid}")
            # model.addGenConstrAbs(abs_diff, diff, name=f"abs_diff_{idx}")
            self.model.addConstr(abs_diff >= diff, name=f"helper_sgen_active_pos_{eid}")
            self.model.addConstr(abs_diff >= -diff, name=f"helper_sgen_active_neg_{eid}")
            obj_expr.addTerms(weight_of_activated_power, abs_diff)

        for eid, var in self.storage_power_vars.items():
            abs_stor_var = self.model.addVar(lb=0, ub=GRB.INFINITY, name=f"storage_abs_{eid}")
            # model.addGenConstrAbs(abs_stor_var, var, name=f"storage_abs_{idx}")
            self.model.addConstr(abs_stor_var >= var, name=f"storage_constr_pos_{eid}")
            self.model.addConstr(abs_stor_var >= -var, name=f"storage_constr_neg_{eid}")
            obj_expr.addTerms(weight_of_activated_power, abs_stor_var)

    def _build_objective(
            self,
            target_slack_injection: float,
    ) -> Var:
        """
        Construct the objective for single- or multi-scenario usage, supporting
        'e_avg' or 'e_max' objectives. Adds approximate line losses if desired.

        Returns:
            (main_obj_var, scenario_dev_vars):
              - main_obj_var: The aggregated objective variable (e.g., e_avg or e_max).
              - scenario_dev_vars: A dict of scenario -> absolute slack deviation Var.
        """
        main_obj_var = self.model.addVar(lb=0, ub=GRB.INFINITY, name=f"MainObjectiveVar_{self.objective}")

        # Helper for (target - actual slack injection)
        dev_helper = self.model.addVar(
            lb=-GRB.INFINITY,
            ub=GRB.INFINITY,
            name="SlackDevHelper"
        )
        self.model.addConstr(
            dev_helper + self.bus_injection_vars[self.slack_index] == target_slack_injection,
            name="SlackDevHelperConstr"
        )
        self.model.addGenConstrAbs(main_obj_var, dev_helper, name="SlackAbsDevConstr")
        # model.addConstr(main_obj_var >= dev_helper, name="SlackAbsDevConstrPos")
        # model.addConstr(main_obj_var >= -dev_helper, name="SlackAbsDevConstrNeg")

        # Build final objective = main_obj_var + line losses
        obj_expr = LinExpr(main_obj_var)
        # self._add_line_losses_to_objective_scenarios(obj_expr, line_flow_sq_vars)
        self._add_activated_power_to_objective(obj_expr)
        self.model.setObjective(obj_expr, GRB.MINIMIZE)

        return main_obj_var

    # -------------------------------------------------------------------------
    # Helper Methods
    # -------------------------------------------------------------------------
    @staticmethod
    def _raise_infeasibility_if_needed(model: Model, context: str) -> None:
        """
        If model is infeasible, attempt an IIS analysis and raise ValueError.
        Also raises if model is not optimal.
        """
        if model.Status == GRB.INFEASIBLE:
            print(f"{context} model is infeasible. Attempting IIS analysis...")
            model.computeIIS()
            for constr in model.getConstrs():
                if constr.IISConstr:
                    print(f"Infeasible Constraint: {constr.ConstrName}")
            for var in model.getVars():
                if var.IISLB or var.IISUB:
                    print(f"Infeasible Variable: {var.VarName}")
            raise ValueError(f"{context} infeasible. See IIS analysis for details.")
        if model.Status != GRB.OPTIMAL:
            raise ValueError(f"{context} not optimal. Status: {model.Status}")

        """
        This module provides a CentralControllerSimulator class that interfaces with a DC-OPF
        controller (DCOptimalPowerFlow) to manage and update power setpoints of generators,
        storages, and loads. It also handles device failures (fully functional, device failure,
        communication failure) and multi-scenario DC-OPF solutions.
        """

        import heapq
        import itertools
        from dataclasses import dataclass
        from typing import Any, Optional, Set

        import mosaik_api_v3
        import numpy as np
        import pandapower as pp
        from numpy.core.numeric import Infinity
        from typing_extensions import override
        from sklearn_extra.cluster import KMedoids
        import pandapower.topology as top
        from typing import List, Dict
        import time as Time

        from src.simulations.controllers.dc_opf_controller import DCOptimalPowerFlow
        from src.simulations.utils.der_state import DERState
        from src.simulations.utils.simulator_attributes import SimulatorAttributes

        @dataclass
        class DERInfo:
            real_state: DERState  # current failure state
            predicted_state: DERState
            last_output: float  # most recent REAL output
            predicted_old: float  # OPF‐predicted “old” setpoint
            predicted_new: float  # OPF‐predicted “new” setpoint

        class CentralControllerSimulator(mosaik_api_v3.Simulator):
            """Central Controller simulator that orchestrates DC-OPF to manage DER setpoints.

            This simulator:
              - Tracks device failures and updates a DCOptimalPowerFlow instance accordingly.
              - Receives error signals (e.g., from the grid) and aFRR target signals.
              - Computes new setpoints for sgens and storages based on OPF results.
              - Handles multi-scenario logic if certain DERs fail with different states
                (device or communication failure).

            Attributes:
                _sid (str): Simulator ID assigned by Mosaik.
                _step_size (float): Simulation step size.
                time_resolution (float): Simulation time resolution in seconds.
                dc_opf_scenario (Optional[DCOptimalPowerFlow]): The DC-OPF object for computing setpoints.
                der_states (List[tuple]): Heap of (time, eid, DERState) indicating DER state changes.
                currently_failed_ders (Set[str]): The set of DER EIDs currently failed.
                _child_entities (Dict[str, Dict[str, float]]): Maintains a dictionary of DERs and their
                    associated power change attributes, e.g. {eid -> {P[MW]: value}}.
                _last_error (float): The last error signal processed (for multi-scenario scoring).
                _last_failed (Set[str]): The last known set of failed DERs.
                _scenarios (Dict[int, Dict[str, DERState]]): Multi-scenario dictionary storing per-scenario
                    states of DERs.
                _scenario_distribution (Dict[int, float]): Weighted distribution across scenario indices.
            """

            META = {
                "api_version": "3.0",
                "type": "time-based",
                "models": {
                    SimulatorAttributes.CENTRAL_CONTROLLER_SIM_MODEL: {
                        "public": True,
                        "params": ["net", "der_states", "include_failures_in_dcopf", "objective_function",
                                   "base_values_grid",
                                   "scenario_choser"],
                        "attrs": [SimulatorAttributes.AFRR_TARGET_STR, SimulatorAttributes.ERROR,
                                  SimulatorAttributes.PREDICTED_FAILURE_STATES, SimulatorAttributes.REAL_FAILURE_STATES,
                                  "power_ext_grid"],
                        "any_inputs": True,
                    },
                    SimulatorAttributes.STORAGE_MODEL_STR: {
                        "public": True,
                        "params": [],
                        "attrs": [
                            SimulatorAttributes.POWER_CHANGE,
                            SimulatorAttributes.POWER_REDUCTION_LIMIT,
                            SimulatorAttributes.POWER_INCREASE_LIMIT,
                        ],
                        "any_inputs": True,
                    },
                    SimulatorAttributes.STATIC_GEN_MODEL_STR: {
                        "public": True,
                        "params": [],
                        "attrs": [
                            SimulatorAttributes.POWER_CHANGE,
                            SimulatorAttributes.POWER_REDUCTION_LIMIT,
                            SimulatorAttributes.POWER_INCREASE_LIMIT,
                        ],
                        "any_inputs": True,
                    },
                    SimulatorAttributes.LOAD_MODEL_STR: {
                        "public": True,
                        "params": ["gamma"],
                        "attrs": [SimulatorAttributes.POWER_CHANGE],
                        "any_inputs": True,
                    },
                },
            }

            def __init__(self) -> None:
                """Initialize the CentralControllerSimulator with default settings."""
                super().__init__(self.META)
                self._sid: str = ""
                self._step_size: int = 1
                self.time_resolution: float = 1.0
                self.dc_opf_scenario: Optional[DCOptimalPowerFlow] = None

                # Data structures for DER states and tracking
                self.der_states: List[tuple] = []
                self.currently_failed_ders: Set[str] = set()
                self.real_failure_states: Dict[str, DERState] = {}

                # Child entities and aggregator
                self._child_entities: Dict[str, Dict[str, float]] = {}
                self._last_error: float = 0.0
                self._last_failed: Set[str] = set()
                self._scenarios: Dict[str, DERState] = {}
                self._base_value_ext_grid: float = 0.0
                self._last_outputs: Dict[str, float] = {}
                self._base_der_values = Dict[str, float]
                # --- New attributes for delayed scenario update ---
                # These hold the new (pending) scenario computed when an error/change is detected.
                # It will be applied one DC-OPF cycle later.
                self._pending_scenario_1: Dict[str, DERState] = {}
                self._pending_scenario_2: Dict[str, DERState] = {}
                self._pending_counter_1: int = 0
                self._pending_counter_2: int = 0
                self._pending_recovered_der_1: Set[str] = set()
                self._pending_recovered_der_2: Set[str] = set()
                self._predicted_change: Dict[str, Dict[str, float]] = {}

                self._poi_value: float = 0.0
                self._last_poi_value: float = 0.0
                self.slack_sensitivities: Dict[str, Dict[str, float]] = {}

            @override
            def init(self, sid: str, time_resolution: float = 1.0, **sim_params: Any) -> Dict[str, Any]:
                """Initialize the simulator.

                Args:
                    sid: The simulator ID assigned by Mosaik.
                    time_resolution: The time resolution of the simulation in seconds.
                    **sim_params: Additional parameters such as step_size, net, der_states, etc.

                Returns:
                    The metadata dictionary for this simulator.
                """
                self._sid = sid
                self._step_size = sim_params.get("step_size", 1.0)
                self._gamma = sim_params.get("gamma")
                self.time_resolution = time_resolution
                self.scenario_choser = sim_params.get("scenario_choser", "normal")

                der_states_dict = sim_params.get("der_states", {})
                if der_states_dict is not None and sim_params.get("include_failures_in_dcopf", True):
                    # Transform the dictionary format into a heap
                    der_list = [
                        (entry[0], der_id, entry[1])
                        for der_id, state_list in der_states_dict.items()
                        for entry in state_list
                    ]
                    heapq.heapify(der_list)
                    self.der_states = der_list

                return self.meta

            @override
            def create(self, num: int, model: str, **model_params: Any) -> List[Dict[str, Any]]:
                """Create the central controller entity.

                Args:
                    num: Number of entities to create (must be 1).
                    model: Model name (should be the central controller).
                    **model_params: Additional model params such as 'net', 'objective_function', etc.

                Raises:
                    ValueError: If an unknown model type is requested or multiple entities are created.

                Returns:
                    A list containing a single dict describing the created entity.
                """
                if model == SimulatorAttributes.CENTRAL_CONTROLLER_SIM_MODEL:
                    if num != 1:
                        raise ValueError("Only one Grid entity can be created.")
                    return [self._create_controller_entity(**model_params)]
                raise ValueError(f"Unknown model type: {model}")

            def _create_controller_entity(self, net: Any, objective_function: str, base_values_grid) -> Dict[str, Any]:
                """Instantiate the DC OPF scenario and create child entities for the DERs.

                Args:
                    net: pandapower network instance.
                    objective_function: The OPF objective ('e_avg', 'e_max', etc.).

                Raises:
                    ValueError: If a DCOPFScenario (dc_opf_scenario) is already created.

                Returns:
                    A dictionary describing the central controller entity and its children.
                """
                if self.dc_opf_scenario is not None:
                    raise ValueError("DCOPFScenario already created.")

                self._base_values_grid = base_values_grid

                self._same_base_values = all(x == base_values_grid[0] for x in base_values_grid)

                self._base_value_ext_grid = base_values_grid[0] if self._same_base_values else None

                self._net = net
                self.rng = np.random.default_rng(42)  # initialize once at the start of your script

                # self._compute_slack_sensitivities()

                self.dc_opf_scenario = DCOptimalPowerFlow(
                    net, objective=objective_function
                )
                child_entities = self._create_child_entities(net)

                self._precompute_der_distances()

                return {
                    "eid": SimulatorAttributes.CENTRAL_CONTROLLER_EID,
                    "type": SimulatorAttributes.CENTRAL_CONTROLLER_SIM_MODEL,
                    "children": child_entities,
                }

            def _create_child_entities(self, net: pp.pandapowerNet) -> List[Dict[str, Any]]:
                """Create child entities for each SGen, Storage, and Load in the pandapower net.

                Args:
                    net: A pandapowerNet object representing the grid.

                Returns:
                    A list of dictionaries, each describing one child entity.
                """
                child_entities: List[Dict[str, Any]] = []

                # Static Generators
                for index, sgen in net.sgen.iterrows():
                    eid = f"{SimulatorAttributes.STATIC_GEN_ID}-{index}"
                    child_entities.append({"eid": eid, "type": SimulatorAttributes.STATIC_GEN_MODEL_STR})
                    self._child_entities[eid] = {SimulatorAttributes.POWER_CHANGE: sgen["p_mw"]}

                # Storages
                for index, storage in net.storage.iterrows():
                    eid = f"{SimulatorAttributes.STORAGE_ID}-{index}"
                    child_entities.append({"eid": eid, "type": SimulatorAttributes.STORAGE_MODEL_STR})
                    self._child_entities[eid] = {SimulatorAttributes.POWER_CHANGE: storage["p_mw"]}

                # Loads
                for index, load in net.load.iterrows():
                    eid = f"{SimulatorAttributes.LOAD_MODEL_STR}-{index}"
                    child_entities.append({"eid": eid, "type": SimulatorAttributes.LOAD_MODEL_STR})
                    self._child_entities[eid] = {SimulatorAttributes.POWER_CHANGE: load["p_mw"]}

                return child_entities

            @override
            def step(
                    self,
                    time: int,
                    inputs: Dict[str, Dict[str, Dict[str, float]]],
                    max_advance: int,
            ) -> int:
                """Advance the simulation by one step.

                This method checks for scheduled DER state changes (device/communication failures),
                updates the scenario distribution if the failed DER set changes, updates load or
                power limits if needed, and solves the DC-OPF. The OPF results are then used to set
                new power setpoints for storages and static generators.

                Args:
                    time: Current simulation time step in Mosaik.
                    inputs: A mapping from entity IDs to attribute values.
                    max_advance: The maximum time step this simulator can advance.

                Returns:
                    The next simulation time step.
                """
                # Check if any DER states are scheduled for this timestep

                self._handle_der_state_changes(time)

                self._process_der_inputs(time, inputs)

                # Recompute scenario distribution if new DERs failed

                if np.isclose((time * self.time_resolution) % 900, 0.0, atol=1e-9):
                    if not self._same_base_values:
                        step_idx = int((time * self.time_resolution) // 900)
                        self._base_value_ext_grid = self._base_values_grid[step_idx]

                if np.isclose((time * self.time_resolution) % 4, 0.0, atol=1e-9):
                    start_time = Time.time()  # record start time
                    if self._pending_scenario_1 or self._pending_recovered_der_1:
                        self._pending_counter_1 -= 1
                        if self._pending_counter_1 == 0:
                            self._scenarios = {**self._scenarios, **self._pending_scenario_1}
                            self._scenarios = {der: state for der, state in self._scenarios.items() if
                                               der not in self._pending_recovered_der_1}
                            self._pending_scenario_1 = {}
                            self._pending_recovered_der_1 = set()
                    if self._pending_scenario_2 or self._pending_recovered_der_2:
                        self._pending_counter_2 -= 1
                        if self._pending_counter_2 == 0:
                            self._scenarios = {**self._scenarios, **self._pending_scenario_2}
                            self._scenarios = {der: state for der, state in self._scenarios.items() if
                                               der not in self._pending_recovered_der_2}
                            self._pending_scenario_2 = {}
                            self._pending_recovered_der_2 = set()
                    self._update_scenario_distribution_if_needed(time)
                    self._update_load_and_power_limits(inputs)
                    self.dc_opf_scenario.update_load_vector()
                    afrr_target: Optional[float] = self._fetch_afrr_target(inputs)
                    target_slack_injection = self._base_value_ext_grid - afrr_target

                    # Solve DC-OPF using the (active) scenario data
                    results = self.dc_opf_scenario.solve_dcopf(
                        target_slack_injection,
                        failed_der_states=self._scenarios,
                        last_outputs=self._predicted_change
                    )
                    for eid, value in results["sgens"].items():
                        if eid not in self.currently_failed_ders:
                            old_value = self._predicted_change[eid]["new"]
                            self._predicted_change[eid]["old"] = old_value
                            self._predicted_change[eid]["new"] = value
                        self._child_entities[eid][SimulatorAttributes.POWER_CHANGE] = value
                    for eid, value in results["storages"].items():
                        if eid not in self.currently_failed_ders:
                            old_value = self._predicted_change[eid]["new"]
                            self._predicted_change[eid]["old"] = old_value
                            self._predicted_change[eid]["new"] = value
                        self._child_entities[eid][SimulatorAttributes.POWER_CHANGE] = value
                    self._last_poi_value = self._poi_value
                    end_time = Time.time()  # record end time
                    print(f"Time taken for DC-OPF: {end_time - start_time} seconds")

                return time + self._step_size

            def _process_der_inputs(self, time: float, inputs: Dict[str, Dict[str, Dict[str, float]]]) -> None:
                """Process the input data for DERs."""
                self._poi_value = 0.0
                base_der_values = {}
                for eid, attrs in inputs.items():
                    if SimulatorAttributes.STATIC_GEN_MODEL_STR in eid or SimulatorAttributes.STORAGE_MODEL_STR in eid:
                        for attr, values in attrs.items():
                            if attr == SimulatorAttributes.POWER_CHANGE:
                                if time == 0:
                                    self._predicted_change[eid] = {"old": sum(values.values()),
                                                                   "new": sum(values.values())}
                                    base_der_values[eid] = sum(values.values())
                                value = list(values.values())[0]
                                if value != DERState.UNRESPONSIVE:
                                    if eid in self.currently_failed_ders:
                                        self.currently_failed_ders.remove(eid)
                                    self._last_outputs[eid] = sum(values.values())
                                else:
                                    self.currently_failed_ders.add(eid)
                    elif eid == SimulatorAttributes.CENTRAL_CONTROLLER_EID:
                        for attr, values in attrs.items():
                            if attr == "power_ext_grid":
                                self._poi_value = sum(values.values())
                if time == 0:
                    self.dc_opf_scenario.set_der_base_values(base_der_values)

            def _handle_der_state_changes(self, time: int) -> None:
                """Pop DER state changes from the heap if they are scheduled for the current time."""
                if not self.der_states:
                    return
                # -40 because of computation delay in centralized strategy
                while self.der_states and round(self.der_states[0][0] / self.time_resolution) <= time:
                    _, eid, state = heapq.heappop(self.der_states)
                    if state == DERState.FULLY_FUNCTIONAL and eid in self.real_failure_states:
                        self.real_failure_states.pop(eid)
                    else:
                        self.real_failure_states[eid] = state

            def _update_scenario_distribution_if_needed(self, time: int) -> None:
                """
                Recompute scenario distribution if the set of failed DERs has changed.

                Only update the failure states for DERs that are newly failed since the last check
                and remove those DERs that have recovered from the active scenario.
                The new scenario update is applied after a delay (e.g., 2 DC-OPF cycles).
                """
                # Only update at the scheduled interval and if there is any change
                if self.currently_failed_ders != self._last_failed:
                    # Identify recovered DERs and newly failed DERs.
                    recovered_ders = self._last_failed - self.currently_failed_ders
                    newly_failed_ders = self.currently_failed_ders - self._last_failed

                    # For newly failed DERs, generate failure scenarios.
                    if newly_failed_ders:
                        # Compute delta_error for scenario scoring.
                        predicted_POI_change = 0.0
                        for eid, value in self._predicted_change.items():
                            if eid in self.currently_failed_ders:
                                predicted_POI_change += 0.0
                            else:
                                if SimulatorAttributes.STATIC_GEN_MODEL_STR in eid:
                                    predicted_POI_change += value["old"] - value["new"]
                                else:
                                    predicted_POI_change += value["new"] - value["old"]

                        delta_error = (self._last_poi_value + predicted_POI_change) - self._poi_value
                        if self.scenario_choser == "normal":
                            new_scenarios = self.generate_failure_scenarios(list(newly_failed_ders))
                            min_scenario_score = Infinity
                            best_new_scenario = None
                            for scenario in new_scenarios:
                                total_active_power = 0.0
                                for der_eid, state in scenario.items():
                                    if state == DERState.DEVICE_FAILURE:
                                        if SimulatorAttributes.STATIC_GEN_MODEL_STR in der_eid:
                                            total_active_power -= self._last_outputs[der_eid]
                                        elif SimulatorAttributes.STORAGE_MODEL_STR in der_eid:
                                            total_active_power += self._last_outputs[der_eid]
                                    elif state == DERState.RESPONSE_FAILURE:  # maybe response
                                        if SimulatorAttributes.STATIC_GEN_MODEL_STR in der_eid:
                                            total_active_power -= self._predicted_change[der_eid]["old"] - \
                                                                  self._predicted_change[der_eid]["new"]
                                        elif SimulatorAttributes.STORAGE_MODEL_STR in der_eid:
                                            total_active_power += self._predicted_change[der_eid]["old"] - \
                                                                  self._predicted_change[der_eid]["new"]
                                scenario_score = abs(delta_error - total_active_power)
                                if scenario_score < min_scenario_score:
                                    min_scenario_score = scenario_score
                                    best_new_scenario = scenario


                        elif self.scenario_choser == "device":
                            best_new_scenario = {}
                            for der in newly_failed_ders:
                                best_new_scenario[der] = DERState.DEVICE_FAILURE
                        elif self.scenario_choser == "request":
                            best_new_scenario = {}
                            for der in newly_failed_ders:
                                best_new_scenario[der] = DERState.REQUEST_FAILURE
                        elif self.scenario_choser == "response":
                            best_new_scenario = {}
                            for der in newly_failed_ders:
                                best_new_scenario[der] = DERState.RESPONSE_FAILURE
                        elif self.scenario_choser == "random":
                            best_new_scenario = {}
                            for der in newly_failed_ders:
                                best_new_scenario[der] = self.rng.choice(
                                    [DERState.DEVICE_FAILURE, DERState.REQUEST_FAILURE, DERState.RESPONSE_FAILURE])

                    else:
                        best_new_scenario = {}

                    # If no update is pending in slot 1, schedule it there.
                    if not self._pending_scenario_1 and not self._pending_recovered_der_1:
                        self._pending_recovered_der_1 = recovered_ders
                        self._pending_scenario_1 = best_new_scenario
                        self._pending_counter_1 = 1  # Fixed delay of 2 steps
                    else:
                        # Otherwise, schedule the new change in slot 2.
                        self._pending_recovered_der_2 = recovered_ders
                        self._pending_scenario_2 = best_new_scenario
                        self._pending_counter_2 = 1
                    self._last_failed = self.currently_failed_ders.copy()

            @staticmethod
            def _fetch_afrr_target(inputs: Dict[str, Dict[str, Dict[str, float]]]
                                   ) -> Optional[float]:
                """Fetch the aFRR target injection if provided in the inputs."""
                target_slack_injection = None
                cc_input = inputs.get(SimulatorAttributes.CENTRAL_CONTROLLER_EID, {})
                if SimulatorAttributes.AFRR_TARGET_STR in cc_input:
                    target_slack_injection = sum(cc_input[SimulatorAttributes.AFRR_TARGET_STR].values())
                return target_slack_injection

            def _update_load_and_power_limits(self, inputs: Dict[str, Dict[str, Dict[str, float]]]) -> None:
                """Update loads and power limits for storages or static generators at 15-minute intervals."""
                for eid in self._child_entities.keys():
                    if eid not in inputs:
                        continue
                    attrs = inputs[eid]
                    if SimulatorAttributes.LOAD_MODEL_STR in eid:
                        # Update load
                        for attr, values in attrs.items():
                            val_sum = sum(values.values())
                            self.dc_opf_scenario.update_load(eid, val_sum)
                    else:
                        p_min = None
                        p_max = None
                        for attr, values in attrs.items():
                            if attr == SimulatorAttributes.POWER_REDUCTION_LIMIT:
                                p_min = sum(values.values())
                            elif attr == SimulatorAttributes.POWER_INCREASE_LIMIT:
                                p_max = sum(values.values())
                        if p_min is not None and p_max is not None:
                            self.dc_opf_scenario.update_power_limits(eid, p_min, p_max)

            @override
            def get_data(self, outputs: Dict[str, List[str]]) -> Dict[str, Dict[str, Any]]:
                """Provide the power change data to connected simulators.

                Args:
                    outputs: A dictionary mapping entity IDs to a list of requested attributes.

                Returns:
                    A dictionary containing the requested attributes for each entity.
                """
                data: Dict[str, Dict[str, float]] = {}
                for eid, attrs in outputs.items():
                    if eid == SimulatorAttributes.CENTRAL_CONTROLLER_EID:
                        data[eid] = {}
                        for attr in attrs:
                            if attr == SimulatorAttributes.PREDICTED_FAILURE_STATES:
                                if self._scenarios is not None and len(self._scenarios) > 0:
                                    data[eid][attr] = self._scenarios
                                else:
                                    data[eid][attr] = {}
                            elif attr == SimulatorAttributes.REAL_FAILURE_STATES:
                                if self.real_failure_states is not None and len(self.real_failure_states) > 0:
                                    data[eid][attr] = self.real_failure_states
                                else:
                                    data[eid][attr] = {}
                    else:

                        model = self._child_entities.get(eid, {})
                        data[eid] = {}
                        for attr in attrs:
                            if attr == SimulatorAttributes.POWER_CHANGE and attr in model:
                                data[eid][attr] = model[attr]
                return data

            def generate_failure_scenarios(self,
                                           der_list: List[str],
                                           feasible_free_der_limit: int = 12,
                                           zero_threshold: float = 1e-6):
                """
                Lazily generate failure scenarios to avoid MemoryError.
                Yields one scenario at a time.
                """
                fixed_states = {}
                restricted_der = []
                free_ders = []

                # Classify each DER
                for der in der_list:
                    output = self._last_outputs.get(der, 0.0)
                    prev_new = self._predicted_change.get(der, {}).get("new", 0.0)
                    prev_old = self._predicted_change.get(der, {}).get("old", 0.0)
                    if abs(output) <= zero_threshold:
                        fixed_states[der] = DERState.DEVICE_FAILURE
                    elif prev_new == prev_old:
                        restricted_der.append(der)
                    else:
                        free_ders.append(der)

                # Helper to yield combined scenarios
                def small_enumeration():
                    for free_combo in itertools.product(
                            [DERState.DEVICE_FAILURE, DERState.RESPONSE_FAILURE, DERState.REQUEST_FAILURE],
                            repeat=len(free_ders)):
                        free_scenario = {d: s for d, s in zip(free_ders, free_combo)}
                        for restricted_combo in itertools.product(
                                [DERState.DEVICE_FAILURE, DERState.REQUEST_FAILURE],
                                repeat=len(restricted_der)):
                            restricted_scenario = {d: s for d, s in zip(restricted_der, restricted_combo)}
                            yield {**fixed_states, **restricted_scenario, **free_scenario}

                # Decide enumeration or clustering
                small_count = 3 ** len(free_ders) + 2 ** len(restricted_der)
                if small_count <= 3 ** feasible_free_der_limit:
                    yield from small_enumeration()
                    return

                # Clustering fallback
                # Map each DER to bus
                der_bus = {
                    f"{SimulatorAttributes.STORAGE_MODEL_STR}-{idx}": row.bus
                    for idx, row in self._net.storage.iterrows()
                }
                der_bus.update({
                    f"{SimulatorAttributes.STATIC_GEN_MODEL_STR}-{idx}": row.bus
                    for idx, row in self._net.sgen.iterrows()
                })
                clustered = restricted_der + free_ders
                der_clusters = self.cluster_failed_ders_by_distance(
                    clustered, feasible_free_der_limit, der_bus
                )

                # Lazy generation over cluster states
                for combo in itertools.product(
                        [DERState.DEVICE_FAILURE, DERState.RESPONSE_FAILURE, DERState.REQUEST_FAILURE],
                        repeat=len(der_clusters)):
                    scenario = {}
                    for label, state in enumerate(combo):
                        for der in der_clusters[label]:
                            # enforce restricted mapping
                            if der in restricted_der and state == DERState.RESPONSE_FAILURE:
                                scenario[der] = DERState.REQUEST_FAILURE
                            else:
                                scenario[der] = state
                    yield {**fixed_states, **scenario}

            def _compute_slack_sensitivities(self):
                """
                Compute the sensitivities of the slack (external grid injection) to perturbations
                in the DER setpoints. For each static generator and storage, we perturb the p_mw value
                upward and downward by a small epsilon and compute the corresponding change in the slack.
                """
                # Create a base network copy and compute the baseline slack injection.
                base_net = self._net.deepcopy()
                pp.runpp(base_net)
                base_ext_grid = sum(base_net.res_ext_grid["p_mw"])
                epsilon = 0.1
                sensitivities = {}

                # Process Static Generators.
                for index, row in self._net.sgen.iterrows():
                    eid = f"StaticGen-{index}"
                    sensitivities[eid] = {'up': None, 'down': None}
                    old_value = row['p_mw']

                    # Upward perturbation: increase p_mw by epsilon.
                    net_up = self._net.deepcopy()
                    net_up.sgen.at[index, 'p_mw'] = old_value + epsilon
                    pp.runpp(net_up)
                    new_ext_grid_up = sum(net_up.res_ext_grid["p_mw"])
                    sensitivities[eid]['up'] = (base_ext_grid - new_ext_grid_up) / epsilon

                    # Downward perturbation: decrease p_mw by epsilon.
                    net_down = self._net.deepcopy()
                    net_down.sgen.at[index, 'p_mw'] = old_value - epsilon
                    pp.runpp(net_down)
                    new_ext_grid_down = sum(net_down.res_ext_grid["p_mw"])
                    sensitivities[eid]['down'] = (base_ext_grid - new_ext_grid_down) / epsilon

                # Process Storages.
                for index, row in self._net.storage.iterrows():
                    eid = f"Storage-{index}"
                    sensitivities[eid] = {'up': None, 'down': None}
                    old_value = row['p_mw']

                    # Upward perturbation: increase p_mw by epsilon.
                    net_up = self._net.deepcopy()
                    net_up.storage.at[index, 'p_mw'] = old_value + epsilon
                    pp.runpp(net_up)
                    new_ext_grid_up = sum(net_up.res_ext_grid["p_mw"])
                    sensitivities[eid]['up'] = (base_ext_grid - new_ext_grid_up) / epsilon

                    # Downward perturbation: decrease p_mw by epsilon.
                    net_down = self._net.deepcopy()
                    net_down.storage.at[index, 'p_mw'] = old_value - epsilon
                    pp.runpp(net_down)
                    new_ext_grid_down = sum(net_down.res_ext_grid["p_mw"])
                    sensitivities[eid]['down'] = (base_ext_grid - new_ext_grid_down) / epsilon

                self.slack_sensitivities = sensitivities

            def cluster_failed_ders_by_distance(
                    self,
                    failed_ders: List[str],
                    feasible_range: int,
                    der_bus: Dict[str, int],
            ) -> List[List[str]]:
                """
                Cluster the failed DERs into groups according to a target size, based on
                precomputed distances between DERs.

                Args:
                    failed_ders: List of DER IDs to cluster.
                    feasible_range: Number of clusters to form.
                    der_bus: Mapping from DER ID to the bus number where it is located.

                Returns:
                    A list of clusters (each cluster is a list of DER IDs).
                """
                # 1) Map each DER to its index in the matrix
                der_idx = {der: i for i, der in enumerate(failed_ders)}
                n = len(failed_ders)

                # 2) Build the distance matrix from our cache
                dist_mat = np.full((n, n), np.inf)
                np.fill_diagonal(dist_mat, 0.0)
                for d1, i in der_idx.items():
                    for d2, j in der_idx.items():
                        if i == j:
                            continue
                        # lookup in cache, default to inf if missing
                        dist_mat[i, j] = self._der_distance.get((d1, d2), np.inf)

                # 3) Replace infinities with a large finite number for clustering
                finite_dm = np.where(np.isinf(dist_mat), 1e9, dist_mat)

                # 4) K-Medoids clustering on the precomputed matrix
                kmed = KMedoids(n_clusters=feasible_range, metric="precomputed", random_state=0)
                labels = kmed.fit_predict(finite_dm)

                # 5) Group DERs by cluster label
                clusters = {}
                for der, lab in zip(failed_ders, labels):
                    clusters.setdefault(lab, []).append(der)
                clusters_list = list(clusters.values())

                # 6) Sort clusters by custom “weight” (optional, as before)
                def cluster_weight(cluster: List[str]) -> float:
                    total = 0
                    for eid in cluster:
                        prefix, idx_str = eid.split("-", 1)
                        idx = int(idx_str)
                        if prefix == SimulatorAttributes.STATIC_GEN_ID:
                            total += 1 + idx
                        elif prefix == SimulatorAttributes.STORAGE_ID:
                            total += 2 + idx
                    return total

                clusters_list.sort(key=cluster_weight, reverse=True)
                return clusters_list

            def _precompute_der_distances(self) -> None:
                """
                Compute and cache shortest-path distances between every pair of DERs
                so we don't call top.calc_distance_to_bus repeatedly.
                """
                # Map each DER EID to its bus
                der_bus: Dict[str, int] = {}
                for eid in self._child_entities:
                    # child_entities keys are like "StaticGen-3", "Storage-5", "Load-2"
                    if eid.startswith(SimulatorAttributes.STATIC_GEN_ID):
                        idx = int(eid.split('-', 1)[1])
                        der_bus[eid] = int(self._net.sgen.at[idx, 'bus'])
                    elif eid.startswith(SimulatorAttributes.STORAGE_ID):
                        idx = int(eid.split('-', 1)[1])
                        der_bus[eid] = int(self._net.storage.at[idx, 'bus'])
                    # we skip loads here since clustering is only on failed DERs

                # For each unique bus, compute once the distance‐to‐all‐buses array
                bus_distances_cache: Dict[int, np.ndarray] = {}
                for bus in set(der_bus.values()):
                    bus_distances_cache[bus] = top.calc_distance_to_bus(self._net, bus)

                # Build a full‐mesh cache: (eid1, eid2) → distance
                self._der_distance: Dict[tuple[str, str], float] = {}
                for eid1, eid2 in itertools.combinations(der_bus.keys(), 2):
                    b1, b2 = der_bus[eid1], der_bus[eid2]
                    dist = 0.0 if b1 == b2 else bus_distances_cache[b1][b2]
                    # store both orderings for easy lookup
                    self._der_distance[(eid1, eid2)] = dist
                    self._der_distance[(eid2, eid1)] = dist

