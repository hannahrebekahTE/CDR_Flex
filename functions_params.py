"""
functions_params.py — the Params container plus every objective and
constraint rule (the math), consumed by Run.py to build each window's
Pyomo model. See Methods_FBR.docx for the equations these implement.
"""

import pyomo.environ as pyo

def get_param(df, base_name, years, technologies, tech_specific=False, default=0):
    """
    Pull one parameter's values out of the wide DataFrame produced by
    clean_data.py and into the dict shape Pyomo expects.

    If tech_specific, looks up columns like "{base_name}_{tech}" and
    returns a dict keyed by (technology, year); a missing column is
    silently skipped (no entry added), which means later lookups against
    params.limits/.cost/.subsidy for that (tech, year) must use .get()
    with a default rather than [] indexing.

    If not tech_specific, looks up a single column named base_name and
    returns a dict keyed by year, falling back to `default` for every
    year if the column is absent (e.g. CDR_Demand, Storage_Capacity).
    """
    param_dict = {}
    if tech_specific:
        for tech in technologies:
            col_name = f"{base_name}_{tech}"
            if col_name in df.columns:
                for year in years:
                    param_dict[(tech, year)] = df.loc[df["Year"] == year, col_name].values[0]
            else:
                pass
    else:
        col_name = base_name
        if col_name in df.columns:
            param_dict = {year: df.loc[df["Year"] == year, col_name].values[0] for year in years}
        else:
            param_dict = {year: default for year in years}
    return param_dict

class Params:
    """
    Bundles one planning window's worth of data (costs, limits, demand,
    storage, and the run's scalar settings like discount_rate) plus
    previous_decision, the carry-over from prior windows that lets
    growth/decline constraints see across window boundaries. A fresh
    Params is built for every window in Run.py's rolling-horizon loop.
    """
    def __init__(self, *,
                 dataframe, 
                 years, 
                 foresight, 
                 decision_period,
                 discount_rate, 
                 max_growth_rate,
                 min_decline_rate,
                 penalty_cdr,
                 penalty_storage,
                 technologies,
                 storage_based_technologies,
                 previous_decision = None):
        df = dataframe
        self.cost = get_param(df, "Cost", years, technologies, tech_specific=True)
        self.subsidy = get_param(df, "Subsidy", years, technologies, tech_specific=True)
        self.cdr_demand = get_param(df, "CDR_Demand", years, technologies)
        self.limits = get_param(df, "Limit", years, technologies, tech_specific=True)
        self.storage_capacity = get_param(df, "Storage_Capacity", years, technologies)      
        self.years = years       
        self.foresight = foresight
        self.decision_period=decision_period
        self.discount_rate = discount_rate
        self.max_growth_rate = max_growth_rate
        self.min_decline_rate = min_decline_rate
        self.penalty_cdr = penalty_cdr
        self.penalty_storage = penalty_storage
        self.technologies = technologies
        self.storage_based_technologies = storage_based_technologies
        if previous_decision is None:
            previous_decision = {}
        self.previous_decision = previous_decision

def make_functions(params: Params):
    def excess_storage_constraint(model, t):
        """excess_storage[t] must absorb any storage-based deployment (DACCS, BECCS)
        beyond that year's storage capacity, so it can be penalized in total_cost."""
        return (model.excess_storage[t] >=
                sum(model.x[i, t] for i in
                    params.storage_based_technologies if i in model.I)
                - params.storage_capacity[t])

    def total_cost(model):
        """Objective: net deployment cost (cost minus subsidy, floored at 0) discounted
        to the window's first year, plus undiscounted demand/storage penalties.

        Note: base_year is min(model.T), the first year of the *current* window, not
        a fixed year like 2030. Each window therefore discounts to its own present, so
        summing Total Cost across windows from different start years mixes present-value
        bases (see CDR_Flex_Audit_2026-07-01.md finding #2). analyze.py re-discounts
        everything to a common 2030 base before computing gamma."""
        base_year = min(model.T)
        discounted_costs = sum(
            sum(
                (max(params.cost.get((i, t), 0) - params.subsidy.get((i, t), 0), 0) * model.x[i, t])
                for i in model.I
            ) / ((1 + params.discount_rate) ** (t - base_year))
            for t in model.T
        )
        undiscounted_penalties = sum(
            params.penalty_storage * model.excess_storage[t] + params.penalty_cdr * model.unmet_cdr[t]
            for t in model.T
        )
        return discounted_costs + undiscounted_penalties

    def cdr_demand_constraint(model, t):
        """Total deployment across technologies plus unmet_cdr (the slack the
        objective penalizes) must cover that year's exogenous CDR demand."""
        return sum(model.x[i, t] for i in model.I) + model.unmet_cdr[t] >= params.cdr_demand[t]

    def tech_limit_constraint(model, i, t):
        # params.limits is populated per (tech, year) by get_param(); the 1e12 default
        # here means a technology whose Limit column failed the substring match in
        # clean_data.py silently becomes unconstrained rather than crashing. Contrast
        # with growth_activation_lower/upper below, whose BIG_M lookup has no default
        # and raises instead (see Task 5 guard).
        return model.x[i, t] <= params.limits.get((i, t), 1e12)

    def get_prev_value(model, i, t):
        """Previous window: Return numeric prev_value (float)
        Same window: Return pyomo Var model.x"""
        prev_year = t - 1
        if t == min(model.T) and t != min(params.years):
            # numeric previous value from earlier solved window
            return params.previous_decision[i].get(prev_year, 0)
        else:
            # py variable from the current window
            return model.x[i, prev_year]
    
    def get_big_m(i):
        """
        Look up the technology's final-year limit for use as BIG_M in the growth
        activation constraints below. params.limits.get() with no default returns
        None if a Limit_{tech} column failed the substring match in
        clean_data.select_scenario (CLAUDE.md discrepancy #7); a None BIG_M would
        make the constraint expression raise an opaque TypeError deep inside Pyomo.
        Raise here instead, naming the technology and year so the real cause (a
        missing or misnamed input column) is obvious. Does not change the math:
        the returned value is exactly what params.limits.get(...) would have
        returned had the key existed.
        """
        big_m = params.limits.get((i, max(params.years)))
        if big_m is None:
            raise ValueError(
                f"No Limit value found for technology '{i}' in year {max(params.years)}; "
                "cannot compute BIG_M for the growth activation constraints. Check that "
                f"Input_final.xlsx's Limit sheet has a column matching '{i}' and the "
                "current scenario's level."
            )
        return big_m

    # --- Technology inertia (growth/decline caps) ---------------------------------
    # The next four functions implement the "cannot scale up or retire overnight"
    # constraint using the Big-M method: growth_active[i, t] is a binary that the
    # solver is forced to set to 1 if last year's deployment was above a small
    # threshold (1% of first-year capacity) and 0 if it was below. Once that binary
    # is pinned, enforce_growth/enforce_decline switch between "follow the growth
    # rate" and "free to jump" behavior for the current year. BIG_M is deliberately
    # set to the technology's final-year limit, a value deployment can never
    # exceed, so it is large enough to make the inactive side of each constraint
    # non-binding without being arbitrarily large.
    def growth_activation_lower(model, i, t):
        """Ensure growth constraints activate only when deployment is significant."""
        if t == min(params.years):  
            return pyo.Constraint.Skip  # Skip for the first year

        prev_value = get_prev_value(model, i, t)
    
        max_limit_first_year = params.limits.get((i, min(params.years)), 1)
        threshold = .01 * max_limit_first_year
        BIG_M = get_big_m(i)

        # if growth active = 1 then prev value >= threshold (big deploy)
        # if growth active = 0 then prev value >= -M (no lower bound) Always satisfied, can jump (small deployment)
        return prev_value - threshold >= -BIG_M * (1 - model.growth_active[i, t])

    
    def growth_activation_upper(model, i, t):
        """Ensure technology deployment respects the growth limit."""
        if t == min(params.years):  # Skip first year of simulation
            return pyo.Constraint.Skip
    
        prev_value = get_prev_value(model, i, t)
    
        max_limit_first_year = params.limits.get((i, min(params.years)), 1)
        threshold = .01 * max_limit_first_year
        BIG_M = get_big_m(i)
        epsilon = 1e-9  # strict-inequality nudge: without it, prev_value exactly at
        # threshold satisfies growth_active = 0 as well as 1, leaving the binary free
        # to take either value and making the activation ambiguous at that boundary.

        # if growth active = 1 then prev value <= threshold + M Always satisfied (can be big deployment)
        # if growth active = 0 then prev value <= threshold (must be small)
        return prev_value - (threshold - epsilon) <= BIG_M * model.growth_active[i, t]
    
    def enforce_growth(model, i, t):
        """Ensure growth constraints apply across planning horizons."""
        if t == min(params.years):  # Skip first year of full simulation
            return pyo.Constraint.Skip
    
        prev_value = get_prev_value(model, i, t)
    
        max_limit_first_year = params.limits.get((i, min(params.years)), 1)
        threshold = 0.01 * max_limit_first_year
    
        if isinstance(prev_value, (int, float)):
            # For numeric values (prev window)
            if prev_value < threshold:
                return model.x[i, t] <= max_limit_first_year #if deployment is small it can jump
            else:
                return model.x[i, t] <= params.max_growth_rate * prev_value #if it's big it follows growth rate
        else:
            # The growth_active binary will control whether it's enforced
            # growth active = 1 then we use growth rate 
            # growth active = 0 then we use limits (small deployment)
            return model.x[i, t] <= (params.max_growth_rate * prev_value * model.growth_active[i, t] + 
                                          max_limit_first_year * (1 - model.growth_active[i, t]))

    def enforce_decline(model, i, t):
        """Allow phase-out to zero if previous year was 'tiny' (below threshold).
        Enforce decline rate when previous year was 'active' (above threshold)."""
        if t == min(params.years):  # Skip first year of full simulation
            return pyo.Constraint.Skip
    
        prev_value = get_prev_value(model, i, t)

        max_limit_first_year = params.limits.get((i, min(params.years)), 1)
        threshold = 0.01 * max_limit_first_year
    
        if isinstance(prev_value, (int, float)):
            if prev_value <= threshold:
                # previous year was "tiny" -> allow x to be 0 (no decline constraint)
                return pyo.Constraint.Skip
            else:
                return model.x[i, t] >= params.min_decline_rate * prev_value
        else:
            # prev_value is a pyomo Var: use growth_active (which signals prev_value >= threshold)
            # growth_active == 1 -> enforce decline; 
            # growth_active == 0 -> allow to go to 0
            return model.x[i, t] >= params.min_decline_rate * prev_value * model.growth_active[i, t]    

    # --- Second Big-M pair: is_deployed -------------------------------------------
    # is_deployed is a separate binary from growth_active, linked to it only through
    # deploy_growth below (growth_active this year mirrors is_deployed last year).
    # min_deploy_lower/upper together force x[i, t] to be either 0 or at least the
    # same 1% threshold used above, so the model cannot leave a technology "on" at a
    # negligible, meaningless deployment level.
    def min_deploy_lower(model, i, t):
        """If deployed, x must be at least % of first-year capacity."""
        max_limit_first_year = params.limits.get((i, min(params.years)), 1)
        min_threshold = 0.01 * max_limit_first_year #<----------------------Change floor if needed
        return model.x[i, t] >= min_threshold * model.is_deployed[i, t]

    def min_deploy_upper(model, i, t):
        """Link is_deployed binary to actual deployment via Big-M."""
        BIG_M = params.limits.get((i, max(params.years)), 1e12)
        return model.x[i, t] <= BIG_M * model.is_deployed[i, t] 

    def deploy_growth(model, i, t):
        """is_deployed must be on if growth_active is on."""
        if t == min(model.T):  # skip first year
            return pyo.Constraint.Skip
        return model.growth_active[i, t] == model.is_deployed[i, t-1]  

    func_dict = {
        "excess_storage_constraint": excess_storage_constraint,
        "total_cost": total_cost,
        "cdr_demand_constraint": cdr_demand_constraint,
        "tech_limit_constraint": tech_limit_constraint,   
        "growth_activation_upper": growth_activation_upper,  
        "growth_activation_lower":growth_activation_lower,
        "enforce_growth": enforce_growth,  
        "enforce_decline":enforce_decline,
        "min_deploy_lower": min_deploy_lower,
        "min_deploy_upper": min_deploy_upper,
        "deploy_growth": deploy_growth,
        }
    return func_dict