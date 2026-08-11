"""
toy_pf.py — Stage 8 worked example: inertia on vs off.

Extends the toy_milp.py pattern (see that file for the Big-M/binary basics)
to show, at a small scale, exactly why switching off the growth/decline
inertia constraints turns the real model from a MILP into a pure LP. This is
the mechanism behind the perfect-foresight (PF) baseline in Task 2: PF is
defined as inertia off, full horizon, so before touching Run.py we confirm
here that "inertia off" really does let deployment jump freely, and
"inertia on" really does bound it, on a model small enough to check by hand.

Two technologies, five years, one demand path that jumps sharply midway
(2030-2034, demand jumps from 10 to 80 at 2032) so inertia actually binds.
AR is cheap (\\$50/tCO2) but ramp-limited by inertia; DACCS is expensive
(\\$400/tCO2) but has no prior deployment to ramp from, so it can jump on
freely regardless of the inertia setting (mirrors the "small deployment can
jump" branch of enforce_growth in functions_params.py).

Run with: python toy_pf.py
"""

import pyomo.environ as pyo

years = [2030, 2031, 2032, 2033, 2034]
demand = {2030: 10, 2031: 10, 2032: 80, 2033: 80, 2034: 80}
techs = ["AR", "DACCS"]
cost = {"AR": 50, "DACCS": 400}       # $/tCO2
cap = {"AR": 100, "DACCS": 200}       # tCO2, never binds here (the jump is inertia-limited, not capacity-limited)
max_growth_rate = 1.2                 # +20%/yr
min_decline_rate = 0.8                # -20%/yr
activation_threshold = 1.0            # "on" floor, mirrors the 1% first-year-capacity rule in functions_params.py
BIG_M = 200


def build_and_solve(inertia: bool):
    """
    Build the toy model with the growth/decline inertia constraints on or off
    and solve it. Returns a dict of {(tech, year): deployment} and the
    objective value (total cost, undiscounted).
    """
    m = pyo.ConcreteModel()
    m.x = pyo.Var(techs, years, domain=pyo.NonNegativeReals)

    m.obj = pyo.Objective(
        expr=sum(cost[i] * m.x[i, t] for i in techs for t in years),
        sense=pyo.minimize,
    )

    m.demand_con = pyo.ConstraintList()
    for t in years:
        m.demand_con.add(sum(m.x[i, t] for i in techs) >= demand[t])

    m.cap_con = pyo.ConstraintList()
    for i in techs:
        for t in years:
            m.cap_con.add(m.x[i, t] <= cap[i])

    if inertia:
        # Same Big-M activation pattern as growth_activation_lower/upper in
        # functions_params.py, simplified to one window (no previous_decision
        # carry-over needed since this toy has no rolling-horizon loop).
        m.growth_active = pyo.Var(techs, years, domain=pyo.Binary)

        m.growth_lower = pyo.ConstraintList()
        m.growth_upper = pyo.ConstraintList()
        m.enforce_growth = pyo.ConstraintList()
        m.enforce_decline = pyo.ConstraintList()

        for i in techs:
            for idx, t in enumerate(years):
                if idx == 0:
                    continue
                prev = m.x[i, years[idx - 1]]
                # growth_active[i, t] = 1 iff prev >= activation_threshold (Big-M trick):
                # active = 0 forces prev <= threshold (growth_upper), active = 1 forces
                # prev >= threshold (growth_lower), so the solver cannot pick the state
                # that contradicts last year's actual deployment.
                m.growth_lower.add(prev - activation_threshold >= -BIG_M * (1 - m.growth_active[i, t]))
                m.growth_upper.add(prev - activation_threshold <= BIG_M * m.growth_active[i, t])
                # If active: bounded by the growth rate off last year's value.
                # If not active (last year was ~0): free to jump up to the tech's cap.
                m.enforce_growth.add(
                    m.x[i, t] <= max_growth_rate * prev * m.growth_active[i, t]
                    + cap[i] * (1 - m.growth_active[i, t])
                )
                # If active: cannot fall faster than the decline rate.
                # If not active: no floor (already ~0, nothing to decline from).
                m.enforce_decline.add(
                    m.x[i, t] >= min_decline_rate * prev * m.growth_active[i, t]
                )

    solver = pyo.SolverFactory("gurobi", solver_io="python")
    solver.solve(m)

    deployment = {(i, t): pyo.value(m.x[i, t]) for i in techs for t in years}
    return deployment, pyo.value(m.obj)


if __name__ == "__main__":
    results = {}
    for inertia in (False, True):
        deployment, total_cost = build_and_solve(inertia)
        results[inertia] = (deployment, total_cost)
        label = "LP  (inertia OFF)" if not inertia else "MILP (inertia ON)"
        print(f"\n=== {label} ===")
        for t in years:
            row = "  ".join(f"{i}={deployment[i, t]:5.1f}" for i in techs)
            print(f"  {t}: demand={demand[t]:>3}  {row}")
        print(f"  Total cost: ${total_cost:,.0f}")

    lp_deployment, lp_cost = results[False]
    milp_deployment, milp_cost = results[True]

    print("\n=== Comparison ===")
    print(f"  LP (inertia off) total cost:   ${lp_cost:,.0f}")
    print(f"  MILP (inertia on) total cost:  ${milp_cost:,.0f}")
    assert milp_cost >= lp_cost - 1e-6, "inertia should never make the problem cheaper (fewer feasible options)"
    jump_year = 2032
    print(f"\n  At {jump_year}, demand jumps from {demand[2031]} to {demand[jump_year]}.")
    print(f"  LP:   AR jumps straight to {lp_deployment['AR', jump_year]:.1f} (cheap, ${cost['AR']}/tCO2).")
    print(f"  MILP: AR is capped by the {int((max_growth_rate - 1) * 100)}% growth rate off last year's "
          f"{milp_deployment['AR', years[years.index(jump_year) - 1]]:.1f}, so it can only reach "
          f"{milp_deployment['AR', jump_year]:.1f}; the rest ({milp_deployment['DACCS', jump_year]:.1f}) "
          f"must come from expensive DACCS (${cost['DACCS']}/tCO2), which has no prior deployment to ramp "
          "from and so can jump on freely.")
    print("\n  Confirmed: with inertia off the problem is a pure LP and AR can jump freely to meet the demand")
    print("  spike at the cheapest technology. With inertia on, the same spike forces reliance on the more")
    print("  expensive technology because AR cannot ramp fast enough. This is exactly the cost-of-inflexibility")
    print("  story the workshop is about, at toy scale.")
