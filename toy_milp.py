"""
toy_milp.py — Stage 0.5 worked example

Two CDR technologies, one year, one demand target.
Part 1: pure LP (continuous variables only).
Part 2: add one binary to make it a MILP.

Run with: python toy_milp.py
"""

import pyomo.environ as pyo

solver = pyo.SolverFactory("gurobi", solver_io="python")

# ---------------------------------------------------------------------------
# Part 1: LP — two technologies, one year
# ---------------------------------------------------------------------------
# The planner chooses how much of each technology to deploy (the dials).
# Goal: meet a removal target at least cost, within capacity limits.

m = pyo.ConcreteModel()

# Decision variables: MtCO2 deployed of each technology (continuous, non-negative)
m.x_ar    = pyo.Var(domain=pyo.NonNegativeReals)   # Afforestation / Reforestation
m.x_daccs = pyo.Var(domain=pyo.NonNegativeReals)   # Direct Air Carbon Capture & Storage

# Parameters (simplified, illustrative values)
cost_ar    = 50    # $/tCO2 — cheap but limited
cost_daccs = 400   # $/tCO2 — expensive but high ceiling
demand     = 100   # tCO2 removal target
cap_ar     = 80    # tCO2 capacity limit for AR
cap_daccs  = 200   # tCO2 capacity limit for DACCS

# Objective: minimize total cost (this is Eq. 7 in spirit, without discounting)
m.obj = pyo.Objective(
    expr=cost_ar * m.x_ar + cost_daccs * m.x_daccs,
    sense=pyo.minimize
)

# Constraint 1: meet the removal demand (Eq. 8 in the real model)
m.demand_con = pyo.Constraint(expr=m.x_ar + m.x_daccs >= demand)

# Constraint 2: capacity limits per technology (Eq. 10 in the real model)
m.cap_ar_con    = pyo.Constraint(expr=m.x_ar    <= cap_ar)
m.cap_daccs_con = pyo.Constraint(expr=m.x_daccs <= cap_daccs)

solver.solve(m)

print("=== Part 1: LP solution ===")
print(f"  AR deployed:    {pyo.value(m.x_ar):.1f} tCO2  (cost: ${cost_ar}/tCO2)")
print(f"  DACCS deployed: {pyo.value(m.x_daccs):.1f} tCO2  (cost: ${cost_daccs}/tCO2)")
print(f"  Total cost:     ${pyo.value(m.obj):,.0f}")
print(f"  Demand met:     {pyo.value(m.x_ar + m.x_daccs):.1f} tCO2 (target: {demand})")


# ---------------------------------------------------------------------------
# Part 2: MILP — add one binary variable
# ---------------------------------------------------------------------------
# New question: DACCS requires a one-time setup before any deployment.
# We add a binary z_daccs: 1 if DACCS is "switched on", 0 if not.
# If z_daccs = 0, the capacity constraint forces x_daccs = 0 (cannot deploy).
# If z_daccs = 1, the setup cost is paid and DACCS can deploy up to its cap.
#
# This is the same pattern as growth_active / is_deployed in functions_params.py:
# a yes/no switch that gates whether a technology can be used at all.

m2 = pyo.ConcreteModel()

m2.x_ar    = pyo.Var(domain=pyo.NonNegativeReals)
m2.x_daccs = pyo.Var(domain=pyo.NonNegativeReals)
m2.z_daccs = pyo.Var(domain=pyo.Binary)   # <-- the new binary: 1 = DACCS switched on

setup_cost_daccs = 3500   # $/tCO2 equivalent — fixed cost to establish DACCS

# Objective: variable costs + fixed setup cost if DACCS is switched on
m2.obj = pyo.Objective(
    expr=cost_ar * m2.x_ar + cost_daccs * m2.x_daccs + setup_cost_daccs * m2.z_daccs,
    sense=pyo.minimize
)

m2.demand_con    = pyo.Constraint(expr=m2.x_ar + m2.x_daccs >= demand)
m2.cap_ar_con    = pyo.Constraint(expr=m2.x_ar    <= cap_ar)

# Big-M constraint: DACCS deployment is only allowed if z_daccs = 1.
# cap_daccs acts as the "Big-M" — a number large enough to never bind when z = 1.
m2.cap_daccs_con = pyo.Constraint(expr=m2.x_daccs <= cap_daccs * m2.z_daccs)

solver.solve(m2)

print("\n=== Part 2: MILP solution (with binary) ===")
print(f"  DACCS switched on (z): {int(pyo.value(m2.z_daccs))}")
print(f"  AR deployed:           {pyo.value(m2.x_ar):.1f} tCO2")
print(f"  DACCS deployed:        {pyo.value(m2.x_daccs):.1f} tCO2")
print(f"  Total cost:            ${pyo.value(m2.obj):,.0f}")
print()
print("  Compare Part 1 vs Part 2:")
print(f"  LP total cost:   ${pyo.value(m.obj):,.0f}")
print(f"  MILP total cost: ${pyo.value(m2.obj):,.0f}")
print(f"  Extra cost from binary (setup cost paid or DACCS avoided): "
      f"${pyo.value(m2.obj) - pyo.value(m.obj):,.0f}")
