"""L7: risk-based maintenance decision engine."""
ACTIONS = ["MONITOR", "INSPECT", "PREVENTIVE MAINTENANCE", "IMMEDIATE ACTION"]
R1, R2, R3 = 0.5, 1.5, 3.0
MIN_SAFE_RUL = 30


def risk(p_fail, severity, detectability):
    return p_fail * severity * (1 - detectability)


def decide(r, rul5=None):
    if rul5 is not None and rul5 < MIN_SAFE_RUL:
        return ACTIONS[3]
    if r < R1: return ACTIONS[0]
    if r < R2: return ACTIONS[1]
    if r < R3: return ACTIONS[2]
    return ACTIONS[3]


def platform_action(actions):
    return max(actions, key=ACTIONS.index)
