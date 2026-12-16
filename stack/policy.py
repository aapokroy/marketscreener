"""Conservative experimental display policy, separate from both model predictions."""

DECISION_POLICY = 'same-turn-v1'


def displayed_decision(event: str | None, raw: str | None) -> str | None:
    if (event, raw) in (('TURN_UP', 'BUY'), ('TURN_DOWN', 'SELL')):
        return raw
    return None
