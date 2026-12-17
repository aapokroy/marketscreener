"""Local replay through the actual runtime, including persistence and duplicate protection."""

import json
from unittest.mock import patch

from prepare import ROOT, save
from stack.db import connect, migrate
from stack.runtime import Runtime


def smoke() -> None:
    db = connect('sqlite:///:memory:')
    migrate(db)
    rt = Runtime(db, 'minimal')
    body = json.loads((ROOT / 'experiment/delivery/mock/request.json').read_text())
    t = body['generatedAt']
    with patch('stack.storage.utc_ms', return_value=t):
        rows = rt.receive(body, t)
        assert [r['status'] for r in rows] == ['OK', 'SKIP', 'ERROR']
        assert rt.receive(body, t)[0]['reason'] == 'duplicate'
    assert len(rows[0]['event_probabilities']) == 3 and len(rows[0]['state_probabilities']) == 3
    if (ROOT / '.training').exists():
        save(ROOT / 'inference.json', rows)
    print('OK', rows[0]['model_version'], rows[0]['predicted_turn_state'])
    db.dispose()


if __name__ == '__main__':
    smoke()
