"""Rate-limit lifecycle: independent file isolation and unchanged assertions/budget."""
from tests.gateway.fixtures.kanban_lifecycle import assert_real_dispatcher_lifecycle


def test_real_dispatcher_lifecycle_rate_limit(tmp_path):
    assert_real_dispatcher_lifecycle(tmp_path, 'rate_limit')
