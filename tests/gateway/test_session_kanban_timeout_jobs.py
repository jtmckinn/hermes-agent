"""A stopped run's background jobs, through a real dispatcher, gateway and worker (t_07481a1f)."""
import pytest

from tests.gateway.fixtures.kanban_lifecycle import assert_real_dispatcher_lifecycle


@pytest.mark.platforms("linux")
@pytest.mark.live_system_guard_bypass
def test_real_dispatcher_lifecycle_timeout_jobs(tmp_path):
    assert_real_dispatcher_lifecycle(tmp_path, 'timeout_jobs')
