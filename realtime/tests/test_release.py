import hashlib
import sys
from types import SimpleNamespace
from unittest.mock import patch

from realtime.release import source_release


def test_health_inventory_refreshes_after_lazy_provider_import(tmp_path):
    path = tmp_path / "provider.py"
    path.write_bytes(b"# candidate provider\n")
    with patch.dict(sys.modules, {"gpt_live_trial.agent": None}):
        before = source_release()
        assert "gpt_live_trial.agent" in before["not_loaded"]
        sys.modules["gpt_live_trial.agent"] = SimpleNamespace(__file__=str(path))
        after = source_release()
        assert (
            after["modules"]["gpt_live_trial.agent"]
            == hashlib.sha256(path.read_bytes()).hexdigest()
        )
        assert "gpt_live_trial.agent" not in after["not_loaded"]
        assert before["loaded_source_sha256"] != after["loaded_source_sha256"]
        assert str(tmp_path) not in repr(after)
