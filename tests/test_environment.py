"""Environment recording for run_config.json."""
from src.utils.environment import KEY_PACKAGES, environment_info


def test_environment_info_has_versions_and_code_version():
    info = environment_info()
    assert info["python"].count(".") == 2 and isinstance(info["wsl"], bool)
    assert "torch" in info["packages"] and set(info["packages"]) <= set(KEY_PACKAGES)
    assert info["code_commit"] is None or len(info["code_commit"]) == 40
