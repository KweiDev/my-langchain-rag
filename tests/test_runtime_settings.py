from pathlib import Path

import pytest

from config.settings import RUNTIME_PROFILE, load_runtime_settings


@pytest.fixture
def env_file(tmp_path):
    template = Path(__file__).resolve().parents[1] / ".env.example"
    path = tmp_path / ".env"
    path.write_text(template.read_text(encoding="utf-8") +
                    "\nOPENAI_BASE_URL=http://local-llm.invalid/v1\nOPENAI_API_KEY=fixture-key\n"
                    "GENERATION_MODEL=fixture-model\n", encoding="utf-8")
    return path


def test_runtime_template_selects_the_same_profile_for_api_and_isolated_test(env_file):
    api = load_runtime_settings(env_file)
    isolated = load_runtime_settings(env_file, chroma_host=None, chroma_persist_dir="isolated")

    for settings in (api, isolated):
        assert settings.model_dump(include=set(RUNTIME_PROFILE)) == RUNTIME_PROFILE
        assert settings.generation_model == "fixture-model"
        assert settings.generation_base_url == "http://local-llm.invalid/v1"
    assert isolated.chroma_persist_dir == "isolated"


def test_runtime_rejects_legacy_overrides_without_echoing_credentials(env_file):
    with env_file.open("a", encoding="utf-8") as stream:
        stream.write("RETRIEVAL_TIE_BREAKER=id\n")

    with pytest.raises(ValueError) as error:
        load_runtime_settings(env_file)

    message = str(error.value)
    assert "RETRIEVAL_TIE_BREAKER" in message
    assert "fixture-key" not in message
