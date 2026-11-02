from core.config import Settings


def test_yaml_values_loaded():
    s = Settings()
    assert s.embedding.model_name == "hf-hub:Marqo/marqo-fashionSigLIP"
    assert s.qdrant.collection == "products"
    assert {"category", "color", "brand", "price"} <= s.search.filter_fields.keys()


def test_env_overrides_yaml(monkeypatch):
    monkeypatch.setenv("CS_DEVICE", "cuda")
    monkeypatch.setenv("CS_QDRANT__URL", "http://qdrant:6333")
    monkeypatch.setenv("CS_EMBEDDING__MODEL_NAME", "hf-hub:Marqo/marqo-fashionCLIP")
    s = Settings()
    assert s.device == "cuda"
    assert s.qdrant.url == "http://qdrant:6333"
    assert s.embedding.model_name == "hf-hub:Marqo/marqo-fashionCLIP"
    # untouched nested values still come from YAML
    assert s.qdrant.collection == "products"


def test_alternative_config_file(monkeypatch, tmp_path):
    cfg = tmp_path / "alt.yaml"
    cfg.write_text("search:\n  default_k: 3\n", encoding="utf-8")
    monkeypatch.setenv("CS_CONFIG_FILE", str(cfg))
    assert Settings().search.default_k == 3
