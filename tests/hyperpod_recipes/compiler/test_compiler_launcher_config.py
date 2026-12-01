from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Event

from hyperpod_recipes.compiler import compile_recipe_target
from hyperpod_recipes.compiler.launcher_config import canonical_launcher_config_dir
from hyperpod_recipes.recipe import RECIPES_DIR
from launcher.recipe_templatization.base_recipe_template_processor import (
    BaseRecipeTemplateProcessor,
)
from utils import recipe_utils


def test_compiler_launcher_root_maps_recipes_group_to_canonical_source():
    original = recipe_utils.RECIPES_COLLECTION_DIR

    with canonical_launcher_config_dir() as root:
        assert recipe_utils.RECIPES_COLLECTION_DIR == original
        assert (root / "config.yaml").is_file()
        assert "recipes_collection" not in (root / "config.yaml").read_text(encoding="utf-8")
        assert (root / "cluster" / "sm_jobs.yaml").is_file()
        resolved_recipes = (root / "recipes").resolve()
        assert resolved_recipes == Path(RECIPES_DIR).resolve()
        loaded = recipe_utils.load_recipe_with_hydra(
            "fine-tuning/qwen/verl-grpo-rlvr-qwen-3-8b-lora",
            recipes_collection_dir=root,
        )
        assert loaded.run.model_type == "verl"

    assert recipe_utils.RECIPES_COLLECTION_DIR == original


def test_compiler_launcher_context_does_not_leak_to_concurrent_readers():
    original = recipe_utils.RECIPES_COLLECTION_DIR
    entered = Event()
    release = Event()

    def load_from_isolated_root():
        with canonical_launcher_config_dir() as root:
            loaded = recipe_utils.load_recipe_with_hydra(
                "fine-tuning/qwen/verl-grpo-rlvr-qwen-3-8b-lora",
                recipes_collection_dir=root,
            )
            entered.set()
            assert release.wait(timeout=5)
            return loaded.run.model_type

    with ThreadPoolExecutor(max_workers=1) as pool:
        isolated = pool.submit(load_from_isolated_root)
        assert entered.wait(timeout=5)
        try:
            assert recipe_utils.RECIPES_COLLECTION_DIR == original
        finally:
            release.set()
        assert isolated.result(timeout=5) == "verl"


def test_shared_template_path_resolution(tmp_path, monkeypatch):
    module_dir = tmp_path / "module"
    module_dir.mkdir()
    module_fallback = module_dir / "template.json"
    module_fallback.write_text("module", encoding="utf-8")

    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    assert BaseRecipeTemplateProcessor._resolve_template_path("nested/template.json", module_dir) == (
        module_dir / "template.json"
    )

    cwd_template = cwd / "template.json"
    cwd_template.write_text("cwd", encoding="utf-8")
    assert BaseRecipeTemplateProcessor._resolve_template_path("template.json", module_dir) == cwd_template
    assert BaseRecipeTemplateProcessor._resolve_template_path(str(module_fallback), module_dir) == module_fallback


def test_smtj_launcher_processor_uses_the_explicit_compiler_root(tmp_path, monkeypatch):
    monkeypatch.setattr(recipe_utils, "RECIPES_COLLECTION_DIR", tmp_path / "missing-source-root")

    compiled = compile_recipe_target(
        {
            "recipe_id": "fine-tuning/qwen-0_7_0/verl-sft-qwen-3-dot-5-4b-lora",
            "target_kind": "smtj_serverful",
            "region": "us-west-2",
            "source_revision": "test-revision",
            "options": {"image_stage": "gamma"},
        }
    )

    assert compiled.target.kind.value == "smtj_serverful"
