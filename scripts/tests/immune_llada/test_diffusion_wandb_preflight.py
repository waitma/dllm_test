"""Check ABI/provenance failures before W&B can create a training run.

Activate pllm; python -B -m pytest THIS_FILE -q. Set
DIFFUSION_WANDB_PREFLIGHT_PLAN=/absolute/frozen/plan.json to also run the real
SDK and offline Settings check in an isolated subprocess with sockets blocked.
"""
from hashlib import sha256
from importlib.machinery import EXTENSION_SUFFIXES, ModuleSpec
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import pytest

from scripts.research.diffusion_wandb_preflight import _checked_namespace, verify_wandb_runtime


def fixture_plan(tmp_path):
    vendor = tmp_path / "vendor"
    paths = [vendor / name / "__init__.py" for name in ("wandb", "pydantic", "pydantic_core")]
    paths.append(vendor / "pydantic_core" / ("_pydantic_core" + EXTENSION_SUFFIXES[0]))
    for path in paths:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture only; never import")
    return dict(wandb_vendor=str(vendor), vendor_files={str(path): sha256(path.read_bytes()).hexdigest()
                                                     for path in paths})


def test_foreign_python_abi_fails_before_wandb_import(tmp_path, monkeypatch):
    plan = fixture_plan(tmp_path)
    native = Path(plan["wandb_vendor"]) / "pydantic_core" / ("_pydantic_core" + EXTENSION_SUFFIXES[0])
    native.rename(native.with_name("_pydantic_core.cpython-399-x86_64-linux-gnu.so"))
    monkeypatch.setattr("scripts.research.diffusion_wandb_preflight.importlib.import_module",
                        lambda name: pytest.fail("ABI check must run before imports"))
    with pytest.raises(RuntimeError, match="Python ABI mismatch.*cpython-399"):
        verify_wandb_runtime(plan)


def test_unbound_native_extension_fails_before_import(tmp_path):
    plan = fixture_plan(tmp_path)
    key = next(path for path in plan["vendor_files"] if path.endswith(EXTENSION_SUFFIXES[0]))
    del plan["vendor_files"][key]
    with pytest.raises(ValueError, match="absent from vendor_files"):
        verify_wandb_runtime(plan)


def test_tampered_native_extension_is_rejected(tmp_path):
    plan = fixture_plan(tmp_path)
    native = next(Path(path) for path in plan["vendor_files"] if path.endswith(EXTENSION_SUFFIXES[0]))
    native.write_bytes(b"changed")
    with pytest.raises(ValueError, match="hash changed"):
        verify_wandb_runtime(plan)


def test_cached_wandb_from_other_environment_is_rejected(tmp_path, monkeypatch):
    plan = fixture_plan(tmp_path)
    module = ModuleType("wandb")
    module.__file__ = str(tmp_path / "another_environment/wandb/__init__.py")
    monkeypatch.setitem(sys.modules, "wandb", module)
    with pytest.raises(ValueError, match="outside the bound vendor"):
        verify_wandb_runtime(plan)


def test_vendor_symlink_cannot_escape_bound_directory(tmp_path):
    plan = fixture_plan(tmp_path)
    entry = Path(plan["wandb_vendor"]) / "wandb/__init__.py"
    outside = tmp_path / "outside.py"
    outside.write_bytes(entry.read_bytes())
    entry.unlink()
    entry.symlink_to(outside)
    with pytest.raises(ValueError, match="outside the bound vendor"):
        verify_wandb_runtime(plan)


def test_missing_vendor_fails_explicitly():
    with pytest.raises(ValueError, match="absolute plan.wandb_vendor"):
        verify_wandb_runtime({})


@pytest.mark.parametrize("location", ["outside", "vendor/unbound"])
def test_namespace_cannot_introduce_an_unbound_search_path(tmp_path, location):
    plan = fixture_plan(tmp_path)
    module = ModuleType("wandb.proto.v7")
    module.__spec__ = ModuleSpec(module.__name__, loader=None, is_package=True)
    module.__spec__.submodule_search_locations = [str(tmp_path / location)]
    with pytest.raises(ValueError, match="outside the bound vendor|absent from vendor_files"):
        _checked_namespace(module, Path(plan["wandb_vendor"]), plan["vendor_files"])


def test_real_offline_settings_and_compiled_core_without_network():
    path = os.environ.get("DIFFUSION_WANDB_PREFLIGHT_PLAN")
    if not path:
        pytest.skip("Set DIFFUSION_WANDB_PREFLIGHT_PLAN to a frozen compatible vendor fixture")
    root = Path(__file__).resolve().parents[3]
    code = """
import json, socket, sys
from pathlib import Path
def no_network(*args, **kwargs):
    raise AssertionError('W&B preflight attempted network access')
socket.socket.connect = no_network
socket.create_connection = no_network
sys.path.insert(0, sys.argv[1])
from scripts.research.diffusion_wandb_preflight import verify_wandb_runtime
plan = json.loads(Path(sys.argv[2]).read_text())
sys.path.insert(0, plan['wandb_vendor'])
receipt = verify_wandb_runtime(plan)
assert sys.modules['wandb'].run is None
print(json.dumps(receipt))
"""
    result = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(root), path],
                            text=True, capture_output=True, timeout=60)
    assert result.returncode == 0, result.stderr
    receipt = json.loads(result.stdout)
    assert receipt["status"] == "passed"
    assert receipt["settings_mode"] == "offline"
    assert receipt["run_created"] is False
    assert receipt["checked_modules"] > 3
    assert receipt["abi"]["cache_tag"] == sys.implementation.cache_tag
