"""Check the bound W&B SDK offline before allocating distributed training state.

Activate pllm; import verify_wandb_runtime from this module and pass the frozen
plan after prepending plan['wandb_vendor'] to sys.path. No login, API request,
run creation, credential-file access or filesystem output occurs here.
"""
from hashlib import sha256
import importlib
from importlib.machinery import EXTENSION_SUFFIXES
from pathlib import Path
import platform
import sys


PACKAGES = ("wandb", "pydantic", "pydantic_core")


def _checked_file(path, vendor, hashes):
    path = Path(path)
    if not path.is_absolute() or not path.resolve().is_relative_to(vendor):
        raise ValueError(f"W&B dependency resolved outside the bound vendor: {path}")
    expected = hashes.get(str(path))
    if expected is None:
        raise ValueError(f"W&B dependency is absent from vendor_files: {path}")
    digest = sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise ValueError(f"W&B dependency hash changed: {path}")
    return str(path)


def _compatible_core(vendor):
    directory = vendor / "pydantic_core"
    for suffix in EXTENSION_SUFFIXES:
        candidate = directory / ("_pydantic_core" + suffix)
        if candidate.is_file():
            return candidate
    found = ", ".join(sorted(p.name for p in directory.glob("_pydantic_core*.so"))) or "none"
    raise RuntimeError(
        f"W&B Python ABI mismatch: Python {platform.python_version()} "
        f"({sys.implementation.cache_tag}) requires a compatible pydantic_core extension; "
        f"found {found} in {directory}. Rebuild the isolated W&B vendor with this "
        "Python interpreter; a wheel compiled for another Python version cannot load."
    )


def _checked_module(module, vendor, hashes):
    path = getattr(module, "__file__", None)
    if not path:
        raise ValueError(f"W&B dependency has no concrete module file: {module.__name__}")
    return _checked_file(path, vendor, hashes)


def _checked_namespace(module, vendor, hashes):
    spec = getattr(module, "__spec__", None)
    locations = getattr(spec, "submodule_search_locations", None)
    if getattr(spec, "origin", None) is not None or not locations:
        raise ValueError(f"W&B dependency has no bound namespace: {module.__name__}")
    for location in locations:
        directory = Path(location)
        if not directory.is_absolute() or not directory.resolve().is_relative_to(vendor):
            raise ValueError(f"W&B namespace resolved outside the bound vendor: {directory}")
        if not any(Path(path).is_relative_to(directory) for path in hashes):
            raise ValueError(f"W&B namespace is absent from vendor_files: {directory}")


def verify_wandb_runtime(plan):
    """Return dependency/ABI evidence after a credential-free offline SDK check."""
    configured = plan.get("wandb_vendor")
    if not configured or not Path(configured).is_absolute():
        raise ValueError("W&B preflight requires an absolute plan.wandb_vendor")
    vendor = Path(configured).resolve()
    if not vendor.is_dir() or not isinstance(plan.get("vendor_files"), dict):
        raise ValueError("W&B preflight requires an existing vendor and vendor_files hashes")
    hashes = plan["vendor_files"]
    # Fail before import on the original cp312-vendor / cp310-interpreter mismatch.
    extension = _compatible_core(vendor)
    _checked_file(extension, vendor, hashes)
    for name in PACKAGES:
        _checked_file(vendor / name / "__init__.py", vendor, hashes)
        if name in sys.modules:
            _checked_module(sys.modules[name], vendor, hashes)
    try:
        modules = {name: importlib.import_module(name) for name in PACKAGES}
        core = importlib.import_module("pydantic_core._pydantic_core")
    except Exception as error:
        raise RuntimeError(
            f"W&B dependency import failed under Python {platform.python_version()} "
            f"from {vendor}: {type(error).__name__}: {error}"
        ) from error
    origins = {name: _checked_module(module, vendor, hashes)
               for name, module in modules.items()}
    origins[core.__name__] = _checked_module(core, vendor, hashes)
    if Path(origins[core.__name__]).resolve() != extension.resolve():
        raise ValueError("W&B loaded a different pydantic_core extension than the bound ABI")
    core.ArgsKwargs((), {})
    # Settings exercises Pydantic's actual schemas without creating a W&B run.
    settings = modules["wandb"].Settings(mode="offline", init_timeout=120,
                                         disable_git=True, save_code=False)
    if settings.mode != "offline":
        raise ValueError("W&B preflight Settings did not retain offline mode")
    checked_modules = 0
    for name, module in tuple(sys.modules.items()):
        if any(name == package or name.startswith(package + ".") for package in PACKAGES):
            if getattr(module, "__file__", None):
                _checked_module(module, vendor, hashes)
            else:
                # W&B ships namespace packages such as wandb.proto.v7.
                _checked_namespace(module, vendor, hashes)
            checked_modules += 1
    return dict(status="passed", python_version=platform.python_version(),
                python_executable=sys.executable,
                versions={name: module.__version__ for name, module in modules.items()},
                origins=origins, abi=dict(cache_tag=sys.implementation.cache_tag,
                                         core_extension=extension.name),
                checked_modules=checked_modules, settings_mode=settings.mode,
                run_created=False)
