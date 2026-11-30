"""Guards against re-introducing private paths, identities or dead code."""

import ast
import re
from pathlib import Path

import pytest

import main

ROOT = Path(__file__).resolve().parents[1]
CLEANRL_UTILS = ROOT / 'ppo_cleanrl' / 'utils.py'
SOURCE_DIRS = [
    'shared',
    'scripts',
    'ppo_cleanrl',
    'ppo_vae',
    'ppo_nature',
    'ppo_impala',
    'ppo_jepa',
    'ppo_vit',
    'ppo_tiny',
]
SOURCE_FILES = [ROOT / 'main.py'] + sorted(path for name in SOURCE_DIRS for path in (ROOT / name).rglob('*.py'))


def read(path: Path) -> str:
    return path.read_text(encoding='utf-8', errors='ignore')


def function_arguments(text: str, name: str) -> list[str] | None:
    """Positional argument names of the top-level function ``name``, if it exists."""
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return [argument.arg for argument in node.args.args]
    return None


def reexports_from(text: str, module: str, name: str) -> bool:
    """Whether ``text`` imports ``name`` from ``module``."""
    return any(
        isinstance(node, ast.ImportFrom) and node.module == module and any(alias.name == name for alias in node.names)
        for node in ast.walk(ast.parse(text))
    )


def training_utils_source(kind: str) -> tuple[Path, str]:
    """Return the utils file and source that implement ``kind``'s shared trainer.

    ``ppo_nature``, ``ppo_impala``, ``ppo_vit`` and ``ppo_tiny`` re-export
    ``ppo_cleanrl.utils`` instead of copying it, so their guards resolve to the
    module the variant actually runs; variants with their own trainer are guarded
    in place.
    """
    path = ROOT / f'ppo_{kind}' / 'utils.py'
    text = read(path)
    if function_arguments(text, 'get_optimizer') is not None:
        return path, text
    assert reexports_from(text, 'ppo_cleanrl.utils', 'get_optimizer'), (
        f'{path.relative_to(ROOT)} must define get_optimizer(config, agent) or re-export it from ppo_cleanrl.utils'
    )
    return CLEANRL_UTILS, read(CLEANRL_UTILS)


def test_every_variant_package_is_complete():
    """Each CLI variant must ship the five modules ``main`` imports."""
    for kind in main.CONFIG_CHOICES:
        package = ROOT / f'ppo_{kind}'
        for module in ('agent.py', 'config.py', 'episode.py', 'modules.py', 'utils.py'):
            assert (package / module).is_file(), f'{package.name}/{module}'


def test_variants_match_the_cli_choices():
    for kind in main.CONFIG_CHOICES:
        assert (ROOT / f'ppo_{kind}').is_dir(), kind


def test_no_absolute_home_paths_in_source():
    offenders = [
        f'{path.relative_to(ROOT)}:{line_no}'
        for path in SOURCE_FILES
        for line_no, line in enumerate(read(path).splitlines(), 1)
        if '/home/' in line or '/Users/' in line
    ]

    assert not offenders, f'absolute personal paths found: {offenders}'


def test_no_personal_identifiers_in_source():
    offenders = [
        f'{path.relative_to(ROOT)}:{line_no}'
        for path in SOURCE_FILES
        for line_no, line in enumerate(read(path).splitlines(), 1)
        if 'andyshuo' in line.lower() or 'Journal-Lets-Go' in line
    ]

    assert not offenders, f'personal identifiers found: {offenders}'


def test_no_import_from_the_removed_shared_config_module():
    offenders = [str(path.relative_to(ROOT)) for path in SOURCE_FILES if 'shared.config' in read(path)]

    assert not offenders, f'imports of the never-existing shared.config: {offenders}'


@pytest.mark.parametrize('kind', main.CONFIG_CHOICES)
def test_no_broken_optimizer_call_signature(kind):
    """``get_optimizer`` must take the agent explicitly, whether defined or re-exported."""
    path, text = training_utils_source(kind)
    arguments = function_arguments(text, 'get_optimizer')

    assert arguments == ['config', 'agent'], (
        f'{path.relative_to(ROOT)}: get_optimizer must take (config, agent), not {arguments}'
    )


@pytest.mark.parametrize('kind', main.CONFIG_CHOICES)
def test_gaes_are_not_hard_coded_to_256_steps(kind):
    path, text = training_utils_source(kind)

    assert 'num_steps = 256' not in text, path.relative_to(ROOT)
    assert 'range(num_steps)' not in text, path.relative_to(ROOT)


@pytest.mark.parametrize('kind', main.CONFIG_CHOICES)
def test_wandb_is_not_imported_eagerly_by_training_utils(kind):
    path, text = training_utils_source(kind)

    assert 'import wandb' not in text, path.relative_to(ROOT)


def readme_layout_block() -> str:
    """Return the fenced repository-layout block from ``README.md``."""
    content = read(ROOT / 'README.md')
    _, separator, tail = content.partition('## Repository layout')

    assert separator, 'README is missing the "## Repository layout" section'
    match = re.search(r'```[^\n]*\n(.*?)```', tail, re.S)
    assert match, 'README repository-layout section has no fenced block'
    return match.group(1)


def test_readme_lists_every_variant_directory():
    """The layout block names exactly the ``ppo_*`` packages that exist."""
    listed = set(re.findall(r'\bppo_[a-z0-9_]+\b', readme_layout_block()))
    packages = {path.name for path in ROOT.glob('ppo_*') if path.is_dir()}

    missing = sorted(packages - listed)
    stale = sorted(listed - packages)
    assert not missing, f'README layout block does not list: {missing}'
    assert not stale, f'README layout block lists missing packages: {stale}'


def test_readme_is_present_and_substantive():
    readme = ROOT / 'README.md'

    assert readme.is_file()
    content = read(readme)
    assert len(content) > 500
    assert 'python main.py' in content


def test_packaging_files_exist():
    # pixi is the single source of truth for environments; pyproject carries metadata.
    for name in ('pyproject.toml', 'pixi.toml', 'pixi.lock'):
        assert (ROOT / name).is_file(), name


def test_pip_requirements_are_not_duplicated():
    """Environments live in pixi.toml; a parallel pip setup would drift."""
    stale = [p.name for p in ROOT.glob('requirements*.txt')]

    assert not stale, f'duplicated pip requirements: {stale}'


def test_local_gate_replaces_github_actions():
    """CI runs locally on every commit; there is deliberately no Actions workflow."""
    hook = ROOT / '.githooks' / 'pre-commit'
    assert hook.is_file()
    assert 'pixi run ci' in read(hook)
    assert not (ROOT / '.github' / 'workflows').exists()


@pytest.mark.parametrize('pattern', ['.venv', 'wandb', 'logs', '__pycache__', '.pytest_cache'])
def test_gitignore_covers_artifacts(pattern):
    content = read(ROOT / '.gitignore')

    assert pattern in content
