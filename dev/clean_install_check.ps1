# Clean-install check: a fresh clone of the current branch into a temporary folder, the environment from uv.lock,
# the tests, and the launcher import with the same command as Run.bat. Nothing outside the temporary folder changes
# (uv's own cache apart).
#
#   powershell -NoProfile -ExecutionPolicy Bypass -File dev\clean_install_check.ps1 [-Parent D:\temp] [-Keep]
param(
    [string]$Parent = $env:TEMP,
    [switch]$Keep
)
$ErrorActionPreference = "Stop"
$repo = (git -C $PSScriptRoot rev-parse --show-toplevel).Trim()
$branch = (git -C $repo rev-parse --abbrev-ref HEAD).Trim()
$commit = (git -C $repo rev-parse --short HEAD).Trim()
$target = Join-Path $Parent ("transientkit_clean_install_" + (Get-Date -Format "yyyyMMdd-HHmmss"))
Write-Host "Cloning $branch ($commit) into $target"
git clone --quiet --branch $branch --single-branch $repo $target
if ($LASTEXITCODE) { throw "git clone failed" }
Push-Location $target
try {
    $env:UV_PROJECT_ENVIRONMENT = Join-Path $target ".venv"
    uv lock --check
    if ($LASTEXITCODE) { throw "uv.lock does not match pyproject.toml" }
    uv sync --frozen --extra test
    if ($LASTEXITCODE) { throw "uv sync failed" }
    uv run --frozen --extra test python -m pytest tests -q -p no:cacheprovider
    if ($LASTEXITCODE) { throw "tests failed" }
    # Run.bat's command, without opening the window: Run.py imports and its flow function exists.
    uv run --frozen --project . python -c "import importlib.util as u; s = u.spec_from_file_location('run', 'Run.py'); m = u.module_from_spec(s); s.loader.exec_module(m); assert callable(m.main); print('Run.py imports')"
    if ($LASTEXITCODE) { throw "Run.py import failed" }
    Write-Host "CLEAN INSTALL OK: $branch $commit"
}
finally {
    Pop-Location
    if (-not $Keep) { Remove-Item -Recurse -Force $target -ErrorAction SilentlyContinue }
}
