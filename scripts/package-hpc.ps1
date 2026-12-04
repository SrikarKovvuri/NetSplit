[CmdletBinding()]
param([string]$Login, [string]$OutputDirectory)
$ErrorActionPreference = 'Stop'
if ($Login -and $Login -notmatch '^[\w.-]+@[\w.-]+$') { throw 'Use user@login-host.' }
$repo = Split-Path -Parent $PSScriptRoot
if (-not $OutputDirectory) { $OutputDirectory = Join-Path $repo 'dist' }
New-Item -ItemType Directory -Force -Path $OutputDirectory | Out-Null
$id = 'netsplit-' + [DateTime]::UtcNow.ToString('yyyyMMddTHHmmssZ')
$archive = Join-Path $OutputDirectory "$id.tar.gz"
& tar.exe -czf $archive --exclude=__pycache__ --exclude=*.pyc -C $repo pyproject.toml README.md src tests scripts docs results/STATUS.md results/local-validation
if ($LASTEXITCODE) { throw 'Snapshot creation failed.' }
Write-Host "Snapshot: $archive"
if ($Login) {
    & scp.exe $archive "${Login}:$id.tar.gz"
    if ($LASTEXITCODE) { throw 'Upload failed. Complete SSH password/Duo in your terminal.' }
}
Write-Host "On the login node: mkdir $id && tar -xzf $id.tar.gz -C $id && cd $id"
