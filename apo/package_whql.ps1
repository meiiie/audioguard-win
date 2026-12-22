#Requires -Version 5.1
<#
.SYNOPSIS
    Package AudioGuardAPO.dll + AudioGuardAPO.inf into a clean OEM/WHQL HLK submission folder.
.DESCRIPTION
    Prepares a reproducible driver/APO submission package under dist\apo\whql_pkg\ with
    SHA-256 manifest, optional Authenticode EV signing (when -CertThumbprint is provided),
    and optional Inf2Cat + MakeCab packaging when Windows WDK tools are installed.
    NEVER modifies Windows registry, bcdedit, or OS driver-signing policy.
#>
[CmdletBinding()]
param(
    [string]$CertThumbprint = '',
    [string]$TimestampUrl = 'http://timestamp.digicert.com'
)
$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$apoOut   = Join-Path $repoRoot 'dist\apo'
$pkgDir   = Join-Path $apoOut 'whql_pkg'

$dllPath = Join-Path $apoOut 'AudioGuardAPO.dll'
$infPath = Join-Path $apoOut 'AudioGuardAPO.inf'
if (-not (Test-Path $dllPath)) { throw "Missing $dllPath. Run apo\build_apo.ps1 first." }
if (-not (Test-Path $infPath)) { throw "Missing $infPath. Run apo\build_apo.ps1 first." }

New-Item -ItemType Directory -Force -Path $pkgDir | Out-Null
Copy-Item -Force $dllPath (Join-Path $pkgDir 'AudioGuardAPO.dll')
Copy-Item -Force $infPath (Join-Path $pkgDir 'AudioGuardAPO.inf')

$signtool = Get-Command signtool.exe -ErrorAction SilentlyContinue
$inf2cat  = Get-Command inf2cat.exe  -ErrorAction SilentlyContinue
$signed   = $false
$catBuilt = $false

if ($CertThumbprint -and $signtool) {
    Write-Host "[1/3] Signing AudioGuardAPO.dll with EV certificate $CertThumbprint..."
    & $signtool.Source sign /fd SHA256 /sha1 $CertThumbprint /tr $TimestampUrl /td SHA256 (Join-Path $pkgDir 'AudioGuardAPO.dll')
    if ($LASTEXITCODE -ne 0) { throw "signtool failed on AudioGuardAPO.dll" }
    $signed = $true
} else {
    Write-Host "[1/3] Dry-run unsigned OEM template (pass -CertThumbprint <EV_SHA1> with WDK signtool.exe to sign)."
}

if ($inf2cat) {
    Write-Host "[2/3] Generating audioguardapo.cat via WDK Inf2Cat..."
    & $inf2cat.Source /driver:$pkgDir /os:10_X64 /verbose
    if ($LASTEXITCODE -eq 0) { $catBuilt = $true }
} else {
    Write-Host "[2/3] Inf2Cat.exe not in PATH (WDK optional for unsigned template staging)."
}

$manifest = [ordered]@{
    package          = 'AudioGuard-Win Capture sAPO (MFX)'
    clsid            = '{7E4A29C1-5F14-4C9B-8D72-A91B603F4E18}'
    control_iid      = '{7E4A29C1-5F14-4C9B-8D72-A91B603F4E19}'
    target_os        = 'Windows 10/11 x64 (10_X64)'
    dll_sha256       = (Get-FileHash -Algorithm SHA256 (Join-Path $pkgDir 'AudioGuardAPO.dll')).Hash
    inf_sha256       = (Get-FileHash -Algorithm SHA256 (Join-Path $pkgDir 'AudioGuardAPO.inf')).Hash
    authenticode     = $signed
    catalog_built    = $catBuilt
    host_os_modified = $false
    whql_portal_note = 'Sign .cab with EV Code Signing cert and submit to Microsoft Partner Center Hardware Dashboard for WHQL attestation.'
}
$manifestPath = Join-Path $pkgDir 'whql_manifest.json'
$manifest | ConvertTo-Json -Depth 4 | Set-Content -Path $manifestPath -Encoding UTF8
Write-Host "[3/3] Staged clean WHQL package in $pkgDir (manifest: $manifestPath)."
