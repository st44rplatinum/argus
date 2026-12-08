# Builds dist\Argus-Setup-<version>.exe: the desktop app with its own Python,
# Orthanc and the test cases. Installs per user, no admin rights needed.
#
#   powershell -ExecutionPolicy Bypass -File scripts/build_installer.ps1
#   powershell -ExecutionPolicy Bypass -File scripts/build_installer.ps1 -Cases TL-s0012,FU-s0012,TS-s0011
#
# Only the patients in -Cases go in, as their original scans, which keeps it
# small enough to send.
#
# Needs Rust, Inno Setup, Python's embeddable zip (python.org) in .tooling\ or
# the repo root, and Orthanc's two files in .tooling\orthanc. -StageOnly stops
# at the build\Argus folder, which runs as it is.

param(
    [string[]]$Cases = @("TL-s0012", "FU-s0012"),
    [switch]$StageOnly
)
$ErrorActionPreference = "Stop"
$root = Split-Path $PSScriptRoot -Parent
$stage = Join-Path $root "build\Argus"
$venv = Join-Path $root ".venv\Scripts\python.exe"

function Find-Iscc {
    $found = Get-Command iscc.exe -ErrorAction SilentlyContinue
    if ($found) { return $found.Source }
    $places = foreach ($base in $env:ProgramFiles, ${env:ProgramFiles(x86)}, "$env:LOCALAPPDATA\Programs") {
        foreach ($v in 7, 6) { Join-Path $base "Inno Setup $v\ISCC.exe" }
    }
    $places | Where-Object { Test-Path $_ } | Select-Object -First 1
}

$zip = Get-ChildItem (Join-Path $root ".tooling"), $root -Filter "python-*-embed-amd64.zip" -ErrorAction SilentlyContinue |
    Sort-Object Name -Descending | Select-Object -First 1
if (-not $zip) { throw "No python-*-embed-amd64.zip in .tooling or the repo root. Get it from python.org." }
if ($zip.Name -notmatch "python-(\d+)\.(\d+)\.") { throw "Can't read the Python version from $($zip.Name)" }
$pyVersion = "$($Matches[1]).$($Matches[2])"
$pyTag = "$($Matches[1])$($Matches[2])"

$iscc = Find-Iscc
if (-not $iscc -and -not $StageOnly) { throw "Inno Setup is not installed. Get it from jrsoftware.org." }
foreach ($f in "Orthanc.exe", "OrthancDicomWeb.dll") {
    if (-not (Test-Path (Join-Path $root ".tooling\orthanc\$f"))) { throw "Missing .tooling\orthanc\$f. Run scripts/run_orthanc.py once." }
}
# a second Orthanc fills the installer's own database on this port
$casePort = 8043
if ((New-Object Net.Sockets.TcpClient).ConnectAsync("127.0.0.1", $casePort).Wait(300)) {
    throw "Port $casePort is in use."
}

Write-Output "Building argus.exe"
Push-Location (Join-Path $root "desktop")
cargo build --release
if ($LASTEXITCODE) { throw "cargo build failed" }
Pop-Location
$version = (Select-String -Path (Join-Path $root "desktop\Cargo.toml") -Pattern '^version = "(.+)"').Matches[0].Groups[1].Value

if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory $stage | Out-Null

Write-Output "Python $pyVersion"
$python = Join-Path $stage "python"
Expand-Archive $zip.FullName $python
# the embeddable Python ignores PYTHONPATH and only looks where this file says
$pth = Join-Path $python "python$pyTag._pth"
(Get-Content $pth) -replace "^#\s*import site", "import site" | Set-Content $pth -Encoding ascii
Add-Content $pth "Lib\site-packages" -Encoding ascii

$packages = Join-Path $python "Lib\site-packages"
$pip = @("-m", "pip", "install", "--quiet", "--disable-pip-version-check", "--target", $packages,
    "--python-version", $pyVersion, "--platform", "win_amd64", "--implementation", "cp", "--only-binary=:all:", "--no-compile")
& $venv @pip -r (Join-Path $root "services\ai\requirements-desktop.txt")
if ($LASTEXITCODE) { throw "pip install failed" }
# highdicom without pyjpegls, which has no build for every Python yet; only
# JPEG-LS compressed images need it. Its other needs come with the list above.
& $venv @pip --no-deps "highdicom>=0.23"
if ($LASTEXITCODE) { throw "pip install failed" }
# the packages' own test suites, which nothing here runs
Get-ChildItem $packages -Recurse -Directory -Filter tests | Remove-Item -Recurse -Force

Write-Output "Copying Argus, the service and Orthanc"
Copy-Item (Join-Path $root "desktop\target\release\argus.exe") $stage
Copy-Item (Join-Path $root "orthanc.json") $stage
New-Item -ItemType Directory (Join-Path $stage "scripts"), (Join-Path $stage "services\ai"), (Join-Path $stage ".tooling\orthanc"), (Join-Path $stage "licences") | Out-Null
Copy-Item (Join-Path $root "scripts\run_orthanc.py") (Join-Path $stage "scripts")
Copy-Item (Join-Path $root "services\ai\app") (Join-Path $stage "services\ai") -Recurse
Get-ChildItem (Join-Path $stage "services\ai\app") -Recurse -Include "__pycache__", "jobs.sqlite3*" | Remove-Item -Recurse -Force
Copy-Item (Join-Path $root ".tooling\orthanc\*") (Join-Path $stage ".tooling\orthanc")
Copy-Item (Join-Path $root "desktop\LICENSE-eov-MIT") (Join-Path $stage "licences")
Copy-Item (Join-Path $python "LICENSE.txt") (Join-Path $stage "licences\LICENSE-Python.txt")
@"
Orthanc 1.13.1 (GPLv3) and its DICOMweb plugin 1.24 (AGPLv3) are included
unchanged. Their source: https://orthanc.uclouvain.be/downloads/sources/

The window uses Slint under its royalty-free licence: https://slint.dev
The CT cases come from the TotalSegmentator dataset v2.0.1, CC BY 4.0.
"@ | Set-Content (Join-Path $stage "licences\NOTICE.txt") -Encoding utf8

Write-Output "Test cases: $($Cases -join ', ')"
$config = Join-Path $env:TEMP "argus-build-orthanc.json"
@{
    Name = "argus-build"; StorageDirectory = (Join-Path $stage "orthanc-db"); HttpPort = $casePort
    HttpBindAddresses = @("127.0.0.1"); RemoteAccessAllowed = $false; AuthenticationEnabled = $false; DicomServerEnabled = $false
} | ConvertTo-Json | Set-Content $config -Encoding ascii
$orthanc = Start-Process (Join-Path $root ".tooling\orthanc\Orthanc.exe") -ArgumentList "`"$config`"" -WindowStyle Hidden -PassThru
try {
    $since = Get-Date
    while (-not (New-Object Net.Sockets.TcpClient).ConnectAsync("127.0.0.1", $casePort).Wait(300)) {
        if (((Get-Date) - $since).TotalSeconds -gt 60) { throw "The build's Orthanc did not start" }
        Start-Sleep -Milliseconds 300
    }
    & $venv (Join-Path $root "scripts\pick_cases.py") --port $casePort @Cases
    if ($LASTEXITCODE) { throw "picking the test cases failed" }
} finally {
    try { Invoke-RestMethod -Method Post "http://127.0.0.1:$casePort/tools/shutdown" | Out-Null } catch {}
    if (-not $orthanc.WaitForExit(15000)) { $orthanc.Kill() }
    Remove-Item $config -ErrorAction SilentlyContinue
}

if ($StageOnly) {
    Write-Output "Staged: $stage"
    exit 0
}

Write-Output "Packing, which takes a while"
& $iscc "/DSource=$stage" "/DVersion=$version" "/O$(Join-Path $root 'dist')" (Join-Path $root "installer\argus.iss")
if ($LASTEXITCODE) { throw "Inno Setup failed" }
Write-Output "Done: $(Join-Path $root "dist\Argus-Setup-$version.exe")"
