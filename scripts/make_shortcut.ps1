# Puts an Argus shortcut, with the eye icon, on the desktop.
#
#   cd desktop; cargo build --release; cd ..
#   powershell -ExecutionPolicy Bypass -File scripts/make_shortcut.ps1

$root = Split-Path $PSScriptRoot -Parent
$exe = Join-Path $root "desktop\target\release\argus.exe"
if (-not (Test-Path $exe)) {
    Write-Error "No release build yet. In the desktop folder run: cargo build --release"
    exit 1
}

$desktop = [Environment]::GetFolderPath("Desktop")
$link = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $desktop "Argus.lnk"))
$link.TargetPath = $exe
# Argus finds Orthanc and the service from here
$link.WorkingDirectory = $root
$link.IconLocation = (Join-Path $root "desktop\icons\argus.ico") + ",0"
$link.Description = "Argus, research CT viewer"
$link.Save()
Write-Output "Shortcut on the desktop: $(Join-Path $desktop 'Argus.lnk')"
