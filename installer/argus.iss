; Inno Setup script for Argus. Build it with scripts/build_installer.ps1,
; which fills the staging folder and passes Source and Version.

#ifndef Source
  #define Source "..\build\Argus"
#endif
#ifndef Cases
  #define Cases "..\orthanc-db"
#endif
#ifndef Version
  #define Version "0.1.0"
#endif

[Setup]
AppId={{027D692F-F123-4595-AC30-4DE6553160EA}
AppName=Argus
AppVersion={#Version}
AppVerName=Argus {#Version}
; per user, so no admin rights, and Orthanc can write its database
PrivilegesRequired=lowest
DefaultDirName={localappdata}\Programs\Argus
; a folder of its own, since uninstalling removes it whole
DisableDirPage=yes
DisableProgramGroupPage=yes
OutputBaseFilename=Argus-Setup-{#Version}
SetupIconFile=..\desktop\icons\argus.ico
UninstallDisplayIcon={app}\argus.exe
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
Compression=lzma2
SolidCompression=no
WizardStyle=modern

[Tasks]
Name: desktopicon; Description: "Put Argus on the desktop"

[Files]
Source: "{#Source}\*"; DestDir: "{app}"; Excludes: "jobs.sqlite3*,\.tooling\logs"; Flags: recursesubdirs createallsubdirs ignoreversion
Source: "{#Cases}\*"; DestDir: "{app}\orthanc-db"; Flags: recursesubdirs createallsubdirs ignoreversion

[Icons]
Name: "{autoprograms}\Argus"; Filename: "{app}\argus.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\Argus"; Filename: "{app}\argus.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\argus.exe"; Description: "Start Argus"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; logs, compiled Python and whatever Orthanc wrote since
Type: filesandordirs; Name: "{app}"
