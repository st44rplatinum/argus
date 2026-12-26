; Inno Setup script for Argus. Build it with scripts/build_installer.ps1,
; which fills the staging folder and passes Source and Version.

#ifndef Source
  #define Source "..\build\Argus"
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
Compression=lzma2/ultra64
SolidCompression=yes
WizardStyle=modern

[Tasks]
Name: desktopicon; Description: "Put Argus on the desktop"

[Files]
Source: "{#Source}\*"; DestDir: "{app}"; Excludes: "jobs.sqlite3*,\.tooling\logs,\orthanc-db"; Flags: recursesubdirs createallsubdirs ignoreversion
; the test cases, only on a first install: later this folder has the user's own scans
Source: "{#Source}\orthanc-db\*"; DestDir: "{app}\orthanc-db"; Flags: recursesubdirs createallsubdirs ignoreversion; Check: NoScansYet

[Icons]
Name: "{autoprograms}\Argus"; Filename: "{app}\argus.exe"; WorkingDir: "{app}"
Name: "{autodesktop}\Argus"; Filename: "{app}\argus.exe"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\argus.exe"; Description: "Start Argus"; WorkingDir: "{app}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; logs, compiled Python and whatever Orthanc wrote since. scans to keep are
; moved out first, below
Type: filesandordirs; Name: "{app}"

[Code]
var
  Checked, NoScans, Keeping: Boolean;

function Scans(): String;
begin
  Result := ExpandConstant('{app}\orthanc-db');
end;

// setup asks once per file, and the first one copied would change the answer
function NoScansYet(): Boolean;
begin
  if not Checked then begin
    NoScans := not FileExists(Scans() + '\index');
    Checked := True;
  end;
  Result := NoScans;
end;

// uninstalling also removes what older versions installed, their scans included,
// so scans to keep wait next to the folder until it's gone
procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var
  Aside: String;
begin
  Aside := ExpandConstant('{app}') + '-scans';

  if (CurUninstallStep = usUninstall) and FileExists(Scans() + '\index') then begin
    Keeping := True;
    if not UninstallSilent() then
      Keeping := MsgBox('Delete the scans in Argus too?' + #13#10#13#10 +
        'Choose No to keep them for the next time Argus is installed.',
        mbConfirmation, MB_YESNO or MB_DEFBUTTON2) = IDNO;
    if Keeping and not RenameFile(Scans(), Aside) then begin
      if not UninstallSilent() then
        MsgBox('The scans are in use, so nothing was removed. Close Argus and try again.', mbError, MB_OK);
      Abort;
    end;
  end;

  if (CurUninstallStep = usPostUninstall) and Keeping then
    if not (ForceDirectories(ExpandConstant('{app}')) and RenameFile(Aside, Scans())) then
      MsgBox('Your scans are safe, but in another folder now:' + #13#10 + Aside, mbInformation, MB_OK);
end;
