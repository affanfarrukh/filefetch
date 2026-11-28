; Inno Setup 6 Script for FileFetch (Option 2: Wizard selects LLMs, app downloads with live progress bar)
; Build with: powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1

#define MyAppName "FileFetch"
#define MyAppVersion "1.2.0"
#define MyAppPublisher "FileFetch"

[Setup]
AppId={{7F6B8D42-3C1A-4E8B-9A2E-6F21D98A4B11}
AppName={#MyAppName}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
DefaultDirName={localappdata}\Programs\FileFetch
DefaultGroupName={#MyAppName}
DisableProgramGroupPage=yes
DisableWelcomePage=no
LicenseFile=LICENSE.txt
PrivilegesRequired=lowest
OutputDir=..\dist\installer
OutputBaseFilename=FileFetch-Setup-{#MyAppVersion}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
WizardImageFile=wizard_sidebar.bmp
WizardSmallImageFile=wizard_small.bmp
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
SetupIconFile=..\assets\app_icon.ico
UninstallDisplayName={#MyAppName}
UninstallDisplayIcon={app}\assets\app_icon.ico

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Create a &desktop shortcut for FileFetch"; GroupDescription: "Additional Shortcuts:"

[Files]
Source: "..\build\stage\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#MyAppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\desktop_app.py"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\app_icon.ico"
Name: "{autodesktop}\{#MyAppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\desktop_app.py"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\app_icon.ico"; Tasks: desktopicon

[Run]
; Install Ollama silently during setup ONLY if user kept it checked and Ollama is not already installed
Filename: "{app}\python\pythonw.exe"; Parameters: "-c ""import sys; sys.path.insert(0, r'{app}'); from src.windows_utils import install_ollama_windows; install_ollama_windows()"""; WorkingDir: "{app}"; StatusMsg: "Checking and installing Ollama local AI runtime..."; Flags: runhidden waituntilterminated; Check: ShouldInstallOllama

; Launch FileFetch after install (first launch automatically shows live download progress bar for chosen models)
Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\desktop_app.py"""; WorkingDir: "{app}"; Description: "Launch {#MyAppName} now"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\__pycache__"
Type: filesandordirs; Name: "{app}\src\__pycache__"
Type: filesandordirs; Name: "{app}\api\__pycache__"

[Code]
var
  ModelPage: TInputOptionWizardPage;
  IdxOllama: Integer;
  IdxPhi3: Integer;
  IdxEmbed: Integer;
  IdxGemma4: Integer;

function IsOllamaAlreadyInstalled(): Boolean;
begin
  Result :=
    FileExists(ExpandConstant('{localappdata}\Programs\Ollama\ollama.exe')) or
    FileExists(ExpandConstant('{pf}\Ollama\ollama.exe'));
end;

function ShouldInstallOllama(): Boolean;
begin
  Result := ModelPage.Values[IdxOllama] and (not IsOllamaAlreadyInstalled());
end;

procedure InitializeWizard();
var
  OllamaLabel: String;
begin
  ModelPage := CreateInputOptionPage(
    wpSelectDir,
    'Select Local AI Models',
    'Choose optional local AI models for offline Ask mode and Hybrid Search.',
    'FileFetch runs 100% locally. Selected models will download automatically with a live progress bar on first launch (any model already installed on this PC is skipped automatically). You can also uncheck all models to use offline keyword Search only.',
    False,
    False
  );

  if IsOllamaAlreadyInstalled() then
    OllamaLabel := 'Ollama local AI runtime (already installed on this PC — will reuse)'
  else
    OllamaLabel := 'Install Ollama local AI runtime automatically (recommended for Ask mode)';

  IdxOllama := ModelPage.Add(OllamaLabel);
  IdxPhi3 := ModelPage.Add('Phi-3 Mini (phi3:mini — ~2.2 GB, fast chat model for 8 GB+ RAM)');
  IdxEmbed := ModelPage.Add('Nomic Embed Text (nomic-embed-text — ~274 MB, enables Hybrid Semantic Search)');
  IdxGemma4 := ModelPage.Add('Gemma 4 E2B (gemma4:e2b — ~7.2 GB, larger chat model for 16 GB+ RAM)');

  ModelPage.Values[IdxOllama] := True;
  ModelPage.Values[IdxPhi3] := True;
  ModelPage.Values[IdxEmbed] := True;
  ModelPage.Values[IdxGemma4] := False;
end;

function UpdateReadyMemo(Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo, MemoComponentsInfo, MemoGroupInfo, MemoTasksInfo: String): String;
var
  S: String;
  ModelsSummary: String;
begin
  S := '';
  if MemoDirInfo <> '' then
    S := S + MemoDirInfo + NewLine + NewLine;

  ModelsSummary := 'Local AI Setup:' + NewLine;
  if ModelPage.Values[IdxOllama] then
  begin
    if IsOllamaAlreadyInstalled() then
      ModelsSummary := ModelsSummary + Space + 'Ollama runtime: Already installed (reuse)' + NewLine
    else
      ModelsSummary := ModelsSummary + Space + 'Ollama runtime: Install automatically' + NewLine;
  end
  else
    ModelsSummary := ModelsSummary + Space + 'Ollama runtime: Skip (Offline Search mode)' + NewLine;

  if ModelPage.Values[IdxPhi3] then
    ModelsSummary := ModelsSummary + Space + 'Model: phi3:mini (~2.2 GB, skipped if already installed)' + NewLine;
  if ModelPage.Values[IdxEmbed] then
    ModelsSummary := ModelsSummary + Space + 'Embeddings: nomic-embed-text (~274 MB, enables Hybrid Search)' + NewLine;
  if ModelPage.Values[IdxGemma4] then
    ModelsSummary := ModelsSummary + Space + 'Model: gemma4:e2b (~7.2 GB, skipped if already installed)' + NewLine;
  if (not ModelPage.Values[IdxPhi3]) and (not ModelPage.Values[IdxEmbed]) and (not ModelPage.Values[IdxGemma4]) then
    ModelsSummary := ModelsSummary + Space + 'Models: None selected during setup (can add later in FileFetch)' + NewLine;

  S := S + ModelsSummary + NewLine;

  if MemoTasksInfo <> '' then
    S := S + MemoTasksInfo + NewLine;

  Result := S;
end;

procedure WriteSetupPlanJson();
var
  DataDir: String;
  PlanPath: String;
  ModelsJson: String;
  InstallOllamaStr: String;
  PendingStr: String;
  JsonBody: String;
begin
  DataDir := ExpandConstant('{localappdata}\FileFetch');
  ForceDirectories(DataDir);
  PlanPath := DataDir + '\setup_plan.json';

  ModelsJson := '';
  if ModelPage.Values[IdxEmbed] then
    ModelsJson := '"nomic-embed-text"';
  if ModelPage.Values[IdxPhi3] then
  begin
    if ModelsJson <> '' then
      ModelsJson := ModelsJson + ', ';
    ModelsJson := ModelsJson + '"phi3:mini"';
  end;
  if ModelPage.Values[IdxGemma4] then
  begin
    if ModelsJson <> '' then
      ModelsJson := ModelsJson + ', ';
    ModelsJson := ModelsJson + '"gemma4:e2b"';
  end;

  if ModelPage.Values[IdxOllama] then
    InstallOllamaStr := 'true'
  else
    InstallOllamaStr := 'false';

  if (ModelsJson <> '') or ModelPage.Values[IdxOllama] then
    PendingStr := 'true'
  else
    PendingStr := 'false';

  JsonBody :=
    '{' + #13#10 +
    '  "install_ollama": ' + InstallOllamaStr + ',' + #13#10 +
    '  "models": [' + ModelsJson + '],' + #13#10 +
    '  "pending": ' + PendingStr + #13#10 +
    '}' + #13#10;

  SaveStringToFile(PlanPath, JsonBody, False);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    WriteSetupPlanJson();
  end;
end;
