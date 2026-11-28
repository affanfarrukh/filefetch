; Inno Setup 6 Script for FileFetch (Option 2: Wizard selects LLMs, app downloads with live progress bar)
; Build with: powershell -ExecutionPolicy Bypass -File packaging\build_windows.ps1

#define MyAppName "FileFetch"
#define MyAppVersion "1.3.0"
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
ChangesEnvironment=yes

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
; Launch FileFetch immediately after install (first launch installs Ollama & selected models with a live progress bar)
Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\desktop_app.py"""; WorkingDir: "{app}"; Description: "Launch {#MyAppName} now"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\__pycache__"
Type: filesandordirs; Name: "{app}\src\__pycache__"
Type: filesandordirs; Name: "{app}\api\__pycache__"

[Code]
var
  ModelPage: TInputOptionWizardPage;
  StoragePage: TInputDirWizardPage;
  IdxOllama: Integer;
  IdxPhi3: Integer;
  IdxEmbed: Integer;
  IdxGemma4: Integer;
  IdxDirIndex: Integer;
  IdxDirOllama: Integer;
  IdxDirModels: Integer;

function IsOllamaAlreadyInstalled(): Boolean;
begin
  Result :=
    FileExists(ExpandConstant('{localappdata}\Programs\Ollama\ollama.exe')) or
    FileExists(ExpandConstant('{pf}\Ollama\ollama.exe'));
end;

function JsonEscape(const S: String): String;
begin
  Result := S;
  StringChangeEx(Result, '\', '\\', True);
  StringChangeEx(Result, '"', '\"', True);
end;

procedure InitializeWizard();
var
  OllamaLabel: String;
  DefaultIndexDir: String;
  DefaultOllamaDir: String;
  DefaultModelsDir: String;
begin
  ModelPage := CreateInputOptionPage(
    wpSelectDir,
    'Select Local AI Models',
    'Choose optional local AI models for offline Ask mode and Hybrid Search.',
    'FileFetch installs in seconds. Ollama and any selected models will download automatically with a live progress bar on first launch (anything already installed on this PC is skipped automatically). You can also uncheck all models to use offline Search only.',
    False,
    False
  );

  if IsOllamaAlreadyInstalled() then
    OllamaLabel := 'Ollama local AI runtime (already installed on this PC — will reuse)'
  else
    OllamaLabel := 'Download & install Ollama local AI runtime (~1.1 GB, live progress bar on first launch)';

  IdxOllama := ModelPage.Add(OllamaLabel);
  IdxPhi3 := ModelPage.Add('Phi-3 Mini (phi3:mini — ~2.2 GB, fast chat model for 8 GB+ RAM)');
  IdxEmbed := ModelPage.Add('Nomic Embed Text (nomic-embed-text — ~274 MB, enables Hybrid Semantic Search)');
  IdxGemma4 := ModelPage.Add('Gemma 4 E2B (gemma4:e2b — ~7.2 GB, larger chat model for 16 GB+ RAM)');

  ModelPage.Values[IdxOllama] := True;
  ModelPage.Values[IdxPhi3] := True;
  ModelPage.Values[IdxEmbed] := True;
  ModelPage.Values[IdxGemma4] := False;

  StoragePage := CreateInputDirPage(
    ModelPage.ID,
    'Storage Locations (Optional)',
    'Choose where to store your search index, Ollama runtime, and downloaded AI models.',
    'Have a small C: drive? Pick folders on another fixed drive (for example, D:\FileFetchData) to keep multi-GB indexes, Ollama (~3-4 GB), and AI models (~2.5+ GB) off C:. Leave the defaults if C: has plenty of free space.',
    False,
    'FileFetchData'
  );

  IdxDirIndex := StoragePage.Add('Search Index folder (index.db):');
  IdxDirOllama := StoragePage.Add('Ollama runtime install folder (used if installing Ollama):');
  IdxDirModels := StoragePage.Add('Local AI models folder (OLLAMA_MODELS):');

  DefaultIndexDir := ExpandConstant('{localappdata}\FileFetch');
  DefaultOllamaDir := ExpandConstant('{localappdata}\Programs\Ollama');
  DefaultModelsDir := ExpandConstant('{%USERPROFILE}\.ollama\models');
  if GetEnv('OLLAMA_MODELS') <> '' then
    DefaultModelsDir := GetEnv('OLLAMA_MODELS');

  StoragePage.Values[IdxDirIndex] := DefaultIndexDir;
  StoragePage.Values[IdxDirOllama] := DefaultOllamaDir;
  StoragePage.Values[IdxDirModels] := DefaultModelsDir;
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
      ModelsSummary := ModelsSummary + Space + 'Ollama runtime: Download on first launch -> ' + StoragePage.Values[IdxDirOllama] + NewLine;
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

  ModelsSummary := ModelsSummary + NewLine + 'Storage Locations:' + NewLine;
  ModelsSummary := ModelsSummary + Space + 'Search Index: ' + StoragePage.Values[IdxDirIndex] + NewLine;
  ModelsSummary := ModelsSummary + Space + 'AI Models (OLLAMA_MODELS): ' + StoragePage.Values[IdxDirModels] + NewLine;

  S := S + ModelsSummary + NewLine;

  if MemoTasksInfo <> '' then
    S := S + MemoTasksInfo + NewLine;

  Result := S;
end;

procedure WriteSetupConfigFiles();
var
  DataDir: String;
  PlanPath: String;
  SettingsPath: String;
  ModelsJson: String;
  InstallOllamaStr: String;
  PendingStr: String;
  JsonBody: String;
  SettingsBody: String;
  IndexDir: String;
  OllamaDir: String;
  ModelsDir: String;
  DefaultIndexDir: String;
  DefaultOllamaDir: String;
  DefaultModelsDir: String;
begin
  DataDir := ExpandConstant('{localappdata}\FileFetch');
  ForceDirectories(DataDir);
  PlanPath := DataDir + '\setup_plan.json';
  SettingsPath := DataDir + '\settings.json';

  IndexDir := Trim(StoragePage.Values[IdxDirIndex]);
  OllamaDir := Trim(StoragePage.Values[IdxDirOllama]);
  ModelsDir := Trim(StoragePage.Values[IdxDirModels]);

  DefaultIndexDir := ExpandConstant('{localappdata}\FileFetch');
  DefaultOllamaDir := ExpandConstant('{localappdata}\Programs\Ollama');
  DefaultModelsDir := ExpandConstant('{%USERPROFILE}\.ollama\models');

  if IndexDir <> '' then
    ForceDirectories(IndexDir);
  if ModelsDir <> '' then
    ForceDirectories(ModelsDir);

  // Persist OLLAMA_MODELS user environment variable if customized
  if (ModelsDir <> '') and (CompareText(ModelsDir, DefaultModelsDir) <> 0) then
    RegWriteStringValue(HKEY_CURRENT_USER, 'Environment', 'OLLAMA_MODELS', ModelsDir);

  // Only write settings.json if the user customized at least one storage folder
  // (avoids overwriting an existing settings.json on simple upgrades when defaults are left untouched)
  if (CompareText(IndexDir, DefaultIndexDir) <> 0) or
     (CompareText(OllamaDir, DefaultOllamaDir) <> 0) or
     (CompareText(ModelsDir, DefaultModelsDir) <> 0) then
  begin
    SettingsBody :=
      '{' + #13#10 +
      '  "index_dir": "' + JsonEscape(IndexDir) + '",' + #13#10 +
      '  "ollama_dir": "' + JsonEscape(OllamaDir) + '",' + #13#10 +
      '  "ollama_models_dir": "' + JsonEscape(ModelsDir) + '"' + #13#10 +
      '}' + #13#10;
    SaveStringToFile(SettingsPath, SettingsBody, False);
  end;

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
    '  "ollama_dir": "' + JsonEscape(OllamaDir) + '",' + #13#10 +
    '  "ollama_models_dir": "' + JsonEscape(ModelsDir) + '",' + #13#10 +
    '  "pending": ' + PendingStr + #13#10 +
    '}' + #13#10;

  SaveStringToFile(PlanPath, JsonBody, False);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssPostInstall then
  begin
    WriteSetupConfigFiles();
  end;
end;
