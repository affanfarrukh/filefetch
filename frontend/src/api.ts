import type {
  AnswerResponse,
  AutoSyncStatus,
  BackupEntry,
  ChatMessageItem,
  ChatSessionItem,
  CompareResponse,
  DashboardData,
  DecisionsResponse,
  DeleteProgressEvent,
  DuplicatesResponse,
  FilePreviewPayload,
  IndexedFileItem,
  IndexJobStatus,
  OcrJobStatus,
  OcrStatus,
  PullProgressEvent,
  QueryStreamEvent,
  RefreshSummary,
  SearchFilters,
  SecurityStatus,
  SetupStatus,
  StorageStatus,
  TimelineResponse,
  VectorJobStatus,
  VectorStoreStats,
  VoiceStatus,
  WorkspaceCounts,
  WorkspaceFilterOptions,
  WorkspaceItem,
} from "./types";

let _sessionLockToken: string | null = null;

export function setSessionLockToken(token: string | null): void {
  _sessionLockToken = token;
}

export function getSessionLockToken(): string | null {
  return _sessionLockToken;
}

function authHeaders(extra?: HeadersInit): HeadersInit {
  const base: Record<string, string> = { "Content-Type": "application/json" };
  if (_sessionLockToken) {
    base["X-FileFetch-Token"] = _sessionLockToken;
  }
  if (!extra) return base;
  return { ...base, ...(extra as Record<string, string>) };
}

async function jsonRequest<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    ...init,
    headers: authHeaders(init?.headers),
  });
  const data = await resp.json().catch(() => ({}));
  if (!resp.ok) {
    const detail =
      typeof data?.detail === "string"
        ? data.detail
        : `Request failed (HTTP ${resp.status})`;
    throw new Error(detail);
  }
  return data as T;
}

export async function fetchWorkspaces(): Promise<WorkspaceItem[]> {
  const data = await jsonRequest<{ workspaces: WorkspaceItem[] }>("/api/workspaces");
  return data.workspaces;
}

export async function createWorkspace(
  name: string,
  folderPath: string
): Promise<{ workspace: WorkspaceItem; refresh_summary: RefreshSummary }> {
  return jsonRequest("/api/workspaces", {
    method: "POST",
    body: JSON.stringify({ name, folder_path: folderPath }),
  });
}

export async function createWorkspaceAsync(
  name: string,
  folderPath: string
): Promise<{ workspace: WorkspaceItem; job: IndexJobStatus }> {
  return jsonRequest("/api/workspaces/create-async", {
    method: "POST",
    body: JSON.stringify({ name, folder_path: folderPath }),
  });
}

export async function startRefreshAsyncApi(
  workspaceId: number,
  forceFull = false
): Promise<{ job: IndexJobStatus }> {
  return jsonRequest(`/api/workspaces/${workspaceId}/refresh/start`, {
    method: "POST",
    body: JSON.stringify({ force_full: forceFull }),
  });
}

export async function cancelRefreshAsyncApi(
  workspaceId: number
): Promise<{ job: IndexJobStatus }> {
  return jsonRequest(`/api/workspaces/${workspaceId}/refresh/cancel`, {
    method: "POST",
  });
}

export async function fetchIndexStatusApi(
  workspaceId: number
): Promise<{ job: IndexJobStatus; workspace: WorkspaceItem }> {
  return jsonRequest(`/api/workspaces/${workspaceId}/index-status`);
}

export async function refreshWorkspaceApi(workspaceId: number): Promise<{
  workspace: WorkspaceItem;
  refresh_summary: RefreshSummary;
  files: IndexedFileItem[];
}> {
  return jsonRequest(`/api/workspaces/${workspaceId}/refresh`, { method: "POST" });
}

export async function fetchWorkspaceFiles(workspaceId: number): Promise<{
  counts: WorkspaceCounts;
  files: IndexedFileItem[];
}> {
  return jsonRequest(`/api/workspaces/${workspaceId}/files`);
}

export async function deleteWorkspaceApi(workspaceId: number): Promise<void> {
  await jsonRequest(`/api/workspaces/${workspaceId}`, { method: "DELETE" });
}

export async function deleteWorkspaceStreamApi(
  workspaceId: number,
  onProgress: (event: DeleteProgressEvent) => void
): Promise<void> {
  const resp = await fetch(`/api/workspaces/${workspaceId}/delete-stream`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
  });
  if (!resp.ok || !resp.body) {
    const data = await resp.json().catch(() => ({}));
    throw new Error(
      typeof data?.detail === "string"
        ? data.detail
        : `Workspace removal failed (HTTP ${resp.status})`
    );
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      const line = part.trim();
      if (!line.startsWith("data:")) continue;
      const rawJson = line.slice(5).trim();
      if (!rawJson) continue;
      const parsed = JSON.parse(rawJson) as DeleteProgressEvent;
      onProgress(parsed);
      if (parsed.phase === "error" || parsed.error) {
        throw new Error(parsed.error || parsed.message || "Workspace removal failed.");
      }
    }
  }
}

export async function runQueryApi(params: {
  workspace_id: number;
  query: string;
  mode: "ask" | "search";
  model_name: string;
  top_k: number;
  filters?: SearchFilters | null;
  session_id?: number | null;
}): Promise<AnswerResponse> {
  return jsonRequest("/api/query", {
    method: "POST",
    body: JSON.stringify(params),
  });
}

export async function runQueryStreamApi(
  params: {
    workspace_id: number;
    query: string;
    mode: "ask" | "search";
    model_name: string;
    top_k: number;
    filters?: SearchFilters | null;
    session_id?: number | null;
  },
  onEvent: (event: QueryStreamEvent) => void
): Promise<void> {
  const resp = await fetch("/api/query/stream", {
    method: "POST",
    headers: authHeaders(),
    body: JSON.stringify(params),
  });
  if (!resp.ok || !resp.body) {
    const data = await resp.json().catch(() => ({}));
    throw new Error(
      typeof data?.detail === "string"
        ? data.detail
        : `Query failed (HTTP ${resp.status})`
    );
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      const line = part.trim();
      if (!line.startsWith("data:")) continue;
      const rawJson = line.slice(5).trim();
      if (!rawJson) continue;
      const parsed = JSON.parse(rawJson) as QueryStreamEvent;
      onEvent(parsed);
      if (parsed.type === "error") {
        throw new Error(parsed.error || "Streaming error");
      }
    }
  }
}

export async function openOriginalFileApi(
  workspaceId: number,
  filePath: string
): Promise<{ ok: boolean; message: string }> {
  return jsonRequest("/api/open-file", {
    method: "POST",
    body: JSON.stringify({ workspace_id: workspaceId, file_path: filePath }),
  });
}

export async function pickFolderNative(
  initialDir?: string
): Promise<{ folderPath: string | null; error: string | null }> {
  // Prefer pywebview's window-owned native Windows Explorer dialog when running as desktop app
  if (window.pywebview?.api?.pick_folder) {
    try {
      const selected = await window.pywebview.api.pick_folder(initialDir || "");
      return { folderPath: selected || null, error: null };
    } catch (err) {
      return { folderPath: null, error: String(err) };
    }
  }
  // Fallback to FastAPI native Windows COM dialog when running in a browser during dev
  const data = await jsonRequest<{ folder_path: string | null; error: string | null }>(
    "/api/pick-folder",
    {
      method: "POST",
      body: JSON.stringify({ initial_dir: initialDir || null }),
    }
  );
  return { folderPath: data.folder_path, error: data.error };
}

export async function fetchSetupStatus(): Promise<SetupStatus> {
  return jsonRequest("/api/setup/status");
}

export async function fetchStorageStatusApi(): Promise<StorageStatus> {
  return jsonRequest("/api/storage/status");
}

export async function moveStorageApi(
  targetDir: string,
  moveExisting = true
): Promise<{ ok: boolean; message: string; storage: StorageStatus }> {
  return jsonRequest("/api/storage/move", {
    method: "POST",
    body: JSON.stringify({ target_dir: targetDir, move_existing: moveExisting }),
  });
}

export async function clearSetupPlanApi(): Promise<void> {
  await jsonRequest("/api/setup/clear-plan", { method: "POST" });
}

export async function startOllamaApi(): Promise<{ ok: boolean; message: string }> {
  return jsonRequest("/api/setup/start-ollama", { method: "POST" });
}

export async function installOllamaApi(): Promise<{
  ok: boolean;
  message: string;
  ollama_running: boolean;
}> {
  return jsonRequest("/api/setup/install-ollama", { method: "POST" });
}

export async function installOllamaStreamApi(
  onProgress: (event: PullProgressEvent) => void,
  options?: { ollamaDir?: string; modelsDir?: string }
): Promise<void> {
  const resp = await fetch("/api/setup/install-ollama-stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      ollama_dir: options?.ollamaDir || null,
      models_dir: options?.modelsDir || null,
    }),
  });
  if (!resp.ok || !resp.body) {
    const data = await resp.json().catch(() => ({}));
    throw new Error(
      typeof data?.detail === "string"
        ? data.detail
        : `Ollama installation failed (HTTP ${resp.status})`
    );
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      const line = part.trim();
      if (!line.startsWith("data:")) continue;
      const rawJson = line.slice(5).trim();
      if (!rawJson) continue;
      const parsed = JSON.parse(rawJson) as PullProgressEvent;
      onProgress(parsed);
      if (parsed.error) {
        throw new Error(parsed.error);
      }
    }
  }
}

export async function updateAIStorageApi(params: {
  ollama_dir?: string | null;
  models_dir?: string | null;
}): Promise<{ ok: boolean; message: string; ollama_install_dir: string; ollama_models_dir: string }> {
  return jsonRequest("/api/setup/ai-storage", {
    method: "POST",
    body: JSON.stringify(params),
  });
}

export async function pullModelStreamApi(
  model: string,
  onProgress: (event: PullProgressEvent) => void
): Promise<void> {
  const resp = await fetch("/api/setup/pull-model", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ model }),
  });
  if (!resp.ok || !resp.body) {
    throw new Error(`Model download failed (HTTP ${resp.status})`);
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      const line = part.trim();
      if (!line.startsWith("data:")) continue;
      const rawJson = line.slice(5).trim();
      if (!rawJson) continue;
      const parsed = JSON.parse(rawJson) as PullProgressEvent;
      onProgress(parsed);
      if (parsed.error) {
        throw new Error(parsed.error);
      }
    }
  }
}

export async function fetchOcrStatusApi(): Promise<OcrStatus> {
  return jsonRequest("/api/ocr/status");
}

export async function saveOcrLanguagesApi(
  languages: string[]
): Promise<{ ok: boolean; selected_languages: string[]; ocr: OcrStatus }> {
  return jsonRequest("/api/ocr/languages", {
    method: "POST",
    body: JSON.stringify({ languages }),
  });
}

export async function installOcrStreamApi(
  languages: string[],
  onProgress: (event: PullProgressEvent) => void
): Promise<void> {
  const resp = await fetch("/api/ocr/install-stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ languages }),
  });
  if (!resp.ok || !resp.body) {
    const data = await resp.json().catch(() => ({}));
    throw new Error(
      typeof data?.detail === "string"
        ? data.detail
        : `OCR setup failed (HTTP ${resp.status})`
    );
  }

  const reader = resp.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    const parts = buffer.split("\n\n");
    buffer = parts.pop() ?? "";
    for (const part of parts) {
      const line = part.trim();
      if (!line.startsWith("data:")) continue;
      const rawJson = line.slice(5).trim();
      if (!rawJson) continue;
      const parsed = JSON.parse(rawJson) as PullProgressEvent;
      onProgress(parsed);
      if (parsed.error) {
        throw new Error(parsed.error);
      }
    }
  }
}

export async function startWorkspaceOcrApi(
  workspaceId: number,
  languages?: string[]
): Promise<{ job: OcrJobStatus }> {
  return jsonRequest(`/api/workspaces/${workspaceId}/ocr/start`, {
    method: "POST",
    body: JSON.stringify({ languages: languages ?? null }),
  });
}

export async function cancelWorkspaceOcrApi(
  workspaceId: number
): Promise<{ job: OcrJobStatus }> {
  return jsonRequest(`/api/workspaces/${workspaceId}/ocr/cancel`, {
    method: "POST",
  });
}

export async function fetchWorkspaceOcrStatusApi(
  workspaceId: number
): Promise<{ job: OcrJobStatus; workspace: WorkspaceItem }> {
  return jsonRequest(`/api/workspaces/${workspaceId}/ocr-status`);
}

export async function fetchFilterOptionsApi(
  workspaceId: number
): Promise<WorkspaceFilterOptions> {
  return jsonRequest(`/api/workspaces/${workspaceId}/filter-options`);
}

export async function fetchVectorStatusApi(
  workspaceId: number
): Promise<{ job: VectorJobStatus; stats: VectorStoreStats }> {
  return jsonRequest(`/api/workspaces/${workspaceId}/vectors/status`);
}

export async function startVectorBuildApi(
  workspaceId: number,
  embedModel?: string
): Promise<{ job: VectorJobStatus }> {
  return jsonRequest(`/api/workspaces/${workspaceId}/vectors/start`, {
    method: "POST",
    body: JSON.stringify({ embed_model: embedModel ?? null }),
  });
}

export async function cancelVectorBuildApi(
  workspaceId: number
): Promise<{ job: VectorJobStatus }> {
  return jsonRequest(`/api/workspaces/${workspaceId}/vectors/cancel`, {
    method: "POST",
  });
}

export async function fetchChatSessionsApi(
  workspaceId: number
): Promise<ChatSessionItem[]> {
  const data = await jsonRequest<{ sessions: ChatSessionItem[] }>(
    `/api/workspaces/${workspaceId}/chats`
  );
  return data.sessions;
}

export async function createChatSessionApi(
  workspaceId: number,
  title = "New Chat"
): Promise<ChatSessionItem> {
  const data = await jsonRequest<{ session: ChatSessionItem }>(
    `/api/workspaces/${workspaceId}/chats`,
    {
      method: "POST",
      body: JSON.stringify({ title }),
    }
  );
  return data.session;
}

export async function fetchChatDetailApi(
  sessionId: number
): Promise<{ session: ChatSessionItem; messages: ChatMessageItem[] }> {
  return jsonRequest(`/api/chats/${sessionId}`);
}

export async function deleteChatSessionApi(sessionId: number): Promise<void> {
  await jsonRequest(`/api/chats/${sessionId}`, { method: "DELETE" });
}

export async function fetchFilePreviewApi(
  workspaceId: number,
  filePath: string,
  options?: { passageId?: number; page?: number }
): Promise<FilePreviewPayload> {
  const params = new URLSearchParams({ file_path: filePath });
  if (options?.passageId !== undefined) params.set("passage_id", String(options.passageId));
  if (options?.page !== undefined) params.set("page", String(options.page));
  return jsonRequest(`/api/workspaces/${workspaceId}/preview/file?${params.toString()}`);
}

export function getPdfPagePreviewUrl(
  workspaceId: number,
  filePath: string,
  page: number
): string {
  const params = new URLSearchParams({ file_path: filePath, page: String(page) });
  if (_sessionLockToken) params.set("token", _sessionLockToken);
  return `/api/workspaces/${workspaceId}/preview/pdf-page?${params.toString()}`;
}

export function getImagePreviewUrl(
  workspaceId: number,
  filePath: string,
  page: number
): string {
  const params = new URLSearchParams({ file_path: filePath, page: String(page) });
  if (_sessionLockToken) params.set("token", _sessionLockToken);
  return `/api/workspaces/${workspaceId}/preview/image?${params.toString()}`;
}

export async function fetchTimelineApi(
  workspaceId: number,
  options?: { topic?: string; dateFrom?: string; dateTo?: string; limit?: number }
): Promise<TimelineResponse> {
  const params = new URLSearchParams();
  if (options?.topic?.trim()) params.set("topic", options.topic.trim());
  if (options?.dateFrom?.trim()) params.set("date_from", options.dateFrom.trim());
  if (options?.dateTo?.trim()) params.set("date_to", options.dateTo.trim());
  if (options?.limit) params.set("limit", String(options.limit));
  const qs = params.toString();
  return jsonRequest(`/api/workspaces/${workspaceId}/intelligence/timeline${qs ? `?${qs}` : ""}`);
}

export async function compareFilesApi(
  workspaceId: number,
  payload: { file_id_a: number; file_id_b: number; focus_topic?: string; model_name?: string }
): Promise<CompareResponse> {
  return jsonRequest(`/api/workspaces/${workspaceId}/intelligence/compare`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function fetchDuplicatesApi(workspaceId: number): Promise<DuplicatesResponse> {
  return jsonRequest(`/api/workspaces/${workspaceId}/intelligence/duplicates`);
}

export async function fetchDecisionsApi(
  workspaceId: number,
  options?: { topic?: string; limit?: number }
): Promise<DecisionsResponse> {
  const params = new URLSearchParams();
  if (options?.topic?.trim()) params.set("topic", options.topic.trim());
  if (options?.limit) params.set("limit", String(options.limit));
  const qs = params.toString();
  return jsonRequest(`/api/workspaces/${workspaceId}/intelligence/decisions${qs ? `?${qs}` : ""}`);
}

export async function fetchDashboardApi(workspaceId: number): Promise<DashboardData> {
  return jsonRequest(`/api/workspaces/${workspaceId}/dashboard`);
}

export async function configureAutoSyncApi(
  workspaceId: number,
  enabled: boolean,
  intervalSeconds = 30
): Promise<AutoSyncStatus> {
  return jsonRequest(`/api/workspaces/${workspaceId}/auto-sync`, {
    method: "POST",
    body: JSON.stringify({ enabled, interval_seconds: intervalSeconds }),
  });
}

export async function checkAutoSyncNowApi(
  workspaceId: number
): Promise<AutoSyncStatus & { triggered: boolean }> {
  return jsonRequest(`/api/workspaces/${workspaceId}/auto-sync/check-now`, { method: "POST" });
}

export async function fetchSecurityStatusApi(): Promise<SecurityStatus> {
  return jsonRequest("/api/security/status");
}

export async function setPasswordApi(
  newPassword: string,
  currentPassword?: string
): Promise<{ ok: boolean; token: string; security: SecurityStatus }> {
  return jsonRequest("/api/security/set-password", {
    method: "POST",
    body: JSON.stringify({ new_password: newPassword, current_password: currentPassword || null }),
  });
}

export async function unlockAppApi(
  password: string
): Promise<{ ok: boolean; token: string; security: SecurityStatus }> {
  return jsonRequest("/api/security/unlock", {
    method: "POST",
    body: JSON.stringify({ password }),
  });
}

export async function lockAppApi(): Promise<{ ok: boolean; security: SecurityStatus }> {
  return jsonRequest("/api/security/lock", { method: "POST" });
}

export async function disablePasswordApi(
  currentPassword: string
): Promise<{ ok: boolean; security: SecurityStatus }> {
  return jsonRequest("/api/security/disable", {
    method: "POST",
    body: JSON.stringify({ current_password: currentPassword }),
  });
}

export async function exportBackupApi(
  targetDir?: string,
  filename?: string
): Promise<{ ok: boolean; backup_path: string; filename: string; size_mb: number }> {
  return jsonRequest("/api/backup/export", {
    method: "POST",
    body: JSON.stringify({ target_dir: targetDir || null, filename: filename || null }),
  });
}

export async function listBackupsApi(
  folder?: string
): Promise<{ folder: string; backups: BackupEntry[] }> {
  const qs = folder?.trim() ? `?folder=${encodeURIComponent(folder.trim())}` : "";
  return jsonRequest(`/api/backup/list${qs}`);
}

export async function restoreBackupApi(
  backupPath: string
): Promise<{ ok: boolean; restored_from: string; workspace_count: number }> {
  return jsonRequest("/api/backup/restore", {
    method: "POST",
    body: JSON.stringify({ backup_path: backupPath }),
  });
}

export async function fetchVoiceStatusApi(): Promise<VoiceStatus> {
  return jsonRequest("/api/voice/status");
}

export async function transcribeVoiceApi(
  audioWavBase64: string,
  language: "auto" | "en" | "hi" = "auto"
): Promise<{ ok: boolean; text: string; language: string; engine: string }> {
  return jsonRequest("/api/voice/transcribe", {
    method: "POST",
    body: JSON.stringify({ audio_wav_base64: audioWavBase64, language }),
  });
}

export async function synthesizeSpeechBlobApi(
  text: string,
  language: "auto" | "en" | "hi" = "auto",
  rate = 0
): Promise<Blob> {
  const resp = await fetch("/api/voice/speak", {
    method: "POST",
    headers: authHeaders(),
    body: JSON.stringify({ text, language, rate }),
  });
  if (!resp.ok) {
    const data = await resp.json().catch(() => ({}));
    throw new Error(
      typeof data?.detail === "string"
        ? data.detail
        : `Speech synthesis failed (HTTP ${resp.status})`
    );
  }
  return await resp.blob();
}
