import type {
  AnswerResponse,
  DeleteProgressEvent,
  IndexedFileItem,
  IndexJobStatus,
  PullProgressEvent,
  QueryStreamEvent,
  RefreshSummary,
  SetupStatus,
  StorageStatus,
  WorkspaceCounts,
  WorkspaceItem,
} from "./types";

async function jsonRequest<T>(url: string, init?: RequestInit): Promise<T> {
  const resp = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
    ...init,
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
  },
  onEvent: (event: QueryStreamEvent) => void
): Promise<void> {
  const resp = await fetch("/api/query/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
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
