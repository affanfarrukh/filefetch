export interface WorkspaceCounts {
  indexed: number;
  skipped: number;
  needs_ocr: number;
  failed: number;
  total_files: number;
  total_passages: number;
}

export interface WorkspaceItem {
  id: number;
  name: string;
  folder_path: string;
  created_at: string;
  last_indexed_at: string | null;
  folder_exists: boolean;
  counts: WorkspaceCounts;
}

export interface IndexedFileItem {
  id: number;
  workspace_id: number;
  file_path: string;
  relative_path: string;
  filename: string;
  extension: string;
  size_bytes: number;
  mtime_ns: number;
  content_hash: string | null;
  status: "indexed" | "skipped" | "needs_ocr" | "failed";
  status_message: string;
  passage_count: number;
  indexed_at: string;
}

export interface RefreshSummary {
  workspace_id: number;
  scanned: number;
  indexed: number;
  unchanged: number;
  skipped: number;
  needs_ocr: number;
  failed: number;
  removed: number;
  cancelled?: boolean;
  errors: string[];
}

export interface IndexJobStatus {
  workspace_id: number;
  running: boolean;
  phase: "idle" | "scanning" | "indexing" | "embedding" | "cancelling" | "cancelled" | "done" | "error";
  scanned: number;
  total_files: number;
  indexed: number;
  unchanged: number;
  skipped: number;
  needs_ocr: number;
  failed: number;
  removed: number;
  current_file: string;
  percent: number;
  cancelled: boolean;
  error: string | null;
  summary: RefreshSummary | null;
}

export interface SearchResultItem {
  passage_id: number;
  source_id: string;
  workspace_id: number;
  file_id: number;
  file_path: string;
  relative_path: string;
  filename: string;
  extension: string;
  location: string;
  content: string;
  score: number;
  metadata: Record<string, unknown>;
}

export interface AnswerResponse {
  mode: "ask" | "search";
  status:
    | "answered"
    | "unverifiable"
    | "calculation_outside_mvp"
    | "citation_failed"
    | "ollama_unavailable"
    | "search_only"
    | "no_evidence";
  answer: string | null;
  citations_valid: boolean;
  cited_source_ids: string[];
  results: SearchResultItem[];
  notice: string | null;
  hybrid_used?: boolean;
  hybrid_mode?: "full" | "rerank" | "fts5";
  embedding_model?: string | null;
}

export interface QueryStreamEvent {
  type: "sources" | "token" | "status" | "final" | "error";
  mode?: "ask" | "search";
  results?: SearchResultItem[];
  hybrid_used?: boolean;
  hybrid_mode?: "full" | "rerank" | "fts5";
  embedding_model?: string | null;
  text?: string;
  message?: string;
  result?: AnswerResponse;
  error?: string;
}

export interface ModelDetail {
  name: string;
  size_gb: number;
  parameter_size: string;
  family: string;
}

export interface RecommendedModel {
  name: string;
  label: string;
  kind?: "chat" | "embedding";
  approx_size_gb: number;
  min_ram_gb: number;
  min_free_ram_gb: number;
  recommended_default: boolean;
  description: string;
  installed: boolean;
  fits_current_ram: boolean;
}

export interface PendingSetupPlan {
  install_ollama: boolean;
  models: string[];
  pending: boolean;
  ollama_dir?: string | null;
  ollama_models_dir?: string | null;
}

export interface SetupStatus {
  ollama_installed: boolean;
  ollama_executable: string | null;
  ollama_install_dir?: string;
  ollama_models_dir?: string;
  ollama_models_free_gb?: number;
  ollama_running: boolean;
  ollama_error: string | null;
  installed_models: string[];
  all_installed_models?: string[];
  model_details: ModelDetail[];
  embedding_model?: string | null;
  hybrid_search_ready?: boolean;
  system_ram_gb: number;
  available_ram_gb: number;
  recommended_models: RecommendedModel[];
  pending_plan: PendingSetupPlan | null;
  needs_first_run_setup: boolean;
}

export interface PullProgressEvent {
  phase?: string;
  status?: string;
  completed?: number;
  total?: number;
  percent?: number | null;
  error?: string;
}

export interface DeleteProgressEvent {
  phase: "preparing" | "deleting_passages" | "deleting_metadata" | "reclaiming" | "done" | "error";
  deleted_passages: number;
  total_passages: number;
  percent: number;
  message: string;
  error?: string;
}

export interface DriveInfo {
  drive: string;
  suggested_path: string;
  free_gb: number;
  total_gb: number;
}

export interface StorageStatus {
  index_dir: string;
  db_path: string;
  db_size_mb: number;
  free_space_gb: number;
  total_space_gb: number;
  low_disk_space: boolean;
  is_custom_location: boolean;
  drives: DriveInfo[];
}

declare global {
  interface Window {
    pywebview?: {
      api?: {
        pick_folder: (initialDir?: string) => Promise<string | null>;
      };
    };
  }
}
