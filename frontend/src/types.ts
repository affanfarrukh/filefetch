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
  doc_date?: string | null;
  email_sender?: string | null;
  email_recipient?: string | null;
  email_subject?: string | null;
  email_timestamp?: string | null;
  ocr_confidence?: number | null;
  ocr_used?: boolean;
}

export interface OcrLanguageItem {
  code: string;
  label: string;
  installed: boolean;
  selected: boolean;
}

export interface OcrStatus {
  available: boolean;
  active_engine: "tesseract" | "windows_ocr" | "none";
  tesseract_installed: boolean;
  tesseract_executable: string | null;
  tessdata_dir: string;
  installed_tesseract_languages: string[];
  windows_ocr_languages: { code: string; label: string }[];
  selected_languages: string[];
  language_catalog: OcrLanguageItem[];
}

export interface OcrJobStatus {
  workspace_id: number;
  running: boolean;
  phase: "idle" | "running" | "embedding" | "cancelling" | "cancelled" | "done" | "error";
  processed: number;
  total_files: number;
  indexed: number;
  skipped: number;
  failed: number;
  current_file: string;
  detail: string;
  percent: number;
  cancelled: boolean;
  error: string | null;
  summary: {
    workspace_id: number;
    total_files: number;
    processed: number;
    indexed: number;
    skipped: number;
    failed: number;
    cancelled: boolean;
    errors: string[];
  } | null;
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

export interface SearchFilters {
  date_from?: string | null;
  date_to?: string | null;
  extensions?: string[] | null;
  folder_prefix?: string | null;
  sender?: string | null;
  ocr_only?: boolean;
}

export interface WorkspaceFilterOptions {
  extensions: string[];
  folders: string[];
  senders: string[];
  min_date: string | null;
  max_date: string | null;
  ocr_file_count: number;
}

export interface VectorStoreStats {
  model_name: string | null;
  total_passages: number;
  embedded_passages: number;
  missing_passages: number;
  coverage_percent: number;
  ready: boolean;
  backend: string;
  disk_mb: number;
  dim: number;
}

export interface VectorJobStatus {
  workspace_id: number;
  running: boolean;
  phase: "idle" | "running" | "cancelling" | "cancelled" | "done" | "error";
  embedded: number;
  total_missing: number;
  percent: number;
  detail: string;
  cancelled: boolean;
  error: string | null;
  summary: {
    workspace_id: number;
    model_name: string;
    embedded: number;
    total_passages: number;
    embedded_passages: number;
    cancelled: boolean;
  } | null;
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
  confidence?: "high" | "medium" | "low" | "unverified" | null;
  confidence_reason?: string | null;
  rewritten_query?: string | null;
}

export interface ChatSessionItem {
  id: number;
  workspace_id: number;
  title: string;
  created_at: string;
  updated_at: string;
  message_count: number;
}

export interface ChatMessageItem {
  id: number;
  session_id: number;
  role: "user" | "assistant";
  content: string;
  mode: "ask" | "search";
  status: string | null;
  answer_payload: AnswerResponse | null;
  created_at: string;
}

export interface FilePreviewPassage {
  passage_id: number;
  chunk_index: number;
  location: string;
  content: string;
  metadata: Record<string, unknown>;
  highlighted: boolean;
}

export interface FilePreviewPayload {
  preview_kind: "pdf" | "image" | "email" | "spreadsheet" | "document";
  file_path: string;
  filename: string;
  relative_path: string;
  extension: string;
  total_pages: number;
  initial_page: number;
  doc_date: string | null;
  email_sender: string | null;
  email_recipient: string | null;
  email_subject: string | null;
  email_timestamp: string | null;
  ocr_used: boolean;
  ocr_confidence: number | null;
  passages: FilePreviewPassage[];
}

export interface TimelineEventItem {
  event_date: string;
  date_source: "passage_date" | "email_timestamp" | "doc_date";
  event_type: "approval" | "decision" | "meeting" | "email" | "action_item" | "document";
  snippet: string;
  passage_id: number;
  file_id: number;
  file_path: string;
  relative_path: string;
  filename: string;
  extension: string;
  location: string;
  page?: number | null;
  email_sender?: string | null;
  email_subject?: string | null;
  email_timestamp?: string | null;
  ocr_used: boolean;
  ocr_confidence?: number | null;
}

export interface TimelineResponse {
  workspace_id: number;
  topic: string | null;
  total_events: number;
  distinct_files: number;
  earliest_date: string | null;
  latest_date: string | null;
  events: TimelineEventItem[];
}

export interface CompareDiscrepancy {
  category: "date" | "amount" | "reference";
  severity: "high" | "medium" | "low";
  summary: string;
  only_in_a: { value: string; location: string }[];
  only_in_b: { value: string; location: string }[];
  shared: string[];
}

export interface CompareFileSummary {
  id: number;
  filename: string;
  relative_path: string;
  file_path: string;
  extension: string;
  doc_date: string | null;
  email_timestamp: string | null;
  passage_count: number;
  dates: string[];
  amounts: string[];
  reference_codes: string[];
  decisions: { passage_id: number; location: string; excerpt: string }[];
}

export interface CompareResponse {
  workspace_id: number;
  focus_topic: string | null;
  file_a: CompareFileSummary;
  file_b: CompareFileSummary;
  lexical_overlap_percent: number;
  shared_dates: string[];
  shared_amounts: string[];
  shared_reference_codes: string[];
  discrepancies: CompareDiscrepancy[];
  ai_summary: string | null;
}

export interface DuplicateFileRef {
  id: number;
  file_path: string;
  relative_path: string;
  filename: string;
  extension: string;
  size_bytes: number;
  doc_date: string | null;
  email_subject: string | null;
  email_timestamp: string | null;
}

export interface DuplicatesResponse {
  workspace_id: number;
  exact_duplicate_groups: {
    content_hash: string;
    count: number;
    size_bytes: number;
    files: DuplicateFileRef[];
  }[];
  duplicate_file_count: number;
  reclaimable_mb: number;
  related_clusters: {
    label: string;
    reason: string;
    count: number;
    files: DuplicateFileRef[];
  }[];
}

export interface DecisionActionItem {
  kind: "approval" | "decision" | "action_item" | "meeting";
  date: string | null;
  actor: string | null;
  excerpt: string;
  passage_id: number;
  file_id: number;
  file_path: string;
  relative_path: string;
  filename: string;
  extension: string;
  location: string;
  page?: number | null;
}

export interface DecisionsResponse {
  workspace_id: number;
  topic: string | null;
  total: number;
  counts: { approval: number; decision: number; action_item: number; meeting: number };
  items: DecisionActionItem[];
}

export interface AutoSyncStatus {
  workspace_id: number;
  enabled: boolean;
  interval_seconds: number;
  last_check_at: string | null;
  last_auto_sync_at: string | null;
  last_changes_detected: number;
  last_error: string | null;
}

export interface DashboardData {
  workspace: {
    id: number;
    name: string;
    folder_path: string;
    last_indexed_at: string | null;
    folder_exists: boolean;
  };
  counts: WorkspaceCounts;
  total_folders_scanned: number;
  indexed_storage_bytes: number;
  indexed_storage_mb: number;
  indexed_storage_gb: number;
  total_storage_bytes: number;
  total_storage_mb: number;
  ocr_completed_files: number;
  avg_ocr_confidence: number | null;
  low_ocr_confidence_files: number;
  earliest_doc_date: string | null;
  latest_doc_date: string | null;
  chat_sessions_count: number;
  by_extension: {
    extension: string;
    file_count: number;
    size_mb: number;
    passages: number;
  }[];
  issues: {
    id: number;
    relative_path: string;
    filename: string;
    extension: string;
    status: "failed" | "skipped" | "needs_ocr";
    status_message: string;
    indexed_at: string;
  }[];
  auto_sync: AutoSyncStatus;
  vector_stats: VectorStoreStats;
}

export interface SecurityStatus {
  password_enabled: boolean;
  locked: boolean;
  unlocked: boolean;
}

export interface BackupEntry {
  backup_path: string;
  filename: string;
  size_mb: number;
  created_at: string | null;
  workspace_count: number;
}

export interface VoiceStatus {
  stt_available: boolean;
  stt_engine: "faster_whisper" | "whisper_cli" | "windows_speech" | "none";
  tts_available: boolean;
  tts_engine: "piper" | "windows_sapi" | "none";
  hindi_stt_ready: boolean;
  hindi_tts_ready: boolean;
  windows_tts_voices: { culture: string; name: string }[];
  windows_stt_recognizers: { culture: string; label: string }[];
  voice_dir: string;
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
