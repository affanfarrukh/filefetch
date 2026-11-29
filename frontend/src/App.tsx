import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  cancelRefreshAsyncApi,
  cancelVectorBuildApi,
  cancelWorkspaceOcrApi,
  checkAutoSyncNowApi,
  clearSetupPlanApi,
  compareFilesApi,
  configureAutoSyncApi,
  createChatSessionApi,
  createWorkspaceAsync,
  deleteChatSessionApi,
  deleteWorkspaceStreamApi,
  disablePasswordApi,
  exportBackupApi,
  fetchChatDetailApi,
  fetchChatSessionsApi,
  fetchDashboardApi,
  fetchDecisionsApi,
  fetchDuplicatesApi,
  fetchFilePreviewApi,
  fetchFilterOptionsApi,
  fetchIndexStatusApi,
  fetchOcrStatusApi,
  fetchSecurityStatusApi,
  fetchSetupStatus,
  fetchStorageStatusApi,
  fetchTimelineApi,
  fetchVectorStatusApi,
  fetchVoiceStatusApi,
  fetchWorkspaceFiles,
  fetchWorkspaceOcrStatusApi,
  fetchWorkspaces,
  getImagePreviewUrl,
  getPdfPagePreviewUrl,
  installOcrStreamApi,
  installOllamaStreamApi,
  listBackupsApi,
  lockAppApi,
  moveStorageApi,
  openOriginalFileApi,
  pickFolderNative,
  pullModelStreamApi,
  restoreBackupApi,
  runQueryStreamApi,
  saveOcrLanguagesApi,
  setPasswordApi,
  setSessionLockToken,
  startOllamaApi,
  startRefreshAsyncApi,
  startVectorBuildApi,
  startWorkspaceOcrApi,
  synthesizeSpeechBlobApi,
  transcribeVoiceApi,
  unlockAppApi,
  updateAIStorageApi,
} from "./api";
import { startWavRecording, type ActiveWavRecording } from "./voiceRecorder";
import type {
  AnswerResponse,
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
  RefreshSummary,
  SearchFilters,
  SearchResultItem,
  SecurityStatus,
  SetupStatus,
  StorageStatus,
  TimelineResponse,
  VectorJobStatus,
  VectorStoreStats,
  VoiceStatus,
  WorkspaceFilterOptions,
  WorkspaceItem,
} from "./types";

function escapeRegex(s: string): string {
  return s.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

function extractHighlightTerms(query: string): string[] {
  const terms: string[] = [];
  const phraseMatches = query.match(/"([^"]+)"/g) ?? [];
  for (const m of phraseMatches) {
    const cleaned = m.slice(1, -1).trim();
    if (cleaned.length >= 2) terms.push(cleaned);
  }
  const rest = query.replace(/"[^"]*"/g, " ");
  const tokenMatches = rest.match(/[A-Za-z0-9]+(?:[-_.][A-Za-z0-9]+)*/g) ?? [];
  const stop = new Set([
    "the", "and", "for", "with", "that", "this", "from", "what", "when", "where",
    "which", "does", "have", "about", "into", "your", "are", "was", "were",
  ]);
  for (const tok of tokenMatches) {
    if (tok.length >= 2 && !stop.has(tok.toLowerCase())) {
      terms.push(tok);
    }
  }
  return Array.from(new Set(terms)).sort((a, b) => b.length - a.length).slice(0, 12);
}

function HighlightedExcerpt({ text, query }: { text: string; query: string }) {
  const terms = useMemo(() => extractHighlightTerms(query), [query]);
  if (terms.length === 0) return <>{text}</>;
  const regex = new RegExp(`(${terms.map(escapeRegex).join("|")})`, "gi");
  const parts = text.split(regex);
  return (
    <>
      {parts.map((part, idx) =>
        idx % 2 === 1 ? <mark key={idx}>{part}</mark> : <React.Fragment key={idx}>{part}</React.Fragment>
      )}
    </>
  );
}

function AnswerWithClickableCitations({
  text,
  validIds,
  onJump,
}: {
  text: string;
  validIds: Set<string>;
  onJump: (sourceId: string) => void;
}) {
  const regex = /(\[S\d+(?:\s*[,;]\s*S\d+)*\])/g;
  const parts = text.split(regex);

  return (
    <div className="answer-body">
      {parts.map((part, idx) => {
        if (idx % 2 === 1 && part.startsWith("[") && part.endsWith("]")) {
          const ids = part.match(/S\d+/g) ?? [];
          return (
            <React.Fragment key={idx}>
              {ids.map((sid) =>
                validIds.has(sid) ? (
                  <button
                    key={`${idx}-${sid}`}
                    type="button"
                    className="cite-chip"
                    onClick={() => onJump(sid)}
                    title={`Jump to supporting source ${sid}`}
                  >
                    {sid}
                  </button>
                ) : (
                  <span key={`${idx}-${sid}`}>[{sid}]</span>
                )
              )}
            </React.Fragment>
          );
        }
        return <React.Fragment key={idx}>{part}</React.Fragment>;
      })}
    </div>
  );
}

function formatBytes(bytes?: number): string {
  if (!bytes || bytes <= 0) return "";
  const gb = bytes / (1024 ** 3);
  if (gb >= 1) return `${gb.toFixed(2)} GB`;
  const mb = bytes / (1024 ** 2);
  return `${mb.toFixed(0)} MB`;
}

export default function App() {
  const [workspaces, setWorkspaces] = useState<WorkspaceItem[]>([]);
  const [activeWsId, setActiveWsId] = useState<number | null>(null);
  const [setupStatus, setSetupStatus] = useState<SetupStatus | null>(null);

  // Add workspace form state
  const [showAddWs, setShowAddWs] = useState(false);
  const [newWsName, setNewWsName] = useState("");
  const [newWsPath, setNewWsPath] = useState("");
  const [creatingWs, setCreatingWs] = useState(false);
  const [wsFormError, setWsFormError] = useState<string | null>(null);

  // Indexing & files state
  const [refreshing, setRefreshing] = useState(false);
  const [indexJob, setIndexJob] = useState<IndexJobStatus | null>(null);
  const [lastRefreshSummary, setLastRefreshSummary] = useState<RefreshSummary | null>(null);
  const [showFilesModal, setShowFilesModal] = useState(false);
  const [showDeleteModal, setShowDeleteModal] = useState(false);
  const [deletingWs, setDeletingWs] = useState(false);
  const [deleteProgress, setDeleteProgress] = useState<DeleteProgressEvent | null>(null);
  const [workspaceFiles, setWorkspaceFiles] = useState<IndexedFileItem[]>([]);
  const [fileFilter, setFileFilter] = useState("");
  const [loadingFiles, setLoadingFiles] = useState(false);

  // Query state
  const [mode, setMode] = useState<"ask" | "search">("ask");
  const [topK, setTopK] = useState(6);
  const [queryText, setQueryText] = useState("");
  const [submittedQuery, setSubmittedQuery] = useState("");
  const [querying, setQuerying] = useState(false);
  const [queryElapsedSec, setQueryElapsedSec] = useState(0);
  const [streamingText, setStreamingText] = useState("");
  const [streamingStatus, setStreamingStatus] = useState<string | null>(null);
  const [streamingSources, setStreamingSources] = useState<SearchResultItem[]>([]);
  const [streamingHybrid, setStreamingHybrid] = useState(false);
  const [result, setResult] = useState<AnswerResponse | null>(null);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [flashedSourceId, setFlashedSourceId] = useState<string | null>(null);

  // Model & setup manager state
  const [selectedModel, setSelectedModel] = useState("");
  const [customModel, setCustomModel] = useState("");
  const [showSetupModal, setShowSetupModal] = useState(false);
  const [setupDismissed, setSetupDismissed] = useState(false);
  const [installingOllama, setInstallingOllama] = useState(false);
  const [startingOllama, setStartingOllama] = useState(false);
  const [pullingModel, setPullingModel] = useState<string | null>(null);
  const [pullProgress, setPullProgress] = useState<PullProgressEvent | null>(null);
  const [planQueueInfo, setPlanQueueInfo] = useState<string | null>(null);
  const [customPullName, setCustomPullName] = useState("");
  const [setupFeedback, setSetupFeedback] = useState<string | null>(null);
  const [ollamaDirInput, setOllamaDirInput] = useState("");
  const [modelsDirInput, setModelsDirInput] = useState("");
  const [savingAiStorage, setSavingAiStorage] = useState(false);
  const autoPlanRanRef = useRef(false);

  // Index storage location state
  const [storageStatus, setStorageStatus] = useState<StorageStatus | null>(null);
  const [showStorageModal, setShowStorageModal] = useState(false);
  const [targetStorageDir, setTargetStorageDir] = useState("");
  const [moveExistingIndex, setMoveExistingIndex] = useState(true);
  const [movingStorage, setMovingStorage] = useState(false);
  const [storageError, setStorageError] = useState<string | null>(null);

  // Offline OCR & language packs state
  const [ocrStatus, setOcrStatus] = useState<OcrStatus | null>(null);
  const [ocrRunning, setOcrRunning] = useState(false);
  const [ocrJob, setOcrJob] = useState<OcrJobStatus | null>(null);
  const [showOcrModal, setShowOcrModal] = useState(false);
  const [selectedOcrLangs, setSelectedOcrLangs] = useState<string[]>(["eng", "hin"]);
  const [savingOcrLangs, setSavingOcrLangs] = useState(false);
  const [installingOcr, setInstallingOcr] = useState(false);
  const [ocrInstallProgress, setOcrInstallProgress] = useState<PullProgressEvent | null>(null);
  const [ocrFeedback, setOcrFeedback] = useState<string | null>(null);

  // Phase 2: Search filters & 20 GB memory-mapped vector index state
  const [showFilters, setShowFilters] = useState(false);
  const [filterOptions, setFilterOptions] = useState<WorkspaceFilterOptions | null>(null);
  const [filterFileType, setFilterFileType] = useState<string>("all");
  const [filterFolder, setFilterFolder] = useState<string>("");
  const [filterDateFrom, setFilterDateFrom] = useState<string>("");
  const [filterDateTo, setFilterDateTo] = useState<string>("");
  const [filterSender, setFilterSender] = useState<string>("");
  const [filterOcrOnly, setFilterOcrOnly] = useState<boolean>(false);

  const [vectorStats, setVectorStats] = useState<VectorStoreStats | null>(null);
  const [vectorJob, setVectorJob] = useState<VectorJobStatus | null>(null);
  const [vectorRunning, setVectorRunning] = useState(false);

  // Phase 3: Persistent ChatGPT-like chat sessions & in-app document/PDF-at-page viewer
  const [chatSessions, setChatSessions] = useState<ChatSessionItem[]>([]);
  const [activeChatId, setActiveChatId] = useState<number | null>(null);
  const [chatMessages, setChatMessages] = useState<ChatMessageItem[]>([]);
  const [loadingChat, setLoadingChat] = useState(false);
  const [previewPayload, setPreviewPayload] = useState<FilePreviewPayload | null>(null);
  const [previewPage, setPreviewPage] = useState<number>(1);
  const [loadingPreview, setLoadingPreview] = useState(false);
  const [previewError, setPreviewError] = useState<string | null>(null);

  // Phase 4: Cross-Document Intelligence Hub state
  const [activeView, setActiveView] = useState<"qa" | "intelligence" | "dashboard">("qa");
  const [intelTab, setIntelTab] = useState<"timeline" | "compare" | "decisions" | "duplicates">("timeline");
  const [intelTopic, setIntelTopic] = useState("");
  const [intelLoading, setIntelLoading] = useState(false);
  const [intelError, setIntelError] = useState<string | null>(null);
  const [timelineData, setTimelineData] = useState<TimelineResponse | null>(null);
  const [decisionsData, setDecisionsData] = useState<DecisionsResponse | null>(null);
  const [duplicatesData, setDuplicatesData] = useState<DuplicatesResponse | null>(null);
  const [compareFilesList, setCompareFilesList] = useState<IndexedFileItem[]>([]);
  const [compareFileA, setCompareFileA] = useState<number | "">("");
  const [compareFileB, setCompareFileB] = useState<number | "">("");
  const [compareFocus, setCompareFocus] = useState("");
  const [compareResult, setCompareResult] = useState<CompareResponse | null>(null);

  // Phase 5: Main Dashboard, Auto-Sync, Local Password Lock, & Backup/Restore state
  const [dashboardData, setDashboardData] = useState<DashboardData | null>(null);
  const [dashboardLoading, setDashboardLoading] = useState(false);
  const [autoSyncInterval, setAutoSyncInterval] = useState(30);
  const [securityStatus, setSecurityStatus] = useState<SecurityStatus | null>(null);
  const [unlockInput, setUnlockInput] = useState("");
  const [unlockError, setUnlockError] = useState<string | null>(null);
  const [newPassInput, setNewPassInput] = useState("");
  const [curPassInput, setCurPassInput] = useState("");
  const [securityBusy, setSecurityBusy] = useState(false);
  const [securityFeedback, setSecurityFeedback] = useState<string | null>(null);
  const [backupFolder, setBackupFolder] = useState("");
  const [backupsList, setBackupsList] = useState<BackupEntry[]>([]);
  const [backupBusy, setBackupBusy] = useState(false);
  const [backupFeedback, setBackupFeedback] = useState<string | null>(null);

  // Phase 6: 100% Local Offline Voice (STT + TTS) state
  const [voiceStatus, setVoiceStatus] = useState<VoiceStatus | null>(null);
  const [voiceLang, setVoiceLang] = useState<"auto" | "en" | "hi">("auto");
  const [recordingVoice, setRecordingVoice] = useState(false);
  const [transcribingVoice, setTranscribingVoice] = useState(false);
  const [speakingAudio, setSpeakingAudio] = useState(false);
  const [autoSpeakAnswers, setAutoSpeakAnswers] = useState(false);
  const recorderRef = useRef<ActiveWavRecording | null>(null);
  const audioElRef = useRef<HTMLAudioElement | null>(null);

  const [toast, setToast] = useState<string | null>(null);
  const queryInputRef = useRef<HTMLInputElement>(null);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => {
      setToast((prev) => (prev === msg ? null : prev));
    }, 3500);
  }, []);

  const loadWorkspaces = useCallback(async (preferredId?: number | null) => {
    const list = await fetchWorkspaces();
    setWorkspaces(list);
    if (list.length === 0) {
      setActiveWsId(null);
      setShowAddWs(true);
    } else if (preferredId && list.some((w) => w.id === preferredId)) {
      setActiveWsId(preferredId);
    } else {
      setActiveWsId((prev) => (prev && list.some((w) => w.id === prev) ? prev : list[0].id));
    }
  }, []);

  const runPendingSetupPlan = useCallback(async (st: SetupStatus) => {
    const plan = st.pending_plan;
    if (!plan || !plan.pending) return;

    setShowSetupModal(true);
    try {
      let currentStatus = st;
      const needInstallOllama = Boolean(
        plan.install_ollama && !currentStatus.ollama_running && !currentStatus.ollama_installed
      );
      const totalSteps = (needInstallOllama ? 1 : 0) + plan.models.length;
      let stepIdx = 0;

      if (plan.install_ollama && !currentStatus.ollama_running) {
        if (currentStatus.ollama_installed) {
          setSetupFeedback("Starting local Ollama service...");
          await startOllamaApi();
        } else {
          stepIdx += 1;
          setPlanQueueInfo(totalSteps > 1 ? `Step ${stepIdx} of ${totalSteps}` : null);
          setInstallingOllama(true);
          setPullingModel("Ollama runtime");
          setPullProgress({ status: "connecting to ollama.com...", percent: 0 });
          await installOllamaStreamApi(
            (ev) => {
              setPullProgress(ev);
            },
            {
              ollamaDir: plan.ollama_dir || undefined,
              modelsDir: plan.ollama_models_dir || undefined,
            }
          );
          setInstallingOllama(false);
          setPullingModel(null);
        }
        currentStatus = await fetchSetupStatus();
        setSetupStatus(currentStatus);
      }

      if (plan.models.length > 0 && currentStatus.ollama_running) {
        const installedSet = new Set(
          currentStatus.all_installed_models ?? currentStatus.installed_models
        );
        const installedBase = new Set(
          Array.from(installedSet).map((m) => m.split(":")[0].toLowerCase())
        );
        const notes: string[] = [];

        for (let i = 0; i < plan.models.length; i += 1) {
          const modelName = plan.models[i];
          stepIdx += 1;
          setPlanQueueInfo(`Step ${stepIdx} of ${totalSteps}`);

          if (
            installedSet.has(modelName) ||
            (!modelName.includes(":") && installedBase.has(modelName.toLowerCase()))
          ) {
            notes.push(`${modelName} (already installed — skipped download)`);
            continue;
          }

          setPullingModel(modelName);
          setPullProgress({ status: "connecting...", percent: 0 });
          await pullModelStreamApi(modelName, (ev) => {
            setPullProgress(ev);
          });
          notes.push(`${modelName} (ready)`);
        }

        setPullingModel(null);
        setPlanQueueInfo(null);
        const refreshed = await fetchSetupStatus();
        setSetupStatus(refreshed);
        if (refreshed.installed_models.length > 0) {
          setSelectedModel(refreshed.installed_models[0]);
        }
        setSetupFeedback(`Setup complete: ${notes.join(" · ")}. Everything now works offline.`);
      }

      await clearSetupPlanApi();
    } catch (err) {
      setInstallingOllama(false);
      setPullingModel(null);
      setPlanQueueInfo(null);
      setSetupFeedback(
        `Setup notice: ${err instanceof Error ? err.message : String(err)}. Offline Search remains ready to use.`
      );
    }
  }, []);

  const loadSetup = useCallback(async (openWizardIfNeeded = false) => {
    try {
      const st = await fetchSetupStatus();
      setSetupStatus(st);
      if (st.ollama_install_dir) {
        setOllamaDirInput((prev) => prev || st.ollama_install_dir || "");
      }
      if (st.ollama_models_dir) {
        setModelsDirInput((prev) => prev || st.ollama_models_dir || "");
      }
      if (st.installed_models.length > 0) {
        setSelectedModel((prev) =>
          prev && st.installed_models.includes(prev) ? prev : st.installed_models[0]
        );
      }
      if (
        openWizardIfNeeded &&
        st.pending_plan?.pending &&
        !autoPlanRanRef.current
      ) {
        autoPlanRanRef.current = true;
        void runPendingSetupPlan(st);
      } else if (openWizardIfNeeded && st.needs_first_run_setup && !setupDismissed) {
        setShowSetupModal(true);
      }
    } catch {
      // Backend still initializing
    }
  }, [runPendingSetupPlan, setupDismissed]);

  const loadStorage = useCallback(async () => {
    try {
      const st = await fetchStorageStatusApi();
      setStorageStatus(st);
    } catch {
      // Backend still initializing
    }
  }, []);

  const loadOcrStatus = useCallback(async () => {
    try {
      const st = await fetchOcrStatusApi();
      setOcrStatus(st);
      if (st.selected_languages && st.selected_languages.length > 0) {
        setSelectedOcrLangs(st.selected_languages);
      }
    } catch {
      // Backend still initializing
    }
  }, []);

  const loadVoiceStatus = useCallback(async () => {
    try {
      const st = await fetchVoiceStatusApi();
      setVoiceStatus(st);
    } catch {
      // Backend still initializing
    }
  }, []);

  const loadAllInitial = useCallback(() => {
    void loadWorkspaces();
    void loadSetup(true);
    void loadStorage();
    void loadOcrStatus();
    void loadVoiceStatus();
  }, [loadWorkspaces, loadSetup, loadStorage, loadOcrStatus, loadVoiceStatus]);

  const handleStopSpeaking = useCallback(() => {
    if (audioElRef.current) {
      audioElRef.current.pause();
      audioElRef.current = null;
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    setSpeakingAudio(false);
  }, []);

  const handleSpeakText = useCallback(
    async (text: string) => {
      const clean = text.trim();
      if (!clean) return;
      handleStopSpeaking();
      setSpeakingAudio(true);
      try {
        const blob = await synthesizeSpeechBlobApi(clean, voiceLang, 0);
        const url = URL.createObjectURL(blob);
        const audio = new Audio(url);
        audioElRef.current = audio;
        audio.onended = () => {
          URL.revokeObjectURL(url);
          audioElRef.current = null;
          setSpeakingAudio(false);
        };
        audio.onerror = () => {
          URL.revokeObjectURL(url);
          audioElRef.current = null;
          setSpeakingAudio(false);
        };
        await audio.play();
      } catch (err) {
        setSpeakingAudio(false);
        showToast(err instanceof Error ? err.message : "Local voice playback failed.");
      }
    },
    [handleStopSpeaking, voiceLang, showToast]
  );

  const handleToggleVoiceRecording = async () => {
    if (recordingVoice) {
      setRecordingVoice(false);
      setTranscribingVoice(true);
      try {
        const rec = recorderRef.current;
        recorderRef.current = null;
        if (!rec) return;
        const wavB64 = await rec.stop();
        const res = await transcribeVoiceApi(wavB64, voiceLang);
        if (res.text) {
          setQueryText((prev) => (prev.trim() ? `${prev.trim()} ${res.text}` : res.text));
          showToast(`Transcribed locally (${res.engine}): "${res.text.slice(0, 60)}"`);
          queryInputRef.current?.focus();
        } else {
          showToast("No speech detected in the recording. Try speaking closer to the microphone.");
        }
      } catch (err) {
        showToast(err instanceof Error ? err.message : "Local voice transcription failed.");
      } finally {
        setTranscribingVoice(false);
      }
      return;
    }

    try {
      const rec = await startWavRecording(16000);
      recorderRef.current = rec;
      setRecordingVoice(true);
      showToast("Recording locally... click Stop Mic when finished speaking.");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Could not access microphone.");
    }
  };

  useEffect(() => {
    void fetchSecurityStatusApi()
      .then((sec) => {
        setSecurityStatus(sec);
        if (!sec.locked) {
          loadAllInitial();
        }
      })
      .catch(() => {
        loadAllInitial();
      });
  }, [loadAllInitial]);

  const loadDashboard = useCallback(async (wsId: number) => {
    setDashboardLoading(true);
    try {
      const [dash, bkp, sec] = await Promise.all([
        fetchDashboardApi(wsId),
        listBackupsApi(backupFolder || undefined),
        fetchSecurityStatusApi(),
      ]);
      setDashboardData(dash);
      setAutoSyncInterval(dash.auto_sync.interval_seconds || 30);
      setBackupsList(bkp.backups);
      setBackupFolder((prev) => prev || bkp.folder);
      setSecurityStatus(sec);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Could not load dashboard.");
    } finally {
      setDashboardLoading(false);
    }
  }, [backupFolder, showToast]);

  useEffect(() => {
    if (activeView === "dashboard" && activeWsId && !securityStatus?.locked) {
      void loadDashboard(activeWsId);
    }
  }, [activeView, activeWsId, securityStatus?.locked, loadDashboard]);

  const handleToggleAutoSync = async (enabled: boolean, intervalSec?: number) => {
    if (!activeWorkspace) return;
    const secs = intervalSec ?? autoSyncInterval;
    try {
      const st = await configureAutoSyncApi(activeWorkspace.id, enabled, secs);
      setDashboardData((prev) => (prev ? { ...prev, auto_sync: st } : prev));
      showToast(
        enabled
          ? `Automatic background sync enabled (checking every ${st.interval_seconds}s).`
          : "Automatic background sync disabled."
      );
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Could not update auto-sync.");
    }
  };

  const handleCheckSyncNow = async () => {
    if (!activeWorkspace) return;
    try {
      const resp = await checkAutoSyncNowApi(activeWorkspace.id);
      setDashboardData((prev) => (prev ? { ...prev, auto_sync: resp } : prev));
      if (resp.triggered) {
        setRefreshing(true);
        showToast(`Detected ${resp.last_changes_detected} change(s) — started incremental refresh!`);
      } else {
        showToast("Folder is up to date (0 file changes detected).");
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Change check failed.");
    }
  };

  const handleUnlockApp = async (e: React.FormEvent) => {
    e.preventDefault();
    setUnlockError(null);
    if (!unlockInput) return;
    try {
      const resp = await unlockAppApi(unlockInput);
      setSessionLockToken(resp.token);
      setSecurityStatus(resp.security);
      setUnlockInput("");
      loadAllInitial();
    } catch (err) {
      setUnlockError(err instanceof Error ? err.message : "Incorrect password.");
    }
  };

  const handleSetPassword = async (e: React.FormEvent) => {
    e.preventDefault();
    setSecurityFeedback(null);
    setSecurityBusy(true);
    try {
      const resp = await setPasswordApi(newPassInput, curPassInput || undefined);
      setSessionLockToken(resp.token);
      setSecurityStatus(resp.security);
      setNewPassInput("");
      setCurPassInput("");
      setSecurityFeedback("Local password lock saved. This session is unlocked.");
    } catch (err) {
      setSecurityFeedback(err instanceof Error ? err.message : "Could not save password.");
    } finally {
      setSecurityBusy(false);
    }
  };

  const handleLockNow = async () => {
    try {
      const resp = await lockAppApi();
      setSessionLockToken(null);
      setSecurityStatus(resp.security);
      setResult(null);
      setChatMessages([]);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Could not lock app.");
    }
  };

  const handleDisablePassword = async () => {
    setSecurityFeedback(null);
    setSecurityBusy(true);
    try {
      const resp = await disablePasswordApi(curPassInput);
      setSessionLockToken(null);
      setSecurityStatus(resp.security);
      setCurPassInput("");
      setSecurityFeedback("Local password lock disabled.");
    } catch (err) {
      setSecurityFeedback(err instanceof Error ? err.message : "Could not disable password.");
    } finally {
      setSecurityBusy(false);
    }
  };

  const handleExportBackup = async () => {
    setBackupBusy(true);
    setBackupFeedback(null);
    try {
      const resp = await exportBackupApi(backupFolder.trim() || undefined);
      setBackupFeedback(`Backup saved: ${resp.filename} (${resp.size_mb} MB).`);
      const listResp = await listBackupsApi(backupFolder.trim() || undefined);
      setBackupsList(listResp.backups);
      setBackupFolder(listResp.folder);
    } catch (err) {
      setBackupFeedback(err instanceof Error ? err.message : "Backup export failed.");
    } finally {
      setBackupBusy(false);
    }
  };

  const handleRestoreBackup = async (backupPath: string) => {
    setBackupBusy(true);
    setBackupFeedback(null);
    try {
      const resp = await restoreBackupApi(backupPath);
      setBackupFeedback(`Restored ${resp.workspace_count} workspace(s) cleanly from backup.`);
      await loadWorkspaces();
      if (activeWorkspace) void loadDashboard(activeWorkspace.id);
      showToast("Knowledge base restored from local backup.");
    } catch (err) {
      setBackupFeedback(err instanceof Error ? err.message : "Restore failed.");
    } finally {
      setBackupBusy(false);
    }
  };

  // Elapsed seconds ticker while Ask/Search is running
  useEffect(() => {
    if (!querying) {
      setQueryElapsedSec(0);
      return;
    }
    setQueryElapsedSec(0);
    const id = window.setInterval(() => {
      setQueryElapsedSec((s) => s + 1);
    }, 1000);
    return () => window.clearInterval(id);
  }, [querying]);

  // Ctrl+K focuses the question/search box
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        queryInputRef.current?.focus();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const activeWorkspace = useMemo(
    () => workspaces.find((w) => w.id === activeWsId) ?? null,
    [workspaces, activeWsId]
  );

  const effectiveModel = customModel.trim() || selectedModel;

  const handleWorkspaceChange = (newId: number) => {
    setActiveWsId(newId);
    setResult(null);
    setQueryError(null);
    setLastRefreshSummary(null);
    setIndexJob(null);
    setOcrJob(null);
    setVectorJob(null);
    setFilterFileType("all");
    setFilterFolder("");
    setFilterDateFrom("");
    setFilterDateTo("");
    setFilterSender("");
    setFilterOcrOnly(false);
  };

  const loadChatSessions = useCallback(async (wsId: number, keepSessionId?: number | null) => {
    try {
      const list = await fetchChatSessionsApi(wsId);
      setChatSessions(list);
      if (keepSessionId && list.some((s) => s.id === keepSessionId)) {
        setActiveChatId(keepSessionId);
      } else {
        setActiveChatId(null);
        setChatMessages([]);
      }
    } catch {
      setChatSessions([]);
    }
  }, []);

  const handleSelectChatSession = useCallback(async (sessionId: number) => {
    setActiveChatId(sessionId);
    setResult(null);
    setQueryError(null);
    setLoadingChat(true);
    try {
      const detail = await fetchChatDetailApi(sessionId);
      setChatMessages(detail.messages);
      const lastUser = [...detail.messages].reverse().find((m) => m.role === "user");
      if (lastUser) setSubmittedQuery(lastUser.content);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Could not load conversation.");
    } finally {
      setLoadingChat(false);
    }
  }, [showToast]);

  const handleNewChat = () => {
    setActiveChatId(null);
    setChatMessages([]);
    setResult(null);
    setQueryError(null);
    setStreamingText("");
    setStreamingSources([]);
    setQueryText("");
    queryInputRef.current?.focus();
  };

  const handleDeleteChat = async (sessionId: number, e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await deleteChatSessionApi(sessionId);
      setChatSessions((prev) => prev.filter((s) => s.id !== sessionId));
      if (activeChatId === sessionId) {
        handleNewChat();
      }
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Could not delete chat.");
    }
  };

  const handleOpenPreview = async (item: SearchResultItem) => {
    if (!activeWorkspace) return;
    setPreviewError(null);
    setLoadingPreview(true);
    const metaPage = typeof item.metadata?.page === "number" ? item.metadata.page : undefined;
    try {
      const payload = await fetchFilePreviewApi(activeWorkspace.id, item.file_path, {
        passageId: item.passage_id,
        page: metaPage,
      });
      setPreviewPayload(payload);
      setPreviewPage(payload.initial_page || 1);
    } catch (err) {
      setPreviewError(err instanceof Error ? err.message : "Could not load in-app preview.");
      showToast(err instanceof Error ? err.message : "Could not load in-app preview.");
    } finally {
      setLoadingPreview(false);
    }
  };

  const handleOpenPreviewByPath = async (
    filePath: string,
    options?: { passageId?: number; page?: number }
  ) => {
    if (!activeWorkspace) return;
    setPreviewError(null);
    setLoadingPreview(true);
    try {
      const payload = await fetchFilePreviewApi(activeWorkspace.id, filePath, options);
      setPreviewPayload(payload);
      setPreviewPage(payload.initial_page || 1);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Could not load in-app preview.";
      setPreviewError(msg);
      showToast(msg);
    } finally {
      setLoadingPreview(false);
    }
  };

  const loadIntelligenceTab = useCallback(
    async (
      tab: "timeline" | "compare" | "decisions" | "duplicates",
      wsId: number,
      topicOverride?: string
    ) => {
      setIntelLoading(true);
      setIntelError(null);
      const qTopic = topicOverride !== undefined ? topicOverride : intelTopic;
      try {
        if (tab === "timeline") {
          const data = await fetchTimelineApi(wsId, { topic: qTopic });
          setTimelineData(data);
        } else if (tab === "decisions") {
          const data = await fetchDecisionsApi(wsId, { topic: qTopic });
          setDecisionsData(data);
        } else if (tab === "duplicates") {
          const data = await fetchDuplicatesApi(wsId);
          setDuplicatesData(data);
        } else if (tab === "compare") {
          const fResp = await fetchWorkspaceFiles(wsId);
          const indexedOnly = fResp.files.filter((f) => f.status === "indexed");
          setCompareFilesList(indexedOnly);
          if (indexedOnly.length >= 2) {
            setCompareFileA((prev) =>
              prev && indexedOnly.some((f) => f.id === prev) ? prev : indexedOnly[0].id
            );
            setCompareFileB((prev) =>
              prev && indexedOnly.some((f) => f.id === prev) ? prev : indexedOnly[1].id
            );
          }
        }
      } catch (err) {
        setIntelError(err instanceof Error ? err.message : "Failed to load intelligence analysis.");
      } finally {
        setIntelLoading(false);
      }
    },
    [intelTopic]
  );

  const handleRunCompare = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeWorkspace || !compareFileA || !compareFileB) return;
    setIntelLoading(true);
    setIntelError(null);
    try {
      const resp = await compareFilesApi(activeWorkspace.id, {
        file_id_a: Number(compareFileA),
        file_id_b: Number(compareFileB),
        focus_topic: compareFocus.trim() || undefined,
        model_name: effectiveModel || "",
      });
      setCompareResult(resp);
    } catch (err) {
      setIntelError(err instanceof Error ? err.message : "Comparison failed.");
    } finally {
      setIntelLoading(false);
    }
  };

  useEffect(() => {
    if (activeView === "intelligence" && activeWsId) {
      void loadIntelligenceTab(intelTab, activeWsId);
    }
  }, [activeView, intelTab, activeWsId, loadIntelligenceTab]);

  useEffect(() => {
    if (!activeWsId) {
      setChatSessions([]);
      setActiveChatId(null);
      setChatMessages([]);
      return;
    }
    void loadChatSessions(activeWsId);
  }, [activeWsId, loadChatSessions]);

  // Load workspace filter options whenever active workspace changes or finishes indexing/OCR
  useEffect(() => {
    if (!activeWsId) {
      setFilterOptions(null);
      return;
    }
    let cancelled = false;
    void fetchFilterOptionsApi(activeWsId)
      .then((opts) => {
        if (!cancelled) setFilterOptions(opts);
      })
      .catch(() => {});
    return () => {
      cancelled = true;
    };
  }, [activeWsId, refreshing, ocrRunning]);

  // Poll vector store status & background vector indexing job
  useEffect(() => {
    if (!activeWsId) {
      setVectorStats(null);
      setVectorJob(null);
      return;
    }
    let cancelled = false;
    let timerId: number | undefined;

    const pollVectors = async () => {
      try {
        const resp = await fetchVectorStatusApi(activeWsId);
        if (cancelled) return;
        setVectorStats(resp.stats);
        setVectorJob(resp.job);
        if (resp.job.running) {
          setVectorRunning(true);
          timerId = window.setTimeout(() => void pollVectors(), 700);
        } else {
          setVectorRunning((wasRunning) => {
            if (wasRunning) {
              if (resp.job.summary) {
                const s = resp.job.summary;
                showToast(
                  s.cancelled
                    ? `Vector indexing paused (${s.embedded_passages.toLocaleString()} / ${s.total_passages.toLocaleString()} embedded).`
                    : `Semantic vector index ready (${s.embedded_passages.toLocaleString()} passages via ${s.model_name}).`
                );
              } else if (resp.job.error) {
                showToast(`Vector indexing error: ${resp.job.error}`);
              }
            }
            return false;
          });
        }
      } catch {
        // Ignore transient poll errors
      }
    };

    void pollVectors();
    return () => {
      cancelled = true;
      if (timerId !== undefined) window.clearTimeout(timerId);
    };
  }, [activeWsId, vectorRunning, refreshing, ocrRunning, setupStatus?.embedding_model, showToast]);

  // Poll live background OCR status whenever active workspace has a running OCR job
  useEffect(() => {
    if (!activeWsId) return;
    let cancelled = false;
    let timerId: number | undefined;

    const pollOcr = async () => {
      try {
        const resp = await fetchWorkspaceOcrStatusApi(activeWsId);
        if (cancelled) return;
        setOcrJob(resp.job);
        setWorkspaces((prev) =>
          prev.map((w) => (w.id === resp.workspace.id ? resp.workspace : w))
        );
        if (resp.job.running) {
          setOcrRunning(true);
          timerId = window.setTimeout(() => void pollOcr(), 600);
        } else {
          setOcrRunning((wasRunning) => {
            if (wasRunning) {
              if (resp.job.summary) {
                const s = resp.job.summary;
                showToast(
                  s.cancelled
                    ? `OCR paused (${s.processed}/${s.total_files} processed, ${s.indexed} indexed — click Run Offline OCR to resume).`
                    : `Offline OCR complete: ${s.indexed} indexed, ${s.skipped} skipped, ${s.failed} failed.`
                );
              } else if (resp.job.error) {
                showToast(`OCR error: ${resp.job.error}`);
              }
            }
            return false;
          });
        }
      } catch {
        // Ignore transient poll errors
      }
    };

    void pollOcr();
    return () => {
      cancelled = true;
      if (timerId !== undefined) window.clearTimeout(timerId);
    };
  }, [activeWsId, ocrRunning, showToast]);

  // Poll live background indexing status whenever active workspace has a running job
  useEffect(() => {
    if (!activeWsId) return;
    let cancelled = false;
    let timerId: number | undefined;

    const poll = async () => {
      try {
        const resp = await fetchIndexStatusApi(activeWsId);
        if (cancelled) return;
        setIndexJob(resp.job);
        setWorkspaces((prev) =>
          prev.map((w) => (w.id === resp.workspace.id ? resp.workspace : w))
        );
        if (resp.job.running) {
          setRefreshing(true);
          timerId = window.setTimeout(() => void poll(), 500);
        } else {
          setRefreshing((wasRunning) => {
            if (wasRunning) {
              if (resp.job.summary) {
                setLastRefreshSummary(resp.job.summary);
                const s = resp.job.summary;
                showToast(
                  s.cancelled
                    ? `Indexing stopped (${s.scanned} scanned, ${s.indexed} indexed so far).`
                    : `Indexing complete: ${s.indexed} indexed, ${s.unchanged} unchanged, ${s.removed} removed.`
                );
              } else if (resp.job.error) {
                showToast(`Indexing error: ${resp.job.error}`);
              }
            }
            return false;
          });
        }
      } catch {
        // Ignore transient poll errors
      }
    };

    void poll();
    return () => {
      cancelled = true;
      if (timerId !== undefined) window.clearTimeout(timerId);
    };
  }, [activeWsId, refreshing, showToast]);

  const handleBrowseFolder = async () => {
    setWsFormError(null);
    try {
      const { folderPath, error } = await pickFolderNative(newWsPath || undefined);
      if (error) {
        setWsFormError(error);
        return;
      }
      if (folderPath) {
        setNewWsPath(folderPath);
        if (!newWsName.trim()) {
          const parts = folderPath.replace(/[\\/]+$/, "").split(/[\\/]/);
          setNewWsName(parts[parts.length - 1] || folderPath);
        }
      }
    } catch (err) {
      setWsFormError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleCreateWorkspace = async (e: React.FormEvent) => {
    e.preventDefault();
    setWsFormError(null);
    if (!newWsPath.trim()) {
      setWsFormError("Please select or enter a folder path.");
      return;
    }
    setCreatingWs(true);
    try {
      const resp = await createWorkspaceAsync(newWsName.trim(), newWsPath.trim());
      setNewWsName("");
      setNewWsPath("");
      setShowAddWs(false);
      setResult(null);
      setIndexJob(resp.job);
      setRefreshing(true);
      await loadWorkspaces(resp.workspace.id);
      showToast(`Started background indexing for "${resp.workspace.name}"...`);
    } catch (err) {
      setWsFormError(err instanceof Error ? err.message : String(err));
    } finally {
      setCreatingWs(false);
    }
  };

  const handleRefresh = async (forceFull = false) => {
    if (!activeWorkspace) return;
    setRefreshing(true);
    try {
      const resp = await startRefreshAsyncApi(activeWorkspace.id, forceFull);
      setIndexJob(resp.job);
    } catch (err) {
      setRefreshing(false);
      showToast(err instanceof Error ? err.message : "Refresh failed.");
    }
  };

  const handleCancelRefresh = async () => {
    if (!activeWorkspace) return;
    try {
      const resp = await cancelRefreshAsyncApi(activeWorkspace.id);
      setIndexJob(resp.job);
      showToast("Stopping indexing safely after current file...");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Could not cancel indexing.");
    }
  };

  const handleStartOcr = async () => {
    if (!activeWorkspace) return;
    setOcrRunning(true);
    try {
      const resp = await startWorkspaceOcrApi(activeWorkspace.id, selectedOcrLangs);
      setOcrJob(resp.job);
      showToast("Started local offline OCR in background...");
    } catch (err) {
      setOcrRunning(false);
      showToast(err instanceof Error ? err.message : "Could not start offline OCR.");
    }
  };

  const handleCancelOcr = async () => {
    if (!activeWorkspace) return;
    try {
      const resp = await cancelWorkspaceOcrApi(activeWorkspace.id);
      setOcrJob(resp.job);
      showToast("Pausing OCR after current file (completed files are saved)...");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Could not cancel OCR.");
    }
  };

  const handleToggleOcrLang = (code: string) => {
    setSelectedOcrLangs((prev) => {
      if (prev.includes(code)) {
        if (prev.length === 1) return prev; // Keep at least one language selected
        return prev.filter((c) => c !== code);
      }
      return [...prev, code];
    });
  };

  const handleSaveOcrLangs = async () => {
    setSavingOcrLangs(true);
    setOcrFeedback(null);
    try {
      const resp = await saveOcrLanguagesApi(selectedOcrLangs);
      setOcrStatus(resp.ocr);
      setOcrFeedback(`Saved OCR languages: ${resp.selected_languages.join(", ")}.`);
    } catch (err) {
      setOcrFeedback(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingOcrLangs(false);
    }
  };

  const handleInstallOcr = async () => {
    setInstallingOcr(true);
    setOcrFeedback(null);
    setOcrInstallProgress({ status: "Starting offline OCR pack setup...", percent: 2 });
    try {
      let lastMsg = "Offline OCR languages ready.";
      await installOcrStreamApi(selectedOcrLangs, (ev) => {
        setOcrInstallProgress(ev);
        if (ev.status) lastMsg = ev.status;
      });
      setOcrFeedback(lastMsg);
      await loadOcrStatus();
    } catch (err) {
      setOcrFeedback(err instanceof Error ? err.message : String(err));
    } finally {
      setInstallingOcr(false);
    }
  };

  const handleStartVectorBuild = async () => {
    if (!activeWorkspace) return;
    setVectorRunning(true);
    try {
      const resp = await startVectorBuildApi(activeWorkspace.id);
      setVectorJob(resp.job);
      showToast("Building local memory-mapped semantic vector index...");
    } catch (err) {
      setVectorRunning(false);
      showToast(err instanceof Error ? err.message : "Could not start vector indexing.");
    }
  };

  const handleCancelVectorBuild = async () => {
    if (!activeWorkspace) return;
    try {
      const resp = await cancelVectorBuildApi(activeWorkspace.id);
      setVectorJob(resp.job);
      showToast("Pausing vector indexing after current batch (progress saved)...");
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Could not cancel vector indexing.");
    }
  };

  const activeFilters = useMemo<SearchFilters | null>(() => {
    const typeMap: Record<string, string[]> = {
      pdf: [".pdf"],
      word: [".docx", ".doc", ".odt", ".rtf"],
      excel: [".xlsx", ".xls", ".csv", ".tsv", ".ods"],
      slides: [".pptx", ".ppt", ".odp"],
      email: [".eml", ".msg", ".pst"],
      images: [".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"],
      text: [".txt", ".md", ".markdown", ".log", ".json", ".yaml", ".yml", ".html", ".htm", ".xml"],
    };
    const exts = filterFileType !== "all" ? typeMap[filterFileType] ?? [filterFileType] : null;
    const f: SearchFilters = {
      date_from: filterDateFrom.trim() || null,
      date_to: filterDateTo.trim() || null,
      extensions: exts,
      folder_prefix: filterFolder.trim() || null,
      sender: filterSender.trim() || null,
      ocr_only: filterOcrOnly,
    };
    const hasAny = Boolean(
      f.date_from || f.date_to || (f.extensions && f.extensions.length > 0) || f.folder_prefix || f.sender || f.ocr_only
    );
    return hasAny ? f : null;
  }, [filterFileType, filterDateFrom, filterDateTo, filterFolder, filterSender, filterOcrOnly]);

  const activeFilterCount = useMemo(() => {
    let n = 0;
    if (filterFileType !== "all") n += 1;
    if (filterFolder.trim()) n += 1;
    if (filterDateFrom.trim() || filterDateTo.trim()) n += 1;
    if (filterSender.trim()) n += 1;
    if (filterOcrOnly) n += 1;
    return n;
  }, [filterFileType, filterFolder, filterDateFrom, filterDateTo, filterSender, filterOcrOnly]);

  const clearAllFilters = () => {
    setFilterFileType("all");
    setFilterFolder("");
    setFilterDateFrom("");
    setFilterDateTo("");
    setFilterSender("");
    setFilterOcrOnly(false);
  };

  const handleConfirmDeleteWorkspace = async () => {
    if (!activeWorkspace) return;
    setDeletingWs(true);
    setDeleteProgress({
      phase: "preparing",
      deleted_passages: 0,
      total_passages: activeWorkspace.counts.total_passages,
      percent: 5,
      message: "Preparing workspace removal...",
    });
    try {
      const removedName = activeWorkspace.name;
      await deleteWorkspaceStreamApi(activeWorkspace.id, (ev) => {
        setDeleteProgress(ev);
      });
      setShowDeleteModal(false);
      setDeleteProgress(null);
      setResult(null);
      setLastRefreshSummary(null);
      setIndexJob(null);
      await loadWorkspaces();
      await loadStorage();
      showToast(`Removed workspace "${removedName}" from index.`);
    } catch (err) {
      setDeleteProgress(null);
      showToast(err instanceof Error ? err.message : "Delete failed.");
    } finally {
      setDeletingWs(false);
    }
  };

  const handleOpenStorageModal = async () => {
    setStorageError(null);
    setShowStorageModal(true);
    try {
      const st = await fetchStorageStatusApi();
      setStorageStatus(st);
      setTargetStorageDir(st.index_dir);
    } catch (err) {
      setStorageError(err instanceof Error ? err.message : "Could not load storage status.");
    }
  };

  const handleBrowseStorageFolder = async () => {
    setStorageError(null);
    try {
      const { folderPath, error } = await pickFolderNative(targetStorageDir || undefined);
      if (error) {
        setStorageError(error);
        return;
      }
      if (folderPath) {
        setTargetStorageDir(folderPath);
      }
    } catch (err) {
      setStorageError(err instanceof Error ? err.message : String(err));
    }
  };

  const handleMoveStorage = async (e: React.FormEvent) => {
    e.preventDefault();
    setStorageError(null);
    const cleaned = targetStorageDir.trim();
    if (!cleaned) {
      setStorageError("Please select or enter a destination folder.");
      return;
    }
    setMovingStorage(true);
    try {
      const resp = await moveStorageApi(cleaned, moveExistingIndex);
      setStorageStatus(resp.storage);
      setShowStorageModal(false);
      await loadWorkspaces();
      showToast(resp.message);
    } catch (err) {
      setStorageError(err instanceof Error ? err.message : String(err));
    } finally {
      setMovingStorage(false);
    }
  };

  const handleOpenFilesModal = async () => {
    if (!activeWorkspace) return;
    setShowFilesModal(true);
    setLoadingFiles(true);
    try {
      const resp = await fetchWorkspaceFiles(activeWorkspace.id);
      setWorkspaceFiles(resp.files);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Could not load file list.");
    } finally {
      setLoadingFiles(false);
    }
  };

  const handleSubmitQuery = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!activeWorkspace || !queryText.trim()) return;
    const q = queryText.trim();
    setQuerying(true);
    setQueryError(null);
    setResult(null);
    setStreamingText("");
    setStreamingStatus(
      `Searching ${activeWorkspace.counts.indexed.toLocaleString()} indexed file(s) in "${activeWorkspace.name}"...`
    );
    setStreamingSources([]);
    setStreamingHybrid(false);
    setSubmittedQuery(q);

    let sessionIdForTurn: number | null = null;
    if (mode === "ask") {
      try {
        if (activeChatId !== null) {
          sessionIdForTurn = activeChatId;
        } else {
          const created = await createChatSessionApi(activeWorkspace.id, "New Chat");
          sessionIdForTurn = created.id;
          setActiveChatId(created.id);
          setChatSessions((prev) => [created, ...prev]);
        }
        // Optimistically display user turn and clear composer like ChatGPT
        setChatMessages((prev) => [
          ...prev,
          {
            id: Date.now(),
            session_id: sessionIdForTurn!,
            role: "user",
            content: q,
            mode: "ask",
            status: null,
            answer_payload: null,
            created_at: new Date().toISOString(),
          },
        ]);
        setQueryText("");
      } catch {
        sessionIdForTurn = null;
      }
    }

    try {
      let finalPayload: AnswerResponse | null = null;
      await runQueryStreamApi(
        {
          workspace_id: activeWorkspace.id,
          query: q,
          mode,
          model_name: effectiveModel,
          top_k: topK,
          filters: activeFilters,
          session_id: sessionIdForTurn,
        },
        (ev) => {
          if (ev.type === "sources" && ev.results) {
            setStreamingSources(ev.results);
            setStreamingHybrid(Boolean(ev.hybrid_used));
            const uniqueFiles = Array.from(new Set(ev.results.map((r) => r.filename)));
            const filePreview =
              uniqueFiles.length > 2
                ? `${uniqueFiles[0]}, ${uniqueFiles[1]} +${uniqueFiles.length - 2} more`
                : uniqueFiles.join(", ");
            setStreamingStatus(
              filePreview
                ? `Found ${ev.results.length} matching excerpt(s) in ${filePreview}...`
                : `Found ${ev.results.length} matching source(s)...`
            );
          } else if (ev.type === "token" && ev.text) {
            setStreamingText((prev) => prev + ev.text);
          } else if (ev.type === "status" && ev.message) {
            setStreamingStatus(ev.message);
          } else if (ev.type === "final" && ev.result) {
            finalPayload = ev.result;
            setResult(ev.result);
            setStreamingText("");
            setStreamingStatus(null);
            setStreamingSources([]);
          }
        }
      );

      if (mode === "ask" && sessionIdForTurn !== null && finalPayload !== null) {
        const verifiedAns = (finalPayload as AnswerResponse).answer;
        if (autoSpeakAnswers && (finalPayload as AnswerResponse).status === "answered" && verifiedAns) {
          void handleSpeakText(verifiedAns);
        }
        try {
          const [detail, sessions] = await Promise.all([
            fetchChatDetailApi(sessionIdForTurn),
            fetchChatSessionsApi(activeWorkspace.id),
          ]);
          setChatMessages(detail.messages);
          setChatSessions(sessions);
        } catch {
          // Keep optimistic display if reload fails
        }
      }
    } catch (err) {
      setQueryError(err instanceof Error ? err.message : String(err));
      setStreamingText("");
      setStreamingStatus(null);
    } finally {
      setQuerying(false);
    }
  };

  const handleOpenOriginal = async (item: SearchResultItem) => {
    if (!activeWorkspace) return;
    try {
      const resp = await openOriginalFileApi(activeWorkspace.id, item.file_path);
      showToast(resp.message);
    } catch (err) {
      showToast(err instanceof Error ? err.message : "Could not open original file.");
    }
  };

  const handleJumpToCitation = (sourceId: string) => {
    const el = document.getElementById(`source-card-${sourceId}`);
    if (el) {
      el.scrollIntoView({ behavior: "smooth", block: "center" });
      setFlashedSourceId(sourceId);
      window.setTimeout(() => {
        setFlashedSourceId((prev) => (prev === sourceId ? null : prev));
      }, 1600);
    }
  };

  const handleStartOllama = async () => {
    setStartingOllama(true);
    setSetupFeedback(null);
    try {
      const resp = await startOllamaApi();
      setSetupFeedback(resp.message);
      await loadSetup(false);
    } catch (err) {
      setSetupFeedback(err instanceof Error ? err.message : String(err));
    } finally {
      setStartingOllama(false);
    }
  };

  const handleInstallOllama = async () => {
    setInstallingOllama(true);
    setPullingModel("Ollama runtime");
    setPullProgress({ status: "Connecting to ollama.com...", percent: 0 });
    setSetupFeedback(null);
    try {
      let lastStatus = "Ollama installed and running locally.";
      await installOllamaStreamApi(
        (ev) => {
          setPullProgress(ev);
          if (ev.status) lastStatus = ev.status;
        },
        {
          ollamaDir: ollamaDirInput.trim() || undefined,
          modelsDir: modelsDirInput.trim() || undefined,
        }
      );
      setSetupFeedback(lastStatus);
      await loadSetup(false);
    } catch (err) {
      setSetupFeedback(err instanceof Error ? err.message : String(err));
    } finally {
      setInstallingOllama(false);
      setPullingModel(null);
    }
  };

  const handleBrowseAiFolder = async (which: "ollama" | "models") => {
    const initial = which === "ollama" ? ollamaDirInput : modelsDirInput;
    try {
      const { folderPath, error } = await pickFolderNative(initial || undefined);
      if (error) {
        setSetupFeedback(error);
        return;
      }
      if (folderPath) {
        if (which === "ollama") {
          setOllamaDirInput(folderPath);
        } else {
          setModelsDirInput(folderPath);
        }
      }
    } catch (err) {
      setSetupFeedback(err instanceof Error ? err.message : String(err));
    }
  };

  const handleSaveAiStorage = async () => {
    setSavingAiStorage(true);
    setSetupFeedback(null);
    try {
      const resp = await updateAIStorageApi({
        ollama_dir: !setupStatus?.ollama_installed ? ollamaDirInput.trim() || null : null,
        models_dir: modelsDirInput.trim() || null,
      });
      setOllamaDirInput(resp.ollama_install_dir);
      setModelsDirInput(resp.ollama_models_dir);
      setSetupFeedback(resp.message);
      await loadSetup(false);
    } catch (err) {
      setSetupFeedback(err instanceof Error ? err.message : String(err));
    } finally {
      setSavingAiStorage(false);
    }
  };

  const handlePullModel = async (modelName: string) => {
    const clean = modelName.trim();
    if (!clean) return;
    setPullingModel(clean);
    setPullProgress({ status: "connecting...", percent: 0 });
    setSetupFeedback(null);
    try {
      let wasAlreadyInstalled = false;
      await pullModelStreamApi(clean, (ev) => {
        setPullProgress(ev);
        if (ev.status === "already_installed") {
          wasAlreadyInstalled = true;
        }
      });
      setSetupFeedback(
        wasAlreadyInstalled
          ? `Model "${clean}" is already installed on this PC — skipped download.`
          : `Model "${clean}" is ready to use offline.`
      );
      setCustomPullName("");
      await loadSetup(false);
      setSelectedModel(clean);
    } catch (err) {
      setSetupFeedback(err instanceof Error ? err.message : String(err));
    } finally {
      setPullingModel(null);
    }
  };

  const filteredFiles = useMemo(() => {
    const q = fileFilter.trim().toLowerCase();
    if (!q) return workspaceFiles;
    return workspaceFiles.filter(
      (f) =>
        f.relative_path.toLowerCase().includes(q) ||
        f.status.toLowerCase().includes(q) ||
        f.status_message.toLowerCase().includes(q)
    );
  }, [workspaceFiles, fileFilter]);

  const citedSet = useMemo(() => new Set(result?.cited_source_ids ?? []), [result]);
  const validResultIds = useMemo(
    () => new Set((result?.results ?? []).map((r) => r.source_id)),
    [result]
  );

  if (securityStatus?.locked) {
    return (
      <div
        style={{
          minHeight: "100vh",
          display: "flex",
          alignItems: "center",
          justifyContent: "center",
          background: "var(--bg)",
          padding: 20,
        }}
      >
        <form
          className="section-card"
          style={{ width: "100%", maxWidth: 400, padding: 24, gap: 14, background: "var(--surface)" }}
          onSubmit={handleUnlockApp}
        >
          <div className="brand-row">
            <img src="/logo.png" alt="FileFetch logo" className="brand-logo" />
            <div>
              <h2 style={{ margin: 0, fontSize: "1.15rem" }}>FileFetch is Locked</h2>
              <div className="small-muted">100% local private knowledge base</div>
            </div>
          </div>
          <div>
            <label className="field-label" htmlFor="unlock-pass-input">
              Enter local password
            </label>
            <input
              id="unlock-pass-input"
              type="password"
              className="input"
              autoFocus
              value={unlockInput}
              onChange={(e) => setUnlockInput(e.target.value)}
              placeholder="Password..."
            />
          </div>
          {unlockError && <div className="alert alert-err" style={{ margin: 0 }}>{unlockError}</div>}
          <button type="submit" className="btn btn-primary" disabled={!unlockInput}>
            Unlock FileFetch
          </button>
        </form>
      </div>
    );
  }

  return (
    <div className="app-shell">
      {/* ---------------- SIDEBAR ---------------- */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-row">
            <img src="/logo.png" alt="FileFetch logo" className="brand-logo" />
            <div>
              <h1>FileFetch</h1>
              <div className="brand-sub">100% local · read-only · offline-ready</div>
            </div>
          </div>
        </div>

        {/* Active Workspace Card */}
        <div className="section-card">
          <div className="section-header">
            <span className="section-title">Workspace</span>
            <button
              type="button"
              className="btn btn-sm"
              onClick={() => {
                setShowAddWs((v) => !v);
                setWsFormError(null);
              }}
            >
              {showAddWs ? "Close" : "+ Add"}
            </button>
          </div>

          {workspaces.length > 0 && activeWorkspace ? (
            <>
              <select
                className="select"
                value={activeWorkspace.id}
                onChange={(e) => handleWorkspaceChange(Number(e.target.value))}
                aria-label="Active workspace"
              >
                {workspaces.map((ws) => (
                  <option key={ws.id} value={ws.id}>
                    {ws.name}
                  </option>
                ))}
              </select>

              <div className="path-box" title={activeWorkspace.folder_path}>
                {activeWorkspace.folder_path}
              </div>

              <div className="row">
                {refreshing ? (
                  <button
                    type="button"
                    className="btn btn-danger"
                    style={{ flex: 1 }}
                    onClick={() => void handleCancelRefresh()}
                  >
                    Stop Indexing
                  </button>
                ) : (
                  <button
                    type="button"
                    className="btn btn-primary"
                    style={{ flex: 1 }}
                    onClick={() => void handleRefresh(false)}
                  >
                    Refresh
                  </button>
                )}
                <button
                  type="button"
                  className="btn btn-danger"
                  onClick={() => {
                    setDeleteProgress(null);
                    setShowDeleteModal(true);
                  }}
                  disabled={refreshing || deletingWs}
                  title="Remove workspace from index (never touches original files)"
                >
                  Remove
                </button>
              </div>

              {refreshing && indexJob && indexJob.workspace_id === activeWorkspace.id && (
                <div className="alert alert-info" style={{ padding: "8px 10px", fontSize: "0.78rem" }}>
                  <div className="row-between">
                    <strong>
                      {indexJob.phase === "embedding"
                        ? "Embedding passages..."
                        : indexJob.phase === "scanning"
                        ? "Scanning folder..."
                        : indexJob.phase === "cancelling"
                        ? "Stopping..."
                        : `Indexing ${indexJob.scanned} / ${indexJob.total_files}`}
                    </strong>
                    <span>{Math.round(indexJob.percent)}%</span>
                  </div>
                  <div className="progress-bar-track">
                    <div
                      className="progress-bar-fill"
                      style={{ width: `${Math.max(5, indexJob.percent)}%` }}
                    />
                  </div>
                  {indexJob.current_file && (
                    <div
                      className="small-muted"
                      style={{ marginTop: 4, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
                      title={indexJob.current_file}
                    >
                      {indexJob.current_file}
                    </div>
                  )}
                </div>
              )}

              <div className="pill-strip">
                <span className="pill pill-ok">Indexed: {activeWorkspace.counts.indexed}</span>
                <span className="pill pill-warn">Needs OCR: {activeWorkspace.counts.needs_ocr}</span>
                <span className="pill pill-muted">Skipped: {activeWorkspace.counts.skipped}</span>
                <span className="pill pill-err">Failed: {activeWorkspace.counts.failed}</span>
              </div>

              {lastRefreshSummary && lastRefreshSummary.workspace_id === activeWorkspace.id && (
                <div className="small-muted">
                  Last refresh: {lastRefreshSummary.scanned} scanned, {lastRefreshSummary.indexed} indexed,{" "}
                  {lastRefreshSummary.unchanged} unchanged, {lastRefreshSummary.removed} removed.
                </div>
              )}

              {(activeWorkspace.counts.needs_ocr > 0 || ocrRunning) && (
                <div className="alert alert-warn" style={{ padding: "8px 10px", fontSize: "0.78rem" }}>
                  {ocrRunning && ocrJob && ocrJob.workspace_id === activeWorkspace.id ? (
                    <>
                      <div className="row-between">
                        <strong>
                          {ocrJob.phase === "embedding"
                            ? "Updating embeddings..."
                            : ocrJob.phase === "cancelling"
                            ? "Pausing OCR..."
                            : `Offline OCR ${ocrJob.processed} / ${ocrJob.total_files}`}
                        </strong>
                        <span>{Math.round(ocrJob.percent)}%</span>
                      </div>
                      <div className="progress-bar-track">
                        <div
                          className="progress-bar-fill"
                          style={{ width: `${Math.max(5, ocrJob.percent)}%` }}
                        />
                      </div>
                      {(ocrJob.detail || ocrJob.current_file) && (
                        <div
                          className="small-muted"
                          style={{
                            marginTop: 4,
                            overflow: "hidden",
                            textOverflow: "ellipsis",
                            whiteSpace: "nowrap",
                          }}
                          title={ocrJob.detail || ocrJob.current_file}
                        >
                          {ocrJob.detail || ocrJob.current_file}
                        </div>
                      )}
                      <div className="row" style={{ marginTop: 6 }}>
                        <button
                          type="button"
                          className="btn btn-sm btn-danger"
                          style={{ flex: 1 }}
                          onClick={() => void handleCancelOcr()}
                        >
                          Pause OCR
                        </button>
                      </div>
                    </>
                  ) : (
                    <>
                      <div>
                        <strong>{activeWorkspace.counts.needs_ocr}</strong> scanned PDF / image file(s) ready for offline OCR.
                      </div>
                      <div className="row" style={{ marginTop: 6 }}>
                        <button
                          type="button"
                          className="btn btn-sm btn-primary"
                          style={{ flex: 1 }}
                          disabled={refreshing || deletingWs || ocrStatus?.available === false}
                          onClick={() => void handleStartOcr()}
                        >
                          Run Offline OCR ({activeWorkspace.counts.needs_ocr})
                        </button>
                      </div>
                    </>
                  )}
                </div>
              )}
              {activeWorkspace.counts.failed > 0 && (
                <div className="alert alert-err" style={{ padding: "7px 9px", fontSize: "0.78rem" }}>
                  {activeWorkspace.counts.failed} file(s) failed to index. Stale passages were removed.
                </div>
              )}

              <div className="row">
                <button type="button" className="btn btn-sm" style={{ flex: 1 }} onClick={handleOpenFilesModal}>
                  Files ({activeWorkspace.counts.total_files})
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  disabled={refreshing || ocrRunning}
                  onClick={() => void handleRefresh(true)}
                  title="Re-hash and re-extract every file in this workspace"
                >
                  Full Re-index
                </button>
              </div>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setOcrFeedback(null);
                  setShowOcrModal(true);
                  void loadOcrStatus();
                }}
              >
                OCR &amp; Languages ({ocrStatus?.active_engine === "tesseract" ? "Tesseract" : ocrStatus?.active_engine === "windows_ocr" ? "Windows OCR" : "Setup"})
              </button>

              {vectorStats && vectorStats.model_name && vectorStats.total_passages > 0 && (
                <div className="alert alert-info" style={{ padding: "8px 10px", fontSize: "0.78rem" }}>
                  {vectorRunning && vectorJob && vectorJob.workspace_id === activeWorkspace.id ? (
                    <>
                      <div className="row-between">
                        <strong>
                          {vectorJob.phase === "cancelling"
                            ? "Pausing vectors..."
                            : `Vectors ${vectorJob.embedded.toLocaleString()} / ${vectorJob.total_missing.toLocaleString()}`}
                        </strong>
                        <span>{Math.round(vectorJob.percent)}%</span>
                      </div>
                      <div className="progress-bar-track">
                        <div
                          className="progress-bar-fill"
                          style={{ width: `${Math.max(5, vectorJob.percent)}%` }}
                        />
                      </div>
                      {vectorJob.detail && (
                        <div
                          className="small-muted"
                          style={{ marginTop: 4, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}
                          title={vectorJob.detail}
                        >
                          {vectorJob.detail}
                        </div>
                      )}
                      <div className="row" style={{ marginTop: 6 }}>
                        <button
                          type="button"
                          className="btn btn-sm btn-danger"
                          style={{ flex: 1 }}
                          onClick={() => void handleCancelVectorBuild()}
                        >
                          Pause Vector Index
                        </button>
                      </div>
                    </>
                  ) : (
                    <>
                      <div className="row-between">
                        <span>
                          <strong>Vectors ({vectorStats.model_name})</strong>
                        </span>
                        <span>
                          {vectorStats.coverage_percent}%{vectorStats.disk_mb > 0 ? ` · ${vectorStats.disk_mb} MB` : ""}
                        </span>
                      </div>
                      {vectorStats.missing_passages > 0 ? (
                        <div className="row" style={{ marginTop: 6 }}>
                          <button
                            type="button"
                            className="btn btn-sm btn-primary"
                            style={{ flex: 1 }}
                            disabled={refreshing || deletingWs || ocrRunning}
                            onClick={() => void handleStartVectorBuild()}
                          >
                            Build Vector Index ({vectorStats.missing_passages.toLocaleString()} left)
                          </button>
                        </div>
                      ) : (
                        <div className="small-muted" style={{ marginTop: 2 }}>
                          Full-corpus semantic search ready ({vectorStats.embedded_passages.toLocaleString()} passages).
                        </div>
                      )}
                    </>
                  )}
                </div>
              )}
            </>
          ) : (
            <div className="small-muted">No workspace added yet. Select a folder below to begin.</div>
          )}
        </div>

        {/* Persistent Chat History Panel */}
        {activeWorkspace && (
          <div className="section-card">
            <div className="section-header">
              <span className="section-title">Conversations</span>
              <button
                type="button"
                className="btn btn-sm"
                onClick={() => {
                  setMode("ask");
                  handleNewChat();
                }}
              >
                + New Chat
              </button>
            </div>
            {chatSessions.length === 0 ? (
              <div className="small-muted">
                Ask a question to start a saved multi-turn conversation for this workspace.
              </div>
            ) : (
              <div className="chat-list">
                {chatSessions.map((sess) => (
                  <div
                    key={sess.id}
                    className={`chat-item ${activeChatId === sess.id ? "active" : ""}`}
                    role="button"
                    tabIndex={0}
                    onClick={() => {
                      setMode("ask");
                      void handleSelectChatSession(sess.id);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === "Enter" || e.key === " ") {
                        e.preventDefault();
                        setMode("ask");
                        void handleSelectChatSession(sess.id);
                      }
                    }}
                    title={`${sess.title} (${sess.message_count} messages)`}
                  >
                    <span className="chat-item-title">{sess.title}</span>
                    <button
                      type="button"
                      className="chat-del-btn"
                      title="Delete conversation"
                      onClick={(e) => void handleDeleteChat(sess.id, e)}
                    >
                      ×
                    </button>
                  </div>
                ))}
              </div>
            )}
          </div>
        )}

        {/* Add Workspace Panel */}
        {showAddWs && (
          <form className="section-card" onSubmit={handleCreateWorkspace}>
            <div className="section-header">
              <span className="section-title">Add Workspace</span>
            </div>

            <button
              type="button"
              className="btn"
              onClick={handleBrowseFolder}
              disabled={creatingWs}
            >
              Browse folder...
            </button>

            <div>
              <label className="field-label" htmlFor="ws-name-input">
                Workspace name
              </label>
              <input
                id="ws-name-input"
                className="input"
                placeholder="e.g., Client Alpha"
                value={newWsName}
                onChange={(e) => setNewWsName(e.target.value)}
              />
            </div>

            <div>
              <label className="field-label" htmlFor="ws-path-input">
                Folder absolute path
              </label>
              <input
                id="ws-path-input"
                className="input"
                placeholder="e.g., C:\Users\You\Documents\Client"
                value={newWsPath}
                onChange={(e) => setNewWsPath(e.target.value)}
              />
            </div>

            {wsFormError && (
              <div className="alert alert-err" style={{ padding: "7px 9px", fontSize: "0.78rem" }}>
                {wsFormError}
              </div>
            )}

            <button type="submit" className="btn btn-primary" disabled={creatingWs}>
              {creatingWs ? "Indexing folder..." : "Create & Index"}
            </button>
          </form>
        )}

        {/* Local Model (Ollama) Panel */}
        <div className="section-card" style={{ marginTop: "auto" }}>
          <div className="section-header">
            <span className="section-title">Local AI (Ollama)</span>
            <button type="button" className="btn btn-sm" onClick={() => void loadSetup(false)}>
              Check
            </button>
          </div>

          <div className="row-between">
            {setupStatus?.ollama_running ? (
              <span className="pill pill-ok">Connected (localhost)</span>
            ) : (
              <span className="pill pill-warn">Unavailable</span>
            )}
            {setupStatus && setupStatus.system_ram_gb > 0 && (
              <span className="small-muted">{setupStatus.system_ram_gb} GB RAM</span>
            )}
          </div>

          <div>
            {setupStatus?.hybrid_search_ready ? (
              <span className="pill pill-ok" title={`Embeddings active via ${setupStatus.embedding_model}`}>
                Hybrid Search: {setupStatus.embedding_model}
              </span>
            ) : (
              <span className="pill pill-muted" title="Download nomic-embed-text in Setup & Models to enable semantic Hybrid Search">
                Search: FTS5 Keyword
              </span>
            )}
          </div>

          {setupStatus?.ollama_running && setupStatus.installed_models.length > 0 ? (
            <>
              <div>
                <label className="field-label" htmlFor="model-select">
                  Installed model
                </label>
                <select
                  id="model-select"
                  className="select"
                  value={selectedModel}
                  onChange={(e) => setSelectedModel(e.target.value)}
                >
                  {setupStatus.model_details.map((m) => (
                    <option key={m.name} value={m.name}>
                      {m.name} ({m.size_gb} GB)
                    </option>
                  ))}
                </select>
              </div>
              <div>
                <label className="field-label" htmlFor="custom-model">
                  Or enter model name
                </label>
                <input
                  id="custom-model"
                  className="input"
                  placeholder="e.g., phi3:mini"
                  value={customModel}
                  onChange={(e) => setCustomModel(e.target.value)}
                />
              </div>
            </>
          ) : (
            <div className="small-muted">
              Search and source excerpts work fully offline without Ollama.
            </div>
          )}

          <div className="row">
            {!setupStatus?.ollama_running && setupStatus?.ollama_installed && (
              <button
                type="button"
                className="btn btn-sm btn-primary"
                style={{ flex: 1 }}
                onClick={handleStartOllama}
                disabled={startingOllama}
              >
                {startingOllama ? "Starting..." : "Start Ollama"}
              </button>
            )}
            <button
              type="button"
              className="btn btn-sm"
              style={{ flex: 1 }}
              onClick={() => setShowSetupModal(true)}
            >
              Setup &amp; Models
            </button>
          </div>
        </div>

        {/* Index Storage Location Card */}
        {storageStatus && (
          <div className="section-card">
            <div className="section-header">
              <span className="section-title">Index Storage</span>
              <button
                type="button"
                className="btn btn-sm"
                disabled={refreshing || deletingWs || movingStorage}
                onClick={() => void handleOpenStorageModal()}
              >
                Change
              </button>
            </div>
            <div className="path-box" title={storageStatus.index_dir}>
              {storageStatus.index_dir}
            </div>
            <div className="row-between">
              <span className="small-muted">
                Index: {storageStatus.db_size_mb >= 1024
                  ? `${(storageStatus.db_size_mb / 1024).toFixed(2)} GB`
                  : `${storageStatus.db_size_mb.toFixed(1)} MB`}
              </span>
              <span
                className={`pill ${storageStatus.low_disk_space ? "pill-warn" : "pill-muted"}`}
                title="Free space on the drive storing index.db"
              >
                {storageStatus.free_space_gb} GB free
              </span>
            </div>
            {storageStatus.low_disk_space && (
              <div className="alert alert-warn" style={{ padding: "6px 8px", fontSize: "0.75rem" }}>
                Low disk space on this drive. Click <strong>Change</strong> to move your index to another drive (e.g., D:).
              </div>
            )}
          </div>
        )}
      </aside>

      {/* ---------------- MAIN VIEW ---------------- */}
      <main className="main">
        <div className="main-inner">
          {!activeWorkspace ? (
            <div className="empty-card">
              <h2>FileFetch</h2>
              <p style={{ color: "var(--text-muted)", marginTop: 0 }}>
                Index a folder of PDF (including scanned PDFs via offline OCR), Word (DOCX/DOC), PowerPoint (PPTX/PPT),
                Excel (XLSX/XLS), OpenDocument (ODT/ODS/ODP), Images (JPG/PNG/TIFF), Outlook &amp; Email (PST/MSG/EML),
                CSV/TSV, HTML, XML, RTF, and plain-text/config files on your Windows PC,
                ask questions naturally, verify cited excerpts, and open original files with one click.
              </p>
              <ol>
                <li>
                  Click <strong>Browse folder...</strong> in the left sidebar (or paste an absolute path) to add a workspace.
                </li>
                <li>Review indexing status (indexed, needs OCR, skipped, or failed files).</li>
                <li>
                  Use <strong>Ask</strong> for short citation-verified answers via local Ollama, or{" "}
                  <strong>Search</strong> for fast offline keyword, phrase, filename, and identifier lookup.
                </li>
                <li>
                  Click any <strong>[S#]</strong> citation chip to jump to its excerpt, then click{" "}
                  <strong>Open original</strong> to verify in Windows.
                </li>
              </ol>
            </div>
          ) : (
            <>
              <div className="workspace-banner">
                <div>
                  <h2>{activeWorkspace.name}</h2>
                  <div className="workspace-meta">
                    Searching only this workspace · {activeWorkspace.counts.indexed} indexed file(s) ·{" "}
                    {activeWorkspace.counts.total_passages} passage(s)
                  </div>
                </div>

                <div className="row">
                  <div className="segmented" role="tablist" aria-label="Workspace view">
                    <button
                      type="button"
                      className={activeView === "qa" && mode === "ask" ? "active" : ""}
                      onClick={() => {
                        setActiveView("qa");
                        setMode("ask");
                      }}
                    >
                      Ask
                    </button>
                    <button
                      type="button"
                      className={activeView === "qa" && mode === "search" ? "active" : ""}
                      onClick={() => {
                        setActiveView("qa");
                        setMode("search");
                      }}
                    >
                      Search
                    </button>
                    <button
                      type="button"
                      className={activeView === "intelligence" ? "active" : ""}
                      onClick={() => setActiveView("intelligence")}
                    >
                      Intelligence
                    </button>
                    <button
                      type="button"
                      className={activeView === "dashboard" ? "active" : ""}
                      onClick={() => setActiveView("dashboard")}
                    >
                      Dashboard
                    </button>
                  </div>

                  {securityStatus?.password_enabled && (
                    <button
                      type="button"
                      className="btn btn-sm"
                      onClick={() => void handleLockNow()}
                      title="Lock FileFetch immediately"
                    >
                      Lock
                    </button>
                  )}

                  {activeView === "qa" && (
                    <div className="row" style={{ gap: 5 }}>
                      <span className="small-muted">Sources</span>
                      <input
                        type="number"
                        className="input"
                        style={{ width: 64, height: 32 }}
                        min={1}
                        max={20}
                        value={topK}
                        onChange={(e) =>
                          setTopK(Math.min(20, Math.max(1, Number(e.target.value) || 6)))
                        }
                      />
                    </div>
                  )}
                </div>
              </div>

              {!activeWorkspace.folder_exists && (
                <div className="alert alert-err">
                  The folder <code>{activeWorkspace.folder_path}</code> could not be found on disk.
                </div>
              )}

              {refreshing && indexJob && indexJob.workspace_id === activeWorkspace.id && (
                <div className="alert alert-info row-between">
                  <span>
                    <strong>Indexing in progress ({Math.round(indexJob.percent)}%)</strong> —{" "}
                    {indexJob.scanned} of {indexJob.total_files} file(s) processed. You can already
                    search indexed files, though results may be incomplete until finished.
                  </span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => void handleCancelRefresh()}
                  >
                    Stop
                  </button>
                </div>
              )}

              {!refreshing && activeWorkspace.counts.total_files === 0 && (
                <div className="alert alert-info">
                  This folder is empty. Add supported documents (PDF, DOCX/DOC, PPTX/PPT, XLSX/XLS, ODT/ODS/ODP,
                  CSV/TSV, HTML, XML, RTF, EML, TXT/Markdown/JSON/YAML/LOG) and click <strong>Refresh</strong>.
                </div>
              )}

              {activeWorkspace.counts.total_files > 0 && activeWorkspace.counts.indexed === 0 && (
                <div className="alert alert-warn">
                  No searchable passages were indexed yet. Open <strong>View file statuses</strong> in
                  the sidebar to check for image-only PDFs (needs OCR), skipped files, or indexing failures.
                </div>
              )}

              {mode === "ask" && setupStatus && !setupStatus.ollama_running && (
                <div className="alert alert-info row-between">
                  <span>
                    Ollama is not running on localhost. Switch to <strong>Search</strong> mode, submit to
                    view ranked excerpts, or open Setup to start Ollama.
                  </span>
                  <button
                    type="button"
                    className="btn btn-sm"
                    onClick={() => setShowSetupModal(true)}
                  >
                    Setup Local AI
                  </button>
                </div>
              )}

              {activeView === "dashboard" ? (
                <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                  <div className="row-between">
                    <h3 className="sources-heading" style={{ margin: 0 }}>
                      Knowledge Base Dashboard — {activeWorkspace.name}
                    </h3>
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={dashboardLoading}
                      onClick={() => void loadDashboard(activeWorkspace.id)}
                    >
                      {dashboardLoading ? "Refreshing..." : "Refresh Stats"}
                    </button>
                  </div>

                  {dashboardData && (
                    <>
                      {/* KPI Grid */}
                      <div
                        style={{
                          display: "grid",
                          gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
                          gap: 10,
                        }}
                      >
                        <div className="section-card">
                          <span className="section-title">Indexed Files</span>
                          <strong style={{ fontSize: "1.35rem" }}>
                            {dashboardData.counts.indexed.toLocaleString()}
                          </strong>
                          <span className="small-muted">
                            of {dashboardData.counts.total_files.toLocaleString()} discovered
                          </span>
                        </div>
                        <div className="section-card">
                          <span className="section-title">Folders Scanned</span>
                          <strong style={{ fontSize: "1.35rem" }}>
                            {dashboardData.total_folders_scanned.toLocaleString()}
                          </strong>
                          <span className="small-muted">Preserved hierarchy</span>
                        </div>
                        <div className="section-card">
                          <span className="section-title">Storage Indexed</span>
                          <strong style={{ fontSize: "1.35rem" }}>
                            {dashboardData.indexed_storage_gb >= 1
                              ? `${dashboardData.indexed_storage_gb} GB`
                              : `${dashboardData.indexed_storage_mb} MB`}
                          </strong>
                          <span className="small-muted">
                            {dashboardData.counts.total_passages.toLocaleString()} passages
                          </span>
                        </div>
                        <div className="section-card">
                          <span className="section-title">OCR Status</span>
                          <strong style={{ fontSize: "1.35rem" }}>
                            {dashboardData.ocr_completed_files} done
                          </strong>
                          <span className="small-muted">
                            {dashboardData.counts.needs_ocr} queued
                            {dashboardData.avg_ocr_confidence !== null
                              ? ` · Avg ${dashboardData.avg_ocr_confidence}%`
                              : ""}
                          </span>
                        </div>
                        <div className="section-card">
                          <span className="section-title">Last Sync</span>
                          <strong style={{ fontSize: "0.92rem" }}>
                            {dashboardData.workspace.last_indexed_at
                              ? dashboardData.workspace.last_indexed_at.replace("T", " ").replace("+00:00", " UTC")
                              : "Never"}
                          </strong>
                          <span className="small-muted">
                            {dashboardData.chat_sessions_count} saved chat(s)
                          </span>
                        </div>
                        <div className="section-card">
                          <span className="section-title">Errors / Skipped</span>
                          <strong style={{ fontSize: "1.35rem" }}>
                            {dashboardData.counts.failed} / {dashboardData.counts.skipped}
                          </strong>
                          <span className="small-muted">
                            {dashboardData.earliest_doc_date && dashboardData.latest_doc_date
                              ? `${dashboardData.earliest_doc_date} → ${dashboardData.latest_doc_date}`
                              : "No doc dates yet"}
                          </span>
                        </div>
                      </div>

                      {/* Automatic Background Folder Sync Card */}
                      <div className="section-card">
                        <div className="section-header">
                          <span className="section-title">Automatic Background Sync</span>
                          <span
                            className={`pill ${
                              dashboardData.auto_sync.enabled ? "pill-ok" : "pill-muted"
                            }`}
                          >
                            {dashboardData.auto_sync.enabled ? "Watching Folder" : "Manual Only"}
                          </span>
                        </div>
                        <div className="row-between" style={{ flexWrap: "wrap", gap: 10 }}>
                          <label className="row" style={{ gap: 8, cursor: "pointer" }}>
                            <input
                              type="checkbox"
                              checked={dashboardData.auto_sync.enabled}
                              onChange={(e) => void handleToggleAutoSync(e.target.checked)}
                            />
                            <span>Automatically detect added, modified, or deleted files in this folder</span>
                          </label>
                          <div className="row" style={{ gap: 8 }}>
                            <select
                              className="select"
                              style={{ width: 120 }}
                              value={autoSyncInterval}
                              onChange={(e) => {
                                const secs = Number(e.target.value);
                                setAutoSyncInterval(secs);
                                if (dashboardData.auto_sync.enabled) {
                                  void handleToggleAutoSync(true, secs);
                                }
                              }}
                            >
                              <option value={15}>Every 15s</option>
                              <option value={30}>Every 30s</option>
                              <option value={60}>Every 1 min</option>
                              <option value={300}>Every 5 min</option>
                            </select>
                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={() => void handleCheckSyncNow()}
                            >
                              Check Now
                            </button>
                          </div>
                        </div>
                        <div className="small-muted">
                          Last check: {dashboardData.auto_sync.last_check_at || "Not checked yet"} ·
                          Last auto-sync: {dashboardData.auto_sync.last_auto_sync_at || "None"} ·
                          Changes found on last check: {dashboardData.auto_sync.last_changes_detected}
                        </div>
                      </div>

                      {/* Format Breakdown + Issues Side-by-Side */}
                      <div
                        style={{
                          display: "grid",
                          gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
                          gap: 12,
                        }}
                      >
                        <div className="section-card">
                          <span className="section-title">Indexed File Formats</span>
                          {dashboardData.by_extension.length === 0 ? (
                            <div className="small-muted">No indexed files yet.</div>
                          ) : (
                            <table className="files-table">
                              <thead>
                                <tr>
                                  <th>Format</th>
                                  <th>Files</th>
                                  <th>Passages</th>
                                  <th>Size</th>
                                </tr>
                              </thead>
                              <tbody>
                                {dashboardData.by_extension.map((row) => (
                                  <tr key={row.extension}>
                                    <td><code>{row.extension}</code></td>
                                    <td>{row.file_count}</td>
                                    <td>{row.passages}</td>
                                    <td>{row.size_mb} MB</td>
                                  </tr>
                                ))}
                              </tbody>
                            </table>
                          )}
                        </div>

                        <div className="section-card">
                          <span className="section-title">
                            Indexing Errors, Needs OCR &amp; Skipped ({dashboardData.issues.length})
                          </span>
                          {dashboardData.issues.length === 0 ? (
                            <div className="small-muted">All discovered files indexed cleanly with zero errors.</div>
                          ) : (
                            <div style={{ maxHeight: 240, overflowY: "auto" }}>
                              <table className="files-table">
                                <thead>
                                  <tr>
                                    <th>File</th>
                                    <th>Status</th>
                                    <th>Reason</th>
                                  </tr>
                                </thead>
                                <tbody>
                                  {dashboardData.issues.map((iss) => (
                                    <tr key={iss.id}>
                                      <td>{iss.relative_path}</td>
                                      <td>
                                        <span
                                          className={`pill ${
                                            iss.status === "failed"
                                              ? "pill-err"
                                              : iss.status === "needs_ocr"
                                              ? "pill-warn"
                                              : "pill-muted"
                                          }`}
                                        >
                                          {iss.status}
                                        </span>
                                      </td>
                                      <td className="small-muted">{iss.status_message}</td>
                                    </tr>
                                  ))}
                                </tbody>
                              </table>
                            </div>
                          )}
                        </div>
                      </div>

                      {/* Local Backup & Restore + Local App Password Lock */}
                      <div
                        style={{
                          display: "grid",
                          gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
                          gap: 12,
                        }}
                      >
                        <div className="section-card">
                          <span className="section-title">Local Knowledge-Base Backup &amp; Restore</span>
                          <div className="small-muted">
                            Creates an atomic, SHA-256 checksum-verified local <code>.zip</code> snapshot of your index, chat history, and semantic vectors.
                          </div>
                          <div className="row">
                            <input
                              className="input"
                              value={backupFolder}
                              onChange={(e) => setBackupFolder(e.target.value)}
                              placeholder="Backup folder (defaults to <index_dir>/backups)"
                            />
                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={async () => {
                                const res = await pickFolderNative(backupFolder || undefined);
                                if (res.folderPath) {
                                  setBackupFolder(res.folderPath);
                                  const l = await listBackupsApi(res.folderPath);
                                  setBackupsList(l.backups);
                                }
                              }}
                            >
                              Browse...
                            </button>
                          </div>
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            disabled={backupBusy}
                            onClick={() => void handleExportBackup()}
                          >
                            {backupBusy ? "Working..." : "Export Local Backup (.zip)"}
                          </button>
                          {backupFeedback && (
                            <div className="alert alert-info" style={{ margin: 0, fontSize: "0.8rem" }}>
                              {backupFeedback}
                            </div>
                          )}
                          {backupsList.length > 0 && (
                            <div style={{ display: "flex", flexDirection: "column", gap: 6 }}>
                              <div className="field-label" style={{ margin: 0 }}>
                                Available Local Backups ({backupsList.length})
                              </div>
                              {backupsList.slice(0, 6).map((b) => (
                                <div key={b.backup_path} className="row-between" style={{ fontSize: "0.8rem" }}>
                                  <span title={b.backup_path}>
                                    <strong>{b.filename}</strong> ({b.size_mb} MB · {b.workspace_count} ws)
                                  </span>
                                  <button
                                    type="button"
                                    className="btn btn-sm"
                                    disabled={backupBusy || refreshing || ocrRunning || vectorRunning}
                                    onClick={() => void handleRestoreBackup(b.backup_path)}
                                  >
                                    Restore
                                  </button>
                                </div>
                              ))}
                            </div>
                          )}
                        </div>

                        <form className="section-card" onSubmit={handleSetPassword}>
                          <div className="section-header">
                            <span className="section-title">Local App Password Lock</span>
                            <span
                              className={`pill ${
                                securityStatus?.password_enabled ? "pill-ok" : "pill-muted"
                              }`}
                            >
                              {securityStatus?.password_enabled ? "Enabled (scrypt)" : "Off"}
                            </span>
                          </div>
                          <div className="small-muted">
                            Optional local password protection (PBKDF/scrypt hashed strictly on this PC) to lock access to confidential documents and chat history.
                          </div>
                          {securityStatus?.password_enabled && (
                            <div>
                              <label className="field-label" htmlFor="cur-pass">
                                Current password
                              </label>
                              <input
                                id="cur-pass"
                                type="password"
                                className="input"
                                value={curPassInput}
                                onChange={(e) => setCurPassInput(e.target.value)}
                                placeholder="Enter current password..."
                              />
                            </div>
                          )}
                          <div>
                            <label className="field-label" htmlFor="new-pass">
                              {securityStatus?.password_enabled ? "New password" : "Set local password (min 4 chars)"}
                            </label>
                            <input
                              id="new-pass"
                              type="password"
                              className="input"
                              value={newPassInput}
                              onChange={(e) => setNewPassInput(e.target.value)}
                              placeholder="Enter new password..."
                            />
                          </div>
                          <div className="row">
                            <button
                              type="submit"
                              className="btn btn-primary btn-sm"
                              disabled={securityBusy || newPassInput.trim().length < 4}
                            >
                              {securityStatus?.password_enabled ? "Change Password" : "Enable Password Lock"}
                            </button>
                            {securityStatus?.password_enabled && (
                              <>
                                <button
                                  type="button"
                                  className="btn btn-sm"
                                  onClick={() => void handleLockNow()}
                                >
                                  Lock Now
                                </button>
                                <button
                                  type="button"
                                  className="btn btn-sm btn-danger"
                                  disabled={securityBusy || !curPassInput}
                                  onClick={() => void handleDisablePassword()}
                                >
                                  Disable
                                </button>
                              </>
                            )}
                          </div>
                          {securityFeedback && (
                            <div className="alert alert-info" style={{ margin: 0, fontSize: "0.8rem" }}>
                              {securityFeedback}
                            </div>
                          )}
                        </form>
                      </div>
                    </>
                  )}
                </div>
              ) : activeView === "intelligence" ? (
                <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                  {/* Sub-tab Bar */}
                  <div className="row-between" style={{ flexWrap: "wrap", gap: 8 }}>
                    <div className="segmented" role="tablist" aria-label="Cross-document intelligence">
                      <button
                        type="button"
                        className={intelTab === "timeline" ? "active" : ""}
                        onClick={() => setIntelTab("timeline")}
                      >
                        Timeline
                      </button>
                      <button
                        type="button"
                        className={intelTab === "compare" ? "active" : ""}
                        onClick={() => setIntelTab("compare")}
                      >
                        Compare Files
                      </button>
                      <button
                        type="button"
                        className={intelTab === "decisions" ? "active" : ""}
                        onClick={() => setIntelTab("decisions")}
                      >
                        Decisions &amp; Actions
                      </button>
                      <button
                        type="button"
                        className={intelTab === "duplicates" ? "active" : ""}
                        onClick={() => setIntelTab("duplicates")}
                      >
                        Duplicates &amp; Related
                      </button>
                    </div>
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={intelLoading}
                      onClick={() => void loadIntelligenceTab(intelTab, activeWorkspace.id)}
                    >
                      {intelLoading ? "Analyzing..." : "Refresh Analysis"}
                    </button>
                  </div>

                  {intelError && <div className="alert alert-err">{intelError}</div>}

                  {/* TAB 1: CHRONOLOGICAL TIMELINE */}
                  {intelTab === "timeline" && (
                    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                      <form
                        className="query-card"
                        onSubmit={(e) => {
                          e.preventDefault();
                          void loadIntelligenceTab("timeline", activeWorkspace.id, intelTopic);
                        }}
                      >
                        <div className="query-form">
                          <input
                            className="query-input"
                            placeholder="Filter timeline by project, person, or reference (leave blank for full workspace chronology)..."
                            value={intelTopic}
                            onChange={(e) => setIntelTopic(e.target.value)}
                          />
                          <button type="submit" className="btn btn-primary" disabled={intelLoading}>
                            Build Timeline
                          </button>
                        </div>
                      </form>

                      {timelineData && (
                        <>
                          <div className="pill-strip">
                            <span className="pill pill-ok">Events: {timelineData.total_events}</span>
                            <span className="pill pill-muted">Files: {timelineData.distinct_files}</span>
                            {timelineData.earliest_date && (
                              <span className="pill pill-muted">Earliest: {timelineData.earliest_date}</span>
                            )}
                            {timelineData.latest_date && (
                              <span className="pill pill-muted">Latest: {timelineData.latest_date}</span>
                            )}
                          </div>

                          {timelineData.events.length === 0 ? (
                            <div className="alert alert-info">
                              No dated events found for this filter. Try clearing the topic filter or indexing more records.
                            </div>
                          ) : (
                            <div className="source-list">
                              {timelineData.events.map((ev, idx) => (
                                <article key={`${ev.passage_id}-${ev.event_date}-${idx}`} className="source-card">
                                  <div className="source-top">
                                    <div>
                                      <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                                        <span className="source-id cited">{ev.event_date}</span>
                                        <span className="pill pill-muted">{ev.event_type}</span>
                                        <span className="source-filename">{ev.filename}</span>
                                        <span className="source-relpath">({ev.relative_path})</span>
                                      </div>
                                      <div className="source-location">
                                        {ev.location} · Date source: {ev.date_source.replace("_", " ")}
                                        {ev.email_sender ? ` · From: ${ev.email_sender}` : ""}
                                      </div>
                                    </div>
                                    <div className="row" style={{ gap: 6 }}>
                                      <button
                                        type="button"
                                        className="btn btn-sm"
                                        onClick={() =>
                                          void handleOpenPreviewByPath(ev.file_path, {
                                            passageId: ev.passage_id,
                                            page: ev.page ?? undefined,
                                          })
                                        }
                                      >
                                        Preview
                                      </button>
                                      <button
                                        type="button"
                                        className="btn btn-sm"
                                        onClick={() =>
                                          void openOriginalFileApi(activeWorkspace.id, ev.file_path).then((r) =>
                                            showToast(r.message)
                                          )
                                        }
                                      >
                                        Open
                                      </button>
                                    </div>
                                  </div>
                                  <div className="excerpt-box">{ev.snippet}</div>
                                </article>
                              ))}
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  )}

                  {/* TAB 2: TWO-DOCUMENT COMPARISON & DISCREPANCY DETECTOR */}
                  {intelTab === "compare" && (
                    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                      <form className="section-card" onSubmit={handleRunCompare}>
                        <div
                          style={{
                            display: "grid",
                            gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
                            gap: 10,
                          }}
                        >
                          <div>
                            <label className="field-label" htmlFor="compare-a">
                              Document A
                            </label>
                            <select
                              id="compare-a"
                              className="select"
                              value={compareFileA}
                              onChange={(e) => setCompareFileA(e.target.value ? Number(e.target.value) : "")}
                            >
                              <option value="">Select first file...</option>
                              {compareFilesList.map((f) => (
                                <option key={f.id} value={f.id}>
                                  {f.relative_path}
                                </option>
                              ))}
                            </select>
                          </div>
                          <div>
                            <label className="field-label" htmlFor="compare-b">
                              Document B
                            </label>
                            <select
                              id="compare-b"
                              className="select"
                              value={compareFileB}
                              onChange={(e) => setCompareFileB(e.target.value ? Number(e.target.value) : "")}
                            >
                              <option value="">Select second file...</option>
                              {compareFilesList.map((f) => (
                                <option key={f.id} value={f.id}>
                                  {f.relative_path}
                                </option>
                              ))}
                            </select>
                          </div>
                          <div>
                            <label className="field-label" htmlFor="compare-focus">
                              Optional focus topic
                            </label>
                            <input
                              id="compare-focus"
                              className="input"
                              placeholder="e.g., approval date, budget, scope"
                              value={compareFocus}
                              onChange={(e) => setCompareFocus(e.target.value)}
                            />
                          </div>
                        </div>
                        <div className="row-between">
                          <span className="small-muted">
                            Detects date, monetary figure, and reference code discrepancies offline (plus grounded local AI synthesis when Ollama is running).
                          </span>
                          <button
                            type="submit"
                            className="btn btn-primary"
                            disabled={intelLoading || !compareFileA || !compareFileB || compareFileA === compareFileB}
                          >
                            {intelLoading ? "Comparing..." : "Compare & Find Discrepancies"}
                          </button>
                        </div>
                      </form>

                      {compareResult && (
                        <>
                          <div className="pill-strip">
                            <span className="pill pill-muted">
                              Lexical overlap: {compareResult.lexical_overlap_percent}%
                            </span>
                            <span
                              className={`pill ${compareResult.discrepancies.length > 0 ? "pill-warn" : "pill-ok"}`}
                            >
                              {compareResult.discrepancies.length} discrepancy category(ies) found
                            </span>
                            {compareResult.shared_dates.length > 0 && (
                              <span className="pill pill-ok">
                                Shared dates: {compareResult.shared_dates.join(", ")}
                              </span>
                            )}
                          </div>

                          {compareResult.ai_summary && (
                            <div className="answer-card">
                              <div className="answer-card-header">
                                <span className="answer-card-title">Local AI Comparison Summary</span>
                                <span className="small-muted">
                                  [A#] {compareResult.file_a.filename} · [B#] {compareResult.file_b.filename}
                                </span>
                              </div>
                              <div className="answer-body" style={{ whiteSpace: "pre-wrap" }}>
                                {compareResult.ai_summary}
                              </div>
                            </div>
                          )}

                          {compareResult.discrepancies.length === 0 ? (
                            <div className="alert alert-info">
                              No date, monetary figure, or reference-code discrepancies detected between these two files.
                            </div>
                          ) : (
                            <div className="source-list">
                              {compareResult.discrepancies.map((disc, idx) => (
                                <article key={`${disc.category}-${idx}`} className="source-card">
                                  <div className="row-between" style={{ marginBottom: 6 }}>
                                    <strong>{disc.summary}</strong>
                                    <span
                                      className={`pill ${
                                        disc.severity === "high"
                                          ? "pill-err"
                                          : disc.severity === "medium"
                                          ? "pill-warn"
                                          : "pill-muted"
                                      }`}
                                    >
                                      {disc.category} · {disc.severity}
                                    </span>
                                  </div>
                                  <div
                                    style={{
                                      display: "grid",
                                      gridTemplateColumns: "1fr 1fr",
                                      gap: 10,
                                      fontSize: "0.83rem",
                                    }}
                                  >
                                    <div className="excerpt-box">
                                      <strong>Only in {compareResult.file_a.filename}:</strong>
                                      {disc.only_in_a.length === 0 ? (
                                        <div className="small-muted">None</div>
                                      ) : (
                                        disc.only_in_a.map((x, i) => (
                                          <div key={i}>
                                            • <code>{x.value}</code>{" "}
                                            <span className="small-muted">({x.location})</span>
                                          </div>
                                        ))
                                      )}
                                    </div>
                                    <div className="excerpt-box">
                                      <strong>Only in {compareResult.file_b.filename}:</strong>
                                      {disc.only_in_b.length === 0 ? (
                                        <div className="small-muted">None</div>
                                      ) : (
                                        disc.only_in_b.map((x, i) => (
                                          <div key={i}>
                                            • <code>{x.value}</code>{" "}
                                            <span className="small-muted">({x.location})</span>
                                          </div>
                                        ))
                                      )}
                                    </div>
                                  </div>
                                </article>
                              ))}
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  )}

                  {/* TAB 3: DECISIONS, APPROVALS & ACTION ITEMS */}
                  {intelTab === "decisions" && (
                    <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
                      <form
                        className="query-card"
                        onSubmit={(e) => {
                          e.preventDefault();
                          void loadIntelligenceTab("decisions", activeWorkspace.id, intelTopic);
                        }}
                      >
                        <div className="query-form">
                          <input
                            className="query-input"
                            placeholder="Filter approvals, decisions, MOMs & action items by topic..."
                            value={intelTopic}
                            onChange={(e) => setIntelTopic(e.target.value)}
                          />
                          <button type="submit" className="btn btn-primary" disabled={intelLoading}>
                            Extract
                          </button>
                        </div>
                      </form>

                      {decisionsData && (
                        <>
                          <div className="pill-strip">
                            <span className="pill pill-ok">Approvals: {decisionsData.counts.approval}</span>
                            <span className="pill pill-muted">Decisions: {decisionsData.counts.decision}</span>
                            <span className="pill pill-warn">Action Items: {decisionsData.counts.action_item}</span>
                            <span className="pill pill-muted">Meetings/MOMs: {decisionsData.counts.meeting}</span>
                          </div>
                          {decisionsData.items.length === 0 ? (
                            <div className="alert alert-info">
                              No explicit approvals, decisions, or action items detected for this filter.
                            </div>
                          ) : (
                            <div className="source-list">
                              {decisionsData.items.map((it, idx) => (
                                <article key={`${it.passage_id}-${idx}`} className="source-card">
                                  <div className="source-top">
                                    <div>
                                      <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                                        <span
                                          className={`pill ${
                                            it.kind === "approval"
                                              ? "pill-ok"
                                              : it.kind === "action_item"
                                              ? "pill-warn"
                                              : "pill-muted"
                                          }`}
                                        >
                                          {it.kind.replace("_", " ")}
                                        </span>
                                        {it.date && <span className="source-id">{it.date}</span>}
                                        {it.actor && (
                                          <span className="small-muted">
                                            <strong>By/Owner:</strong> {it.actor}
                                          </span>
                                        )}
                                        <span className="source-filename">{it.filename}</span>
                                      </div>
                                      <div className="source-location">
                                        {it.relative_path} · {it.location}
                                      </div>
                                    </div>
                                    <button
                                      type="button"
                                      className="btn btn-sm"
                                      onClick={() =>
                                        void handleOpenPreviewByPath(it.file_path, {
                                          passageId: it.passage_id,
                                          page: it.page ?? undefined,
                                        })
                                      }
                                    >
                                      Preview
                                    </button>
                                  </div>
                                  <div className="excerpt-box">{it.excerpt}</div>
                                </article>
                              ))}
                            </div>
                          )}
                        </>
                      )}
                    </div>
                  )}

                  {/* TAB 4: DUPLICATES & RELATED RECORD CLUSTERS */}
                  {intelTab === "duplicates" && duplicatesData && (
                    <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
                      <div className="pill-strip">
                        <span className="pill pill-warn">
                          Exact Duplicate Groups: {duplicatesData.exact_duplicate_groups.length}
                        </span>
                        <span className="pill pill-muted">
                          Duplicate Copies: {duplicatesData.duplicate_file_count} ({duplicatesData.reclaimable_mb} MB)
                        </span>
                        <span className="pill pill-ok">
                          Related Clusters: {duplicatesData.related_clusters.length}
                        </span>
                      </div>

                      <div>
                        <h3 className="sources-heading" style={{ marginBottom: 8 }}>
                          Related Cross-Document Clusters ({duplicatesData.related_clusters.length})
                        </h3>
                        {duplicatesData.related_clusters.length === 0 ? (
                          <div className="small-muted">No related multi-file clusters detected yet.</div>
                        ) : (
                          <div className="source-list">
                            {duplicatesData.related_clusters.map((cl, idx) => (
                              <article key={idx} className="source-card">
                                <div className="row-between" style={{ marginBottom: 6 }}>
                                  <strong>{cl.label}</strong>
                                  <span className="pill pill-ok">{cl.count} linked files</span>
                                </div>
                                <div className="small-muted" style={{ marginBottom: 8 }}>
                                  {cl.reason}
                                </div>
                                <div className="pill-strip">
                                  {cl.files.map((f) => (
                                    <button
                                      key={f.id}
                                      type="button"
                                      className="btn btn-sm"
                                      onClick={() => void handleOpenPreviewByPath(f.file_path)}
                                      title={f.relative_path}
                                    >
                                      {f.relative_path}
                                    </button>
                                  ))}
                                </div>
                              </article>
                            ))}
                          </div>
                        )}
                      </div>

                      <div>
                        <h3 className="sources-heading" style={{ marginBottom: 8 }}>
                          Exact Duplicate Files ({duplicatesData.exact_duplicate_groups.length})
                        </h3>
                        {duplicatesData.exact_duplicate_groups.length === 0 ? (
                          <div className="small-muted">No exact byte-identical duplicates found in this workspace.</div>
                        ) : (
                          <div className="source-list">
                            {duplicatesData.exact_duplicate_groups.map((grp) => (
                              <article key={grp.content_hash} className="source-card">
                                <div className="row-between" style={{ marginBottom: 6 }}>
                                  <strong>
                                    {grp.count} identical copies · SHA-256 {grp.content_hash}...
                                  </strong>
                                  <span className="small-muted">{formatBytes(grp.size_bytes)} each</span>
                                </div>
                                <div className="pill-strip">
                                  {grp.files.map((f) => (
                                    <button
                                      key={f.id}
                                      type="button"
                                      className="btn btn-sm"
                                      onClick={() => void handleOpenPreviewByPath(f.file_path)}
                                    >
                                      {f.relative_path}
                                    </button>
                                  ))}
                                </div>
                              </article>
                            ))}
                          </div>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              ) : (
                <>
              {/* Query Bar + Collapsible Structured Filters */}
              <div className="query-card">
                <form className="query-form" onSubmit={handleSubmitQuery}>
                  <input
                    ref={queryInputRef}
                    className="query-input"
                    value={queryText}
                    onChange={(e) => setQueryText(e.target.value)}
                    placeholder={
                      mode === "ask"
                        ? 'Ask a question (English / Hindi / Hinglish)... e.g., When was the MOM signed?  (Ctrl+K)'
                        : 'Search exact phrases, filenames, or IDs... e.g., DOC-104, delivery_status, "15 June"'
                    }
                  />
                  <button
                    type="button"
                    className={`btn btn-sm ${recordingVoice ? "btn-danger" : ""}`}
                    disabled={transcribingVoice || querying}
                    onClick={() => void handleToggleVoiceRecording()}
                    title={
                      voiceStatus?.stt_available
                        ? `Speak question locally (${voiceStatus.stt_engine}) — audio never leaves your PC`
                        : "Local voice input (install Whisper or enable Windows Speech)"
                    }
                    style={{ whiteSpace: "nowrap" }}
                  >
                    {recordingVoice
                      ? "Stop Mic"
                      : transcribingVoice
                      ? "Transcribing..."
                      : "Mic"}
                  </button>
                  <select
                    aria-label="Voice language"
                    className="select"
                    style={{ width: 76, height: 34, padding: "0 6px", fontSize: "0.78rem" }}
                    value={voiceLang}
                    onChange={(e) => setVoiceLang(e.target.value as "auto" | "en" | "hi")}
                    title="Voice recognition & speech language (English / Hindi)"
                  >
                    <option value="auto">Auto</option>
                    <option value="en">EN</option>
                    <option value="hi">HI</option>
                  </select>
                  <button
                    type="button"
                    className={`btn btn-sm ${activeFilterCount > 0 ? "btn-primary" : ""}`}
                    onClick={() => setShowFilters((v) => !v)}
                    title="Filter by file type, folder, date range, email sender, or OCR"
                    style={{ whiteSpace: "nowrap" }}
                  >
                    Filters{activeFilterCount > 0 ? ` (${activeFilterCount})` : ""}
                  </button>
                  <button
                    type="submit"
                    className="btn btn-primary query-submit"
                    disabled={querying || !queryText.trim()}
                  >
                    {querying ? (mode === "ask" ? "Answering..." : "Searching...") : mode === "ask" ? "Ask" : "Search"}
                  </button>
                </form>

                {mode === "ask" && voiceStatus?.tts_available && (
                  <div className="row-between" style={{ marginTop: 6, fontSize: "0.76rem" }}>
                    <label className="row" style={{ gap: 6, cursor: "pointer", color: "var(--text-muted)" }}>
                      <input
                        type="checkbox"
                        checked={autoSpeakAnswers}
                        onChange={(e) => setAutoSpeakAnswers(e.target.checked)}
                      />
                      <span>Speak verified answers aloud locally ({voiceStatus.tts_engine})</span>
                    </label>
                    {speakingAudio && (
                      <button type="button" className="btn btn-sm btn-danger" onClick={handleStopSpeaking}>
                        Stop Audio
                      </button>
                    )}
                  </div>
                )}

                {showFilters && (
                  <div
                    style={{
                      marginTop: 10,
                      paddingTop: 10,
                      borderTop: "1px solid var(--border)",
                      display: "grid",
                      gridTemplateColumns: "repeat(auto-fit, minmax(150px, 1fr))",
                      gap: 8,
                      alignItems: "end",
                    }}
                  >
                    <div>
                      <label className="field-label" htmlFor="filter-type">
                        File type
                      </label>
                      <select
                        id="filter-type"
                        className="select"
                        value={filterFileType}
                        onChange={(e) => setFilterFileType(e.target.value)}
                      >
                        <option value="all">All formats</option>
                        <option value="pdf">PDF documents</option>
                        <option value="word">Word (DOCX / DOC / RTF)</option>
                        <option value="excel">Excel / CSV</option>
                        <option value="slides">PowerPoint (PPTX / PPT)</option>
                        <option value="email">Emails (PST / MSG / EML)</option>
                        <option value="images">Images (JPG / PNG / TIFF)</option>
                        <option value="text">Text / Markdown / HTML</option>
                      </select>
                    </div>

                    <div>
                      <label className="field-label" htmlFor="filter-folder">
                        Folder
                      </label>
                      <select
                        id="filter-folder"
                        className="select"
                        value={filterFolder}
                        onChange={(e) => setFilterFolder(e.target.value)}
                      >
                        <option value="">All subfolders</option>
                        {(filterOptions?.folders ?? []).map((fld) => (
                          <option key={fld} value={fld}>
                            {fld}
                          </option>
                        ))}
                      </select>
                    </div>

                    <div>
                      <label className="field-label" htmlFor="filter-date-from">
                        Date from
                      </label>
                      <input
                        id="filter-date-from"
                        type="date"
                        className="input"
                        value={filterDateFrom}
                        onChange={(e) => setFilterDateFrom(e.target.value)}
                      />
                    </div>

                    <div>
                      <label className="field-label" htmlFor="filter-date-to">
                        Date to
                      </label>
                      <input
                        id="filter-date-to"
                        type="date"
                        className="input"
                        value={filterDateTo}
                        onChange={(e) => setFilterDateTo(e.target.value)}
                      />
                    </div>

                    <div>
                      <label className="field-label" htmlFor="filter-sender">
                        Email sender / subject
                      </label>
                      <input
                        id="filter-sender"
                        className="input"
                        placeholder="e.g., priya@..."
                        list="workspace-senders-list"
                        value={filterSender}
                        onChange={(e) => setFilterSender(e.target.value)}
                      />
                      {filterOptions && filterOptions.senders.length > 0 && (
                        <datalist id="workspace-senders-list">
                          {filterOptions.senders.map((s) => (
                            <option key={s} value={s} />
                          ))}
                        </datalist>
                      )}
                    </div>

                    <div className="row-between" style={{ gap: 6 }}>
                      <label className="row" style={{ gap: 6, cursor: "pointer", fontSize: "0.8rem" }}>
                        <input
                          type="checkbox"
                          checked={filterOcrOnly}
                          onChange={(e) => setFilterOcrOnly(e.target.checked)}
                        />
                        <span>OCR only</span>
                      </label>
                      {activeFilterCount > 0 && (
                        <button type="button" className="btn btn-sm" onClick={clearAllFilters}>
                          Clear
                        </button>
                      )}
                    </div>
                  </div>
                )}
              </div>

              {queryError && <div className="alert alert-err">{queryError}</div>}

              {/* Persistent Multi-Turn Chat Thread (Ask mode history) */}
              {mode === "ask" && loadingChat && (
                <div className="small-muted">Loading conversation history...</div>
              )}
              {mode === "ask" && chatMessages.length > 0 && (
                <div className="chat-thread">
                  {chatMessages.map((msg, mIdx) => {
                    const isLastAssistant =
                      msg.role === "assistant" &&
                      mIdx === chatMessages.length - 1 &&
                      !querying;
                    // When the latest assistant turn is already shown in the expanded result view below, avoid duplicating it
                    if (isLastAssistant && result && result.mode === "ask") {
                      return null;
                    }
                    if (msg.role === "user") {
                      return (
                        <div key={msg.id} className="chat-user-bubble">
                          {msg.content}
                        </div>
                      );
                    }
                    const payload = msg.answer_payload;
                    const msgSources = payload?.results ?? [];
                    const msgCited = new Set(payload?.cited_source_ids ?? []);
                    const msgValidIds = new Set(msgSources.map((s) => s.source_id));
                    const conf = payload?.confidence;
                    return (
                      <div key={msg.id} className="chat-assistant-turn">
                        <div className="answer-card">
                          <div className="answer-card-header">
                            <span className="answer-card-title">
                              {payload?.status === "answered"
                                ? "Verified Answer"
                                : payload?.status === "unverifiable"
                                ? "Unverified"
                                : "Assistant"}
                            </span>
                            <div className="row" style={{ gap: 6 }}>
                              {conf && (
                                <span
                                  className={`pill ${
                                    conf === "high"
                                      ? "pill-ok"
                                      : conf === "low"
                                      ? "pill-warn"
                                      : "pill-muted"
                                  }`}
                                  title={payload?.confidence_reason || ""}
                                >
                                  {conf === "high"
                                    ? "High confidence"
                                    : conf === "medium"
                                    ? "Medium confidence"
                                    : conf === "low"
                                    ? "Low confidence"
                                    : "Unverified"}
                                </span>
                              )}
                              {payload?.cited_source_ids && payload.cited_source_ids.length > 0 && (
                                <span className="small-muted">
                                  Cited: {payload.cited_source_ids.map((id) => `[${id}]`).join(", ")}
                                </span>
                              )}
                            </div>
                          </div>
                          {payload?.rewritten_query && (
                            <div className="small-muted" style={{ marginBottom: 6 }}>
                              Follow-up resolved as: <em>{payload.rewritten_query}</em>
                            </div>
                          )}
                          {payload?.answer ? (
                            <AnswerWithClickableCitations
                              text={payload.answer}
                              validIds={msgValidIds}
                              onJump={(sid) => {
                                const hit = msgSources.find((s) => s.source_id === sid);
                                if (hit) void handleOpenPreview(hit);
                              }}
                            />
                          ) : (
                            <div className="answer-body">{msg.content}</div>
                          )}
                          {msgSources.length > 0 && (
                            <div
                              className="pill-strip"
                              style={{ marginTop: 10, paddingTop: 8, borderTop: "1px solid var(--border)" }}
                            >
                              {msgSources.slice(0, 6).map((src) => {
                                const pg =
                                  typeof src.metadata?.page === "number" ? ` · p.${src.metadata.page}` : "";
                                return (
                                  <button
                                    key={`${msg.id}-${src.passage_id}`}
                                    type="button"
                                    className={`btn btn-sm ${msgCited.has(src.source_id) ? "btn-primary" : ""}`}
                                    onClick={() => void handleOpenPreview(src)}
                                    title={`${src.relative_path} — ${src.location}`}
                                  >
                                    [{src.source_id}] {src.filename}
                                    {pg}
                                  </button>
                                );
                              })}
                            </div>
                          )}
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}

              {/* Live One-Line Working Status Indicator (shown immediately while waiting) */}
              {querying && (
                <div className="alert alert-info row-between" style={{ padding: "8px 12px" }}>
                  <span>
                    <strong>Working:</strong>{" "}
                    {streamingStatus ||
                      (mode === "ask"
                        ? "Searching indexed files for matching passages..."
                        : "Searching indexed files...")}
                  </span>
                  <span className="small-muted" style={{ fontVariantNumeric: "tabular-nums" }}>
                    {queryElapsedSec}s
                  </span>
                </div>
              )}

              {/* Live Streaming Answer Draft */}
              {querying && mode === "ask" && streamingText && (
                <div className="answer-card">
                  <div className="answer-card-header">
                    <span className="answer-card-title">Drafting Answer</span>
                    <span className="small-muted">
                      {streamingHybrid ? "Hybrid Search (FTS5 + Embeddings)" : "Keyword Search (FTS5)"} · verifying citations on completion
                    </span>
                  </div>
                  <div className="answer-body">
                    {streamingText}
                    <span className="stream-cursor">▍</span>
                  </div>
                </div>
              )}

              {/* Answer Card / Status Banners */}
              {result && result.mode === "ask" && (
                <>
                  {result.status === "answered" && result.answer && (
                    <div className="answer-card">
                      <div className="answer-card-header">
                        <span className="answer-card-title">Verified Answer</span>
                        <div className="row" style={{ gap: 6 }}>
                          {result.confidence && (
                            <span
                              className={`pill ${
                                result.confidence === "high"
                                  ? "pill-ok"
                                  : result.confidence === "low"
                                  ? "pill-warn"
                                  : "pill-muted"
                              }`}
                              title={result.confidence_reason || ""}
                            >
                              {result.confidence === "high"
                                ? "High confidence"
                                : result.confidence === "medium"
                                ? "Medium confidence"
                                : result.confidence === "low"
                                ? "Low confidence — verify original"
                                : "Unverified"}
                            </span>
                          )}
                          <span className="small-muted">
                            {result.hybrid_used ? "Hybrid Search · " : ""}
                            Cited: {result.cited_source_ids.map((id) => `[${id}]`).join(", ")}
                          </span>
                          {voiceStatus?.tts_available && (
                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={() =>
                                speakingAudio
                                  ? handleStopSpeaking()
                                  : void handleSpeakText(result.answer || "")
                              }
                              title="Read this verified answer aloud using 100% local offline speech synthesis"
                            >
                              {speakingAudio ? "Stop Audio" : "Read Aloud"}
                            </button>
                          )}
                        </div>
                      </div>
                      {result.rewritten_query && (
                        <div className="small-muted" style={{ marginBottom: 6 }}>
                          Follow-up resolved as: <em>{result.rewritten_query}</em>
                        </div>
                      )}
                      {result.confidence_reason && (
                        <div className="small-muted" style={{ marginBottom: 6 }}>
                          Evidence: {result.confidence_reason}
                        </div>
                      )}
                      <AnswerWithClickableCitations
                        text={result.answer}
                        validIds={validResultIds}
                        onJump={handleJumpToCitation}
                      />
                    </div>
                  )}

                  {result.status === "unverifiable" && (
                    <div className="alert alert-info">
                      <strong>{result.answer || "I couldn’t verify this from the indexed files."}</strong>
                    </div>
                  )}

                  {result.status === "calculation_outside_mvp" && (
                    <div className="alert alert-warn">
                      <strong>Calculation outside MVP:</strong> {result.answer}
                    </div>
                  )}

                  {result.status === "citation_failed" && (
                    <div className="alert alert-warn">
                      {result.notice || "Citation verification failed. Showing verified excerpts only."}
                    </div>
                  )}

                  {result.status === "ollama_unavailable" && (
                    <div className="alert alert-info">
                      {result.notice || "Ollama unavailable. Showing ranked source excerpts below."}
                    </div>
                  )}

                  {result.status === "no_evidence" && result.notice && (
                    <div className="alert alert-info">{result.notice}</div>
                  )}
                </>
              )}

              {result && result.mode === "search" && result.notice && (
                <div className="alert alert-info">{result.notice}</div>
              )}

              {/* Source Cards (shown immediately while streaming or once final) */}
              {((result?.results?.length ?? 0) > 0 || streamingSources.length > 0) && (() => {
                const displaySources = result?.results?.length ? result.results : streamingSources;
                const displayMode = result ? result.mode : mode;
                const isHybrid = result ? Boolean(result.hybrid_used) : streamingHybrid;
                return (
                <>
                  <div className="row-between">
                    <h3 className="sources-heading">
                      {displayMode === "ask"
                        ? `Supporting Sources (${displaySources.length})`
                        : `Ranked Passages (${displaySources.length})`}
                    </h3>
                    <span className="small-muted">
                      {result?.hybrid_mode === "rerank"
                        ? "Ranked by FTS5 + Two-Stage Semantic Reranking"
                        : isHybrid
                        ? "Ranked by Hybrid FTS5 + Embeddings"
                        : "Ranked by SQLite FTS5"}
                    </span>
                  </div>
                  <div className="source-list">
                    {displaySources.map((item) => {
                      const isCited = citedSet.has(item.source_id);
                      const isFlashed = flashedSourceId === item.source_id;
                      const meta = item.metadata ?? {};
                      const ocrUsed = Boolean(meta.ocr_used);
                      const ocrConf =
                        typeof meta.ocr_confidence === "number" ? meta.ocr_confidence : null;
                      const lowOcrConf = Boolean(meta.low_ocr_confidence) || (ocrConf !== null && ocrConf < 75);
                      const emailFrom = typeof meta.from === "string" && meta.from ? meta.from : null;
                      const emailDate = typeof meta.date === "string" && meta.date ? meta.date : null;
                      return (
                        <article
                          key={`${item.passage_id}-${item.source_id}`}
                          id={`source-card-${item.source_id}`}
                          className={`source-card ${isCited ? "cited" : ""} ${isFlashed ? "flash" : ""}`}
                        >
                          <div className="source-top">
                            <div>
                              <div>
                                <span className={`source-id ${isCited ? "cited" : ""}`}>
                                  {item.source_id}
                                </span>
                                <span className="source-filename">{item.filename}</span>
                                {item.relative_path !== item.filename && (
                                  <span className="source-relpath">({item.relative_path})</span>
                                )}
                                {isCited && (
                                  <span
                                    className="small-muted"
                                    style={{ marginLeft: 8, color: "var(--primary)", fontWeight: 600 }}
                                  >
                                    · Cited
                                  </span>
                                )}
                                {ocrUsed && (
                                  <span
                                    className={`pill ${lowOcrConf ? "pill-warn" : "pill-muted"}`}
                                    style={{ marginLeft: 8, fontSize: "0.7rem" }}
                                    title={
                                      lowOcrConf
                                        ? "Low OCR confidence — open the original scanned file to double-check names, dates, and numbers."
                                        : "Extracted locally via offline OCR"
                                    }
                                  >
                                    {ocrConf !== null
                                      ? lowOcrConf
                                        ? `Low OCR · ${Math.round(ocrConf)}% — verify original`
                                        : `OCR · ${Math.round(ocrConf)}%`
                                      : "OCR"}
                                  </span>
                                )}
                              </div>
                              <div className="source-location">{item.location}</div>
                              {(emailFrom || emailDate) && (
                                <div className="small-muted" style={{ marginTop: 2 }}>
                                  {emailFrom ? `From: ${emailFrom}` : ""}
                                  {emailFrom && emailDate ? " · " : ""}
                                  {emailDate ? `Date: ${emailDate}` : ""}
                                </div>
                              )}
                            </div>

                            <div className="row" style={{ gap: 6 }}>
                              <button
                                type="button"
                                className="btn btn-sm"
                                disabled={loadingPreview}
                                onClick={() => void handleOpenPreview(item)}
                                title="Preview this document in-app at the exact cited page or passage"
                              >
                                {typeof meta.page === "number" ? `Preview p.${meta.page}` : "Preview"}
                              </button>
                              <button
                                type="button"
                                className="btn btn-sm"
                                onClick={() => void handleOpenOriginal(item)}
                              >
                                Open original
                              </button>
                            </div>
                          </div>

                          <div className="excerpt-box">
                            <HighlightedExcerpt text={item.content} query={submittedQuery} />
                          </div>
                        </article>
                      );
                    })}
                  </div>
                </>
                );
              })()}
                </>
              )}
            </>
          )}
        </div>
      </main>

      {/* ---------------- REMOVE WORKSPACE CONFIRMATION MODAL ---------------- */}
      {showDeleteModal && activeWorkspace && (
        <div
          className="modal-backdrop"
          onClick={() => {
            if (!deletingWs) setShowDeleteModal(false);
          }}
        >
          <div className="modal" style={{ maxWidth: 460 }} onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>Remove Workspace</h3>
              <button
                type="button"
                className="btn btn-sm"
                disabled={deletingWs}
                onClick={() => setShowDeleteModal(false)}
              >
                Close
              </button>
            </div>
            <div className="modal-body">
              <p style={{ margin: 0 }}>
                Remove <strong>{activeWorkspace.name}</strong> from FileFetch&apos;s search index?
              </p>
              <div className="alert alert-info" style={{ margin: 0 }}>
                Your original files in <code>{activeWorkspace.folder_path}</code> will{" "}
                <strong>never</strong> be modified or deleted. Removing large workspaces may take a
                few seconds while disk space is reclaimed.
              </div>
              {deletingWs && deleteProgress && (
                <div className="alert alert-info" style={{ margin: 0 }}>
                  <div className="row-between">
                    <strong>{deleteProgress.message}</strong>
                    <span>{Math.round(deleteProgress.percent)}%</span>
                  </div>
                  <div className="progress-bar-track">
                    <div
                      className="progress-bar-fill"
                      style={{ width: `${Math.max(5, deleteProgress.percent)}%` }}
                    />
                  </div>
                  {deleteProgress.total_passages > 0 && (
                    <div className="small-muted" style={{ marginTop: 4 }}>
                      {deleteProgress.deleted_passages.toLocaleString()} /{" "}
                      {deleteProgress.total_passages.toLocaleString()} indexed passages processed
                    </div>
                  )}
                </div>
              )}
            </div>
            <div className="modal-footer">
              <button
                type="button"
                className="btn"
                disabled={deletingWs}
                onClick={() => setShowDeleteModal(false)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="btn btn-danger"
                disabled={deletingWs}
                onClick={() => void handleConfirmDeleteWorkspace()}
              >
                {deletingWs ? "Removing & reclaiming space..." : "Remove from Index"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ---------------- FILE STATUSES MODAL ---------------- */}
      {showFilesModal && activeWorkspace && (
        <div className="modal-backdrop" onClick={() => setShowFilesModal(false)}>
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>File Statuses — {activeWorkspace.name}</h3>
              <button type="button" className="btn btn-sm" onClick={() => setShowFilesModal(false)}>
                Close
              </button>
            </div>
            <div className="modal-body">
              <input
                className="input"
                placeholder="Filter by filename, status (indexed, needs_ocr, failed, skipped)..."
                value={fileFilter}
                onChange={(e) => setFileFilter(e.target.value)}
              />
              {loadingFiles ? (
                <div className="small-muted">Loading file list...</div>
              ) : filteredFiles.length === 0 ? (
                <div className="small-muted">No matching files.</div>
              ) : (
                <table className="files-table">
                  <thead>
                    <tr>
                      <th>File</th>
                      <th>Status</th>
                      <th>Passages</th>
                      <th>Details</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filteredFiles.map((f) => (
                      <tr key={f.id}>
                        <td>{f.relative_path}</td>
                        <td>
                          <span
                            className={`pill ${
                              f.status === "indexed"
                                ? "pill-ok"
                                : f.status === "needs_ocr"
                                ? "pill-warn"
                                : f.status === "failed"
                                ? "pill-err"
                                : "pill-muted"
                            }`}
                          >
                            {f.status === "needs_ocr" ? "Needs OCR" : f.status}
                          </span>
                        </td>
                        <td>{f.passage_count}</td>
                        <td className="small-muted">{f.status_message}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              )}
            </div>
          </div>
        </div>
      )}

      {/* ---------------- LOCAL AI SETUP & MODEL MANAGER MODAL ---------------- */}
      {showSetupModal && (
        <div
          className="modal-backdrop"
          onClick={() => {
            if (!pullingModel && !installingOllama) {
              setShowSetupModal(false);
              setSetupDismissed(true);
            }
          }}
        >
          <div className="modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>Local AI Setup &amp; Model Manager (Ollama)</h3>
              <button
                type="button"
                className="btn btn-sm"
                disabled={Boolean(pullingModel) || installingOllama}
                onClick={() => {
                  setShowSetupModal(false);
                  setSetupDismissed(true);
                }}
              >
                Close
              </button>
            </div>
            <div className="modal-body">
              <div className="small-muted">
                All AI processing stays 100% on your PC via localhost Ollama. After downloading a
                model, Ask and Search both work completely offline.
              </div>

              {/* Step 1: Ollama Runtime */}
              <div className="model-card">
                <div>
                  <strong>1. Ollama Local Runtime</strong>
                  <div className="small-muted">
                    {setupStatus?.ollama_running
                      ? "Running on http://127.0.0.1:11434"
                      : setupStatus?.ollama_installed
                      ? "Installed, but currently stopped."
                      : "Not installed yet (required only for Ask mode; Search works without it)."}
                  </div>
                </div>
                <div>
                  {setupStatus?.ollama_running ? (
                    <span className="pill pill-ok">Ready</span>
                  ) : setupStatus?.ollama_installed ? (
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={handleStartOllama}
                      disabled={startingOllama}
                    >
                      {startingOllama ? "Starting..." : "Start Ollama"}
                    </button>
                  ) : (
                    <button
                      type="button"
                      className="btn btn-primary btn-sm"
                      onClick={handleInstallOllama}
                      disabled={installingOllama}
                    >
                      {installingOllama ? "Installing..." : "Install Ollama"}
                    </button>
                  )}
                </div>
              </div>

              {/* AI Storage Locations (choose D: or another drive before downloading) */}
              <div
                className="model-card"
                style={{ flexDirection: "column", alignItems: "stretch", gap: 8 }}
              >
                <div className="row-between">
                  <strong>Storage Locations for Ollama &amp; Models</strong>
                  {setupStatus?.ollama_models_free_gb != null && setupStatus.ollama_models_free_gb > 0 && (
                    <span className="small-muted">
                      {setupStatus.ollama_models_free_gb} GB free on models drive
                    </span>
                  )}
                </div>

                {!setupStatus?.ollama_installed && (
                  <div>
                    <label className="field-label" htmlFor="setup-ollama-dir">
                      Ollama install folder (~3–4 GB)
                    </label>
                    <div className="row">
                      <input
                        id="setup-ollama-dir"
                        className="input"
                        placeholder="e.g., D:\FileFetchData\ollama"
                        value={ollamaDirInput}
                        onChange={(e) => setOllamaDirInput(e.target.value)}
                        disabled={installingOllama || Boolean(pullingModel) || savingAiStorage}
                      />
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={installingOllama || Boolean(pullingModel) || savingAiStorage}
                        onClick={() => void handleBrowseAiFolder("ollama")}
                      >
                        Browse...
                      </button>
                    </div>
                  </div>
                )}

                <div>
                  <label className="field-label" htmlFor="setup-models-dir">
                    Local AI models folder (<code>OLLAMA_MODELS</code>, ~2.5+ GB)
                  </label>
                  <div className="row">
                    <input
                      id="setup-models-dir"
                      className="input"
                      placeholder="e.g., D:\FileFetchData\models"
                      value={modelsDirInput}
                      onChange={(e) => setModelsDirInput(e.target.value)}
                      disabled={installingOllama || Boolean(pullingModel) || savingAiStorage}
                    />
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={installingOllama || Boolean(pullingModel) || savingAiStorage}
                      onClick={() => void handleBrowseAiFolder("models")}
                    >
                      Browse...
                    </button>
                    <button
                      type="button"
                      className="btn btn-sm"
                      disabled={installingOllama || Boolean(pullingModel) || savingAiStorage}
                      onClick={() => void handleSaveAiStorage()}
                    >
                      {savingAiStorage ? "Saving..." : "Save"}
                    </button>
                  </div>
                </div>

                {storageStatus && storageStatus.drives.length > 1 && (
                  <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                    <span className="small-muted">Quick pick:</span>
                    {storageStatus.drives.map((d) => (
                      <button
                        key={d.drive}
                        type="button"
                        className="btn btn-sm"
                        disabled={installingOllama || Boolean(pullingModel) || savingAiStorage}
                        onClick={() => {
                          if (!setupStatus?.ollama_installed) {
                            setOllamaDirInput(`${d.suggested_path}\\ollama`);
                          }
                          setModelsDirInput(`${d.suggested_path}\\models`);
                        }}
                      >
                        {d.drive} ({d.free_gb} GB free)
                      </button>
                    ))}
                  </div>
                )}
              </div>

              {/* Step 2: Recommended Models */}
              <div>
                <div className="row-between" style={{ marginBottom: 6 }}>
                  <strong style={{ fontSize: "0.9rem" }}>2. Local Models</strong>
                  {setupStatus && setupStatus.system_ram_gb > 0 && (
                    <span className="small-muted">
                      System RAM: {setupStatus.system_ram_gb} GB total · {setupStatus.available_ram_gb} GB free
                    </span>
                  )}
                </div>

                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  {(setupStatus?.recommended_models ?? []).map((m) => (
                    <div key={m.name} className="model-card">
                      <div style={{ flex: 1 }}>
                        <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                          <strong>{m.label}</strong>
                          <code>{m.name}</code>
                          <span className="pill pill-muted">~{m.approx_size_gb} GB</span>
                          {m.recommended_default && <span className="pill pill-ok">Recommended</span>}
                          {!m.fits_current_ram && (
                            <span className="pill pill-warn">Low free RAM</span>
                          )}
                        </div>
                        <div className="small-muted" style={{ marginTop: 3 }}>
                          {m.description}
                        </div>
                      </div>
                      <div>
                        {m.installed ? (
                          m.kind === "embedding" ? (
                            <span className="pill pill-ok">Active</span>
                          ) : (
                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={() => {
                                setSelectedModel(m.name);
                                setCustomModel("");
                                showToast(`Selected ${m.name}`);
                              }}
                            >
                              {effectiveModel === m.name ? "Selected" : "Use"}
                            </button>
                          )
                        ) : (
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            disabled={!setupStatus?.ollama_running || Boolean(pullingModel)}
                            onClick={() => void handlePullModel(m.name)}
                          >
                            {pullingModel === m.name ? "Downloading..." : "Download"}
                          </button>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Custom model pull */}
              <div className="row">
                <input
                  className="input"
                  placeholder="Pull any other Ollama model (e.g., qwen2.5:3b, llama3.2:3b)"
                  value={customPullName}
                  onChange={(e) => setCustomPullName(e.target.value)}
                  disabled={!setupStatus?.ollama_running || Boolean(pullingModel)}
                />
                <button
                  type="button"
                  className="btn"
                  disabled={!setupStatus?.ollama_running || !customPullName.trim() || Boolean(pullingModel)}
                  onClick={() => void handlePullModel(customPullName)}
                >
                  Download
                </button>
              </div>

              {/* Live progress */}
              {pullingModel && pullProgress && (
                <div className="alert alert-info">
                  <div className="row-between">
                    <strong>
                      {planQueueInfo ? `${planQueueInfo} · ` : ""}
                      {pullingModel === "Ollama runtime"
                        ? pullProgress.status || "Installing Ollama..."
                        : `Downloading ${pullingModel}: ${pullProgress.status}`}
                    </strong>
                    <span>
                      {pullProgress.total && pullProgress.total > 0
                        ? `${formatBytes(pullProgress.completed)} / ${formatBytes(pullProgress.total)} (${pullProgress.percent ?? 0}%)`
                        : pullProgress.percent != null
                        ? `${pullProgress.percent}%`
                        : ""}
                    </span>
                  </div>
                  <div className="progress-bar-track">
                    <div
                      className="progress-bar-fill"
                      style={{ width: `${pullProgress.percent ?? 12}%` }}
                    />
                  </div>
                </div>
              )}

              {setupFeedback && <div className="alert alert-info">{setupFeedback}</div>}
            </div>
            <div className="modal-footer">
              <button
                type="button"
                className="btn"
                onClick={() => {
                  setShowSetupModal(false);
                  setSetupDismissed(true);
                  if (!pullingModel) {
                    void clearSetupPlanApi();
                  }
                }}
              >
                {pullingModel
                  ? "Minimize (continue downloading & use Search now)"
                  : "Continue to App (Search works offline)"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ---------------- INDEX STORAGE LOCATION MODAL ---------------- */}
      {showStorageModal && (
        <div
          className="modal-backdrop"
          onClick={() => {
            if (!movingStorage) setShowStorageModal(false);
          }}
        >
          <form
            className="modal"
            style={{ maxWidth: 520 }}
            onClick={(e) => e.stopPropagation()}
            onSubmit={handleMoveStorage}
          >
            <div className="modal-header">
              <h3>Index Storage Location</h3>
              <button
                type="button"
                className="btn btn-sm"
                disabled={movingStorage}
                onClick={() => setShowStorageModal(false)}
              >
                Close
              </button>
            </div>
            <div className="modal-body">
              <div className="small-muted">
                Choose where FileFetch stores its local search index (<code>index.db</code>).
                Moving it to a drive with more free space (such as <code>D:\FileFetchData</code>)
                keeps <code>C:</code> free while leaving your original document folders untouched.
              </div>

              {storageStatus && (
                <div className="alert alert-info" style={{ margin: 0 }}>
                  <div>
                    <strong>Current location:</strong> <code>{storageStatus.index_dir}</code>
                  </div>
                  <div className="small-muted" style={{ marginTop: 4 }}>
                    Index size:{" "}
                    {storageStatus.db_size_mb >= 1024
                      ? `${(storageStatus.db_size_mb / 1024).toFixed(2)} GB`
                      : `${storageStatus.db_size_mb.toFixed(1)} MB`}{" "}
                    · Drive free space: <strong>{storageStatus.free_space_gb} GB</strong> of{" "}
                    {storageStatus.total_space_gb} GB
                  </div>
                </div>
              )}

              {storageStatus && storageStatus.drives.length > 0 && (
                <div>
                  <div className="field-label">Quick-select drive</div>
                  <div className="row" style={{ flexWrap: "wrap", gap: 6 }}>
                    {storageStatus.drives.map((d) => (
                      <button
                        key={d.drive}
                        type="button"
                        className="btn btn-sm"
                        disabled={movingStorage}
                        onClick={() => setTargetStorageDir(d.suggested_path)}
                        title={`Use ${d.suggested_path}`}
                      >
                        {d.drive} ({d.free_gb} GB free)
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <div>
                <label className="field-label" htmlFor="storage-dir-input">
                  Destination folder (fixed internal drive recommended)
                </label>
                <div className="row">
                  <input
                    id="storage-dir-input"
                    className="input"
                    placeholder="e.g., D:\FileFetchData"
                    value={targetStorageDir}
                    onChange={(e) => setTargetStorageDir(e.target.value)}
                    disabled={movingStorage}
                  />
                  <button
                    type="button"
                    className="btn"
                    onClick={() => void handleBrowseStorageFolder()}
                    disabled={movingStorage}
                  >
                    Browse...
                  </button>
                </div>
              </div>

              <label className="row" style={{ gap: 8, cursor: "pointer", fontSize: "0.85rem" }}>
                <input
                  type="checkbox"
                  checked={moveExistingIndex}
                  onChange={(e) => setMoveExistingIndex(e.target.checked)}
                  disabled={movingStorage}
                />
                <span>Move existing workspaces to the new folder and free space on the old drive</span>
              </label>

              {storageError && <div className="alert alert-err">{storageError}</div>}
            </div>
            <div className="modal-footer">
              <button
                type="button"
                className="btn"
                disabled={movingStorage}
                onClick={() => setShowStorageModal(false)}
              >
                Cancel
              </button>
              <button type="submit" className="btn btn-primary" disabled={movingStorage}>
                {movingStorage ? "Moving index..." : "Save & Move Index"}
              </button>
            </div>
          </form>
        </div>
      )}

      {/* ---------------- OFFLINE OCR & LANGUAGES MODAL ---------------- */}
      {showOcrModal && (
        <div
          className="modal-backdrop"
          onClick={() => {
            if (!installingOcr) setShowOcrModal(false);
          }}
        >
          <div className="modal" style={{ maxWidth: 580 }} onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <h3>Offline Multilingual OCR &amp; Languages</h3>
              <button
                type="button"
                className="btn btn-sm"
                disabled={installingOcr}
                onClick={() => setShowOcrModal(false)}
              >
                Close
              </button>
            </div>
            <div className="modal-body">
              <div className="small-muted">
                100% local OCR for scanned PDFs and document images (JPG, PNG, TIFF, BMP, WEBP). No
                files are ever uploaded to the cloud.
              </div>

              <div className="model-card">
                <div>
                  <strong>Active OCR Engine</strong>
                  <div className="small-muted">
                    {ocrStatus?.active_engine === "tesseract"
                      ? `Tesseract OCR (${ocrStatus.installed_tesseract_languages.join(", ") || "eng"})`
                      : ocrStatus?.active_engine === "windows_ocr"
                      ? `Windows Built-in Offline OCR (${ocrStatus.windows_ocr_languages.map((l) => l.code).join(", ") || "English"})`
                      : "No local OCR engine detected yet."}
                  </div>
                </div>
                <span className={`pill ${ocrStatus?.available ? "pill-ok" : "pill-warn"}`}>
                  {ocrStatus?.active_engine === "tesseract"
                    ? "Tesseract Ready"
                    : ocrStatus?.active_engine === "windows_ocr"
                    ? "Windows OCR Ready"
                    : "Not Installed"}
                </span>
              </div>

              {ocrStatus?.active_engine === "windows_ocr" && (
                <div className="alert alert-info" style={{ margin: 0, fontSize: "0.82rem" }}>
                  Windows Built-in OCR already works offline right now for English. To read{" "}
                  <strong>Hindi &amp; regional Indian languages</strong> (Devanagari, Tamil, Telugu,
                  Bengali, Marathi, Gujarati, Kannada, Malayalam, Punjabi, Urdu) inside scanned PDFs
                  and images, select languages below and click <strong>Install Tesseract &amp; Language Packs</strong>.
                </div>
              )}

              <div>
                <div className="field-label" style={{ marginBottom: 6 }}>
                  Select OCR languages (English + Hindi + regional Indian scripts)
                </div>
                <div
                  style={{
                    display: "grid",
                    gridTemplateColumns: "repeat(2, minmax(0, 1fr))",
                    gap: 8,
                  }}
                >
                  {(ocrStatus?.language_catalog ?? []).map((lang) => {
                    const checked = selectedOcrLangs.includes(lang.code);
                    return (
                      <label
                        key={lang.code}
                        className="row-between"
                        style={{
                          border: "1px solid var(--border)",
                          borderRadius: 8,
                          padding: "7px 10px",
                          cursor: installingOcr ? "not-allowed" : "pointer",
                          background: checked ? "var(--bg-subtle)" : "transparent",
                          fontSize: "0.84rem",
                        }}
                      >
                        <span className="row" style={{ gap: 7 }}>
                          <input
                            type="checkbox"
                            checked={checked}
                            disabled={installingOcr}
                            onChange={() => handleToggleOcrLang(lang.code)}
                          />
                          <span>{lang.label}</span>
                        </span>
                        {lang.installed && <span className="pill pill-ok">Installed</span>}
                      </label>
                    );
                  })}
                </div>
              </div>

              {installingOcr && ocrInstallProgress && (
                <div className="alert alert-info" style={{ margin: 0 }}>
                  <div className="row-between">
                    <strong>{ocrInstallProgress.status || "Setting up offline OCR..."}</strong>
                    {typeof ocrInstallProgress.percent === "number" && (
                      <span>{Math.round(ocrInstallProgress.percent)}%</span>
                    )}
                  </div>
                  <div className="progress-bar-track">
                    <div
                      className="progress-bar-fill"
                      style={{ width: `${Math.max(5, ocrInstallProgress.percent ?? 10)}%` }}
                    />
                  </div>
                  {ocrInstallProgress.total ? (
                    <div className="small-muted" style={{ marginTop: 4 }}>
                      {formatBytes(ocrInstallProgress.completed)} / {formatBytes(ocrInstallProgress.total)}
                    </div>
                  ) : null}
                </div>
              )}

              {ocrFeedback && (
                <div className="alert alert-info" style={{ margin: 0 }}>
                  {ocrFeedback}
                </div>
              )}
            </div>
            <div className="modal-footer">
              <button
                type="button"
                className="btn"
                disabled={savingOcrLangs || installingOcr}
                onClick={() => void handleSaveOcrLangs()}
              >
                {savingOcrLangs ? "Saving..." : "Save Language Selection"}
              </button>
              <button
                type="button"
                className="btn btn-primary"
                disabled={installingOcr || savingOcrLangs}
                onClick={() => void handleInstallOcr()}
              >
                {installingOcr
                  ? "Installing OCR packs..."
                  : ocrStatus?.tesseract_installed
                  ? "Download Missing Language Packs"
                  : "Install Tesseract & Language Packs"}
              </button>
            </div>
          </div>
        </div>
      )}

      {/* ---------------- IN-APP DOCUMENT / PDF-AT-PAGE / EMAIL PREVIEW MODAL ---------------- */}
      {previewPayload && activeWorkspace && (
        <div
          className="modal-backdrop"
          onClick={() => {
            setPreviewPayload(null);
            setPreviewError(null);
          }}
        >
          <div className="modal preview-modal" onClick={(e) => e.stopPropagation()}>
            <div className="modal-header">
              <div style={{ minWidth: 0 }}>
                <h3 style={{ margin: 0, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                  {previewPayload.filename}
                </h3>
                <div className="small-muted" style={{ marginTop: 2 }}>
                  {previewPayload.relative_path}
                  {previewPayload.doc_date ? ` · Doc date: ${previewPayload.doc_date}` : ""}
                  {previewPayload.ocr_used && previewPayload.ocr_confidence !== null
                    ? ` · OCR ${Math.round(previewPayload.ocr_confidence)}%`
                    : ""}
                </div>
              </div>
              <div className="row" style={{ gap: 6 }}>
                <button
                  type="button"
                  className="btn btn-sm btn-primary"
                  onClick={() =>
                    void openOriginalFileApi(activeWorkspace.id, previewPayload.file_path).then((r) =>
                      showToast(r.message)
                    )
                  }
                >
                  Open in Windows
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() => {
                    setPreviewPayload(null);
                    setPreviewError(null);
                  }}
                >
                  Close
                </button>
              </div>
            </div>

            <div className="modal-body" style={{ overflowY: "auto" }}>
              {previewError && <div className="alert alert-err">{previewError}</div>}

              {/* Email header metadata card when viewing .eml/.msg/.pst */}
              {(previewPayload.email_subject || previewPayload.email_sender || previewPayload.email_timestamp) && (
                <div className="alert alert-info" style={{ margin: 0, fontSize: "0.84rem" }}>
                  {previewPayload.email_subject && (
                    <div>
                      <strong>Subject:</strong> {previewPayload.email_subject}
                    </div>
                  )}
                  {previewPayload.email_sender && (
                    <div>
                      <strong>From:</strong> {previewPayload.email_sender}
                    </div>
                  )}
                  {previewPayload.email_recipient && (
                    <div>
                      <strong>To:</strong> {previewPayload.email_recipient}
                    </div>
                  )}
                  {previewPayload.email_timestamp && (
                    <div>
                      <strong>Date:</strong> {previewPayload.email_timestamp}
                    </div>
                  )}
                </div>
              )}

              {/* Visual PDF-at-Page or Image/TIFF Frame Renderer */}
              {(previewPayload.preview_kind === "pdf" || previewPayload.preview_kind === "image") && (
                <>
                  <div className="row-between">
                    <div className="row" style={{ gap: 6 }}>
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={previewPage <= 1}
                        onClick={() => setPreviewPage((p) => Math.max(1, p - 1))}
                      >
                        ← Prev
                      </button>
                      <span className="small-muted" style={{ fontWeight: 600 }}>
                        Page {previewPage} of {previewPayload.total_pages}
                      </span>
                      <button
                        type="button"
                        className="btn btn-sm"
                        disabled={previewPage >= previewPayload.total_pages}
                        onClick={() => setPreviewPage((p) => Math.min(previewPayload.total_pages, p + 1))}
                      >
                        Next →
                      </button>
                    </div>
                    <span className="small-muted">Rendered locally (100% offline, read-only)</span>
                  </div>
                  <div className="preview-image-frame">
                    <img
                      src={
                        previewPayload.preview_kind === "pdf"
                          ? getPdfPagePreviewUrl(activeWorkspace.id, previewPayload.file_path, previewPage)
                          : getImagePreviewUrl(activeWorkspace.id, previewPayload.file_path, previewPage)
                      }
                      alt={`${previewPayload.filename} — Page ${previewPage}`}
                    />
                  </div>
                </>
              )}

              {/* Indexed passages with exact cited passage highlighted */}
              {previewPayload.passages.length > 0 && (
                <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
                  <div className="field-label" style={{ margin: 0 }}>
                    {previewPayload.preview_kind === "pdf" || previewPayload.preview_kind === "image"
                      ? `Extracted Text Passages (${previewPayload.passages.length})`
                      : `Document Passages (${previewPayload.passages.length})`}
                  </div>
                  {previewPayload.passages.map((p) => (
                    <div
                      key={p.passage_id}
                      className={`preview-passage-block ${p.highlighted ? "highlighted" : ""}`}
                    >
                      <div className="row-between" style={{ marginBottom: 4 }}>
                        <strong style={{ fontSize: "0.8rem", color: "var(--primary)" }}>
                          {p.location}
                        </strong>
                        {p.highlighted && <span className="pill pill-ok">Cited passage</span>}
                      </div>
                      <div style={{ whiteSpace: "pre-wrap", fontSize: "0.84rem" }}>{p.content}</div>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </div>
        </div>
      )}

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
