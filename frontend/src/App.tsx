import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  cancelRefreshAsyncApi,
  clearSetupPlanApi,
  createWorkspaceAsync,
  deleteWorkspaceStreamApi,
  fetchIndexStatusApi,
  fetchSetupStatus,
  fetchStorageStatusApi,
  fetchWorkspaceFiles,
  fetchWorkspaces,
  installOllamaStreamApi,
  moveStorageApi,
  openOriginalFileApi,
  pickFolderNative,
  pullModelStreamApi,
  runQueryStreamApi,
  startOllamaApi,
  startRefreshAsyncApi,
  updateAIStorageApi,
} from "./api";
import type {
  AnswerResponse,
  DeleteProgressEvent,
  IndexedFileItem,
  IndexJobStatus,
  PullProgressEvent,
  RefreshSummary,
  SearchResultItem,
  SetupStatus,
  StorageStatus,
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

  useEffect(() => {
    void loadWorkspaces();
    void loadSetup(true);
    void loadStorage();
  }, [loadWorkspaces, loadSetup, loadStorage]);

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
  };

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

    try {
      await runQueryStreamApi(
        {
          workspace_id: activeWorkspace.id,
          query: q,
          mode,
          model_name: effectiveModel,
          top_k: topK,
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
            setResult(ev.result);
            setStreamingText("");
            setStreamingStatus(null);
            setStreamingSources([]);
          }
        }
      );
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

              {activeWorkspace.counts.needs_ocr > 0 && (
                <div className="alert alert-warn" style={{ padding: "7px 9px", fontSize: "0.78rem" }}>
                  {activeWorkspace.counts.needs_ocr} image-only PDF(s) flagged as needing OCR. Other files stay searchable.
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
                  disabled={refreshing}
                  onClick={() => void handleRefresh(true)}
                  title="Re-hash and re-extract every file in this workspace"
                >
                  Full Re-index
                </button>
              </div>
            </>
          ) : (
            <div className="small-muted">No workspace added yet. Select a folder below to begin.</div>
          )}
        </div>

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
                Index a folder of PDF, Word (DOCX/DOC), PowerPoint (PPTX/PPT), Excel (XLSX/XLS), OpenDocument (ODT/ODS/ODP),
                CSV/TSV, HTML, XML, RTF, Email (EML), and plain-text/config files on your Windows PC,
                ask questions in plain English, verify cited excerpts, and open original files with one click.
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
                  <div className="segmented" role="tablist" aria-label="Query mode">
                    <button
                      type="button"
                      className={mode === "ask" ? "active" : ""}
                      onClick={() => setMode("ask")}
                    >
                      Ask
                    </button>
                    <button
                      type="button"
                      className={mode === "search" ? "active" : ""}
                      onClick={() => setMode("search")}
                    >
                      Search
                    </button>
                  </div>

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

              {/* Query Bar */}
              <div className="query-card">
                <form className="query-form" onSubmit={handleSubmitQuery}>
                  <input
                    ref={queryInputRef}
                    className="query-input"
                    value={queryText}
                    onChange={(e) => setQueryText(e.target.value)}
                    placeholder={
                      mode === "ask"
                        ? 'Ask a question... e.g., When is the handover?  (Ctrl+K)'
                        : 'Search exact phrases, filenames, or IDs... e.g., DOC-104, delivery_status, "15 June"'
                    }
                  />
                  <button
                    type="submit"
                    className="btn btn-primary query-submit"
                    disabled={querying || !queryText.trim()}
                  >
                    {querying ? (mode === "ask" ? "Answering..." : "Searching...") : mode === "ask" ? "Ask" : "Search"}
                  </button>
                </form>
              </div>

              {queryError && <div className="alert alert-err">{queryError}</div>}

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
                        <span className="small-muted">
                          {result.hybrid_used ? "Hybrid Search · " : ""}
                          Cited: {result.cited_source_ids.map((id) => `[${id}]`).join(", ")}
                        </span>
                      </div>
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
                              </div>
                              <div className="source-location">{item.location}</div>
                            </div>

                            <button
                              type="button"
                              className="btn btn-sm"
                              onClick={() => void handleOpenOriginal(item)}
                            >
                              Open original
                            </button>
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

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
