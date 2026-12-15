import React, { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  Archive,
  ArchiveRestore,
  Check,
  CheckCircle2,
  CheckSquare,
  ChevronDown,
  ChevronRight,
  Copy,
  Download,
  Edit3,
  FolderPlus,
  GitCompare,
  Layers,
  LayoutGrid,
  List,
  Loader2,
  RotateCcw,
  Search,
  Sparkles,
  Square,
  Star,
  Trash2,
  X,
} from "lucide-react";
import { studioApi } from "../api";
import type { CollectionRecord, CompareReport, JobRecord, LibraryStorageSummary } from "../types";

interface Props {
  open: boolean;
  embedded?: boolean;
  onClose: () => void;
  jobs: JobRecord[];
  collections: CollectionRecord[];
  selectedJobId: string | null;
  onSelectJob: (jobId: string) => void;
  onSelectVariant: (variant: string) => void;
  onReuseJobSettings: (job: JobRecord) => void;
  onRefresh: () => Promise<void>;
  onError: (msg: string) => void;
}

type LibraryFilter = "all" | "completed" | "favorites" | "archived" | "failed";
type SortBy = "newest" | "oldest" | "name" | "faces" | "size";
type ViewMode = "list" | "grid";

const ACTIVE_STATUSES = new Set([
  "CUTOUT_PROCESSING",
  "QUEUED",
  "PREPARING_MODELS",
  "RUNNING",
  "TRANSFERRING_GLB",
  "VALIDATING",
]);

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0\u00A0MB";
  if (bytes >= 1_000_000_000) return `${(bytes / 1_000_000_000).toFixed(2)}\u00A0GB`;
  if (bytes >= 1_000_000) return `${(bytes / 1_000_000).toFixed(1)}\u00A0MB`;
  return `${Math.max(1, Math.round(bytes / 1000))}\u00A0KB`;
}

function formatModelLabel(model: string): string {
  if (model === "pixal3d") return "Pixal3D";
  if (model === "pixal3d_multiview") return "Pixal3D Multi-View";
  if (model === "trellis2") return "TRELLIS.2";
  return model;
}

function formatPresetLabel(raw: string): string {
  const map: Record<string, string> = {
    maximum_quality: "Maximum Quality",
    balanced_fast: "Balanced Fast",
    hard_surface_cad: "Hard Surface",
    organic_sculpt: "Organic Sculpt",
    gpt_suggested: "Recommended",
  };
  if (map[raw]) return map[raw];
  return raw
    .replace(/[_-]+/g, " ")
    .replace(/\b\w/g, (c) => c.toUpperCase());
}

function getJobDisplayName(j: JobRecord): string {
  return (j.display_name || "").trim() || j.source_filename;
}

function getJobSizeBytes(j: JobRecord, storage: LibraryStorageSummary | null): number {
  const fromMap = storage?.per_job_bytes?.[j.id];
  if (typeof fromMap === "number") return fromMap;
  const masterBytes = j.metrics?.glb_report?.file_size_bytes || 0;
  const derivBytes = Object.values(j.derivatives || {}).reduce((acc, d) => acc + (d?.size_bytes || 0), 0);
  return masterBytes + derivBytes;
}

export const AssetLibraryDrawer: React.FC<Props> = ({
  open,
  embedded = false,
  onClose,
  jobs,
  collections,
  selectedJobId,
  onSelectJob,
  onSelectVariant,
  onReuseJobSettings,
  onRefresh,
  onError,
}) => {
  const [viewMode, setViewMode] = useState<ViewMode>("list");
  const [groupVersions, setGroupVersions] = useState(true);
  const [expandedGroups, setExpandedGroups] = useState<Record<string, boolean>>({});

  const [search, setSearch] = useState("");
  const [filter, setFilter] = useState<LibraryFilter>("all");
  const [collectionFilter, setCollectionFilter] = useState<string>("all");
  const [sortBy, setSortBy] = useState<SortBy>("newest");

  const [bulkMode, setBulkMode] = useState(false);
  const [selectedIds, setSelectedIds] = useState<Record<string, boolean>>({});
  const [editingId, setEditingId] = useState<string | null>(null);
  const [nameDraft, setNameDraft] = useState("");

  const [storage, setStorage] = useState<LibraryStorageSummary | null>(null);
  const [busy, setBusy] = useState(false);

  const [newColOpen, setNewColOpen] = useState(false);
  const [newColName, setNewColName] = useState("");
  const [newColColor, setNewColColor] = useState("#38bdf8");

  const [errorModalJob, setErrorModalJob] = useState<JobRecord | null>(null);
  const [compareState, setCompareState] = useState<{
    title: string;
    report: CompareReport;
  } | null>(null);

  const [confirmState, setConfirmState] = useState<{
    title: string;
    detail: string;
    onConfirm: () => Promise<void>;
  } | null>(null);

  const loadStorage = useCallback(async () => {
    try {
      const s = await studioApi.getLibraryStorage();
      setStorage(s);
    } catch {
      // Non-fatal
    }
  }, []);

  useEffect(() => {
    if (open) {
      void loadStorage();
    }
  }, [open, jobs.length, loadStorage]);

  const collectionMap = useMemo(() => {
    const m = new Map<string, CollectionRecord>();
    for (const c of collections) m.set(c.id, c);
    return m;
  }, [collections]);

  const filteredJobs = useMemo(() => {
    const q = search.trim().toLowerCase();
    const list = jobs.filter((j) => {
      const isArchived = Boolean(j.is_archived);
      if (filter === "archived") {
        if (!isArchived) return false;
      } else if (filter !== "all" || isArchived) {
        if (filter === "all" && isArchived) return false;
        if (filter === "completed" && (j.status !== "COMPLETED" || isArchived)) return false;
        if (filter === "favorites" && (!j.is_favorite || isArchived)) return false;
        if (
          filter === "failed" &&
          (!["FAILED", "FAILED_OOM", "CANCELLED"].includes(j.status) || isArchived)
        ) {
          return false;
        }
      }

      if (collectionFilter === "unassigned") {
        if (j.collection_id) return false;
      } else if (collectionFilter !== "all") {
        if (j.collection_id !== collectionFilter) return false;
      }

      if (q) {
        const rawParams = (j.params || {}) as Record<string, unknown>;
        const presetName = typeof rawParams._preset_name === "string" ? rawParams._preset_name : "";
        const hay = `${getJobDisplayName(j)} ${j.source_filename} ${j.model} ${presetName} ${j.id}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    list.sort((a, b) => {
      if (sortBy === "newest") return b.created_at - a.created_at;
      if (sortBy === "oldest") return a.created_at - b.created_at;
      if (sortBy === "name") return getJobDisplayName(a).localeCompare(getJobDisplayName(b));
      if (sortBy === "faces") {
        const fa = a.quality_report?.final_glb_faces ?? 0;
        const fb = b.quality_report?.final_glb_faces ?? 0;
        return fb - fa;
      }
      return getJobSizeBytes(b, storage) - getJobSizeBytes(a, storage);
    });
    return list;
  }, [jobs, filter, collectionFilter, search, sortBy, storage]);

  const groupedEntries = useMemo(() => {
    if (!groupVersions) {
      return filteredJobs.map((j) => ({ key: j.id, lead: j, versions: [j] }));
    }
    const groups = new Map<string, JobRecord[]>();
    for (const j of filteredJobs) {
      const gk = j.asset_group_id || j.source_filename || j.id;
      const arr = groups.get(gk);
      if (arr) arr.push(j);
      else groups.set(gk, [j]);
    }
    return Array.from(groups.entries()).map(([key, versions]) => {
      const sorted = [...versions].sort((a, b) => b.created_at - a.created_at);
      return { key, lead: sorted[0], versions: sorted };
    });
  }, [filteredJobs, groupVersions]);

  if (!open) return null;

  const selectedList = Object.keys(selectedIds).filter((id) => selectedIds[id]);
  const selectedDeletable = selectedList.filter((id) => {
    const job = jobs.find((j) => j.id === id);
    return job && !ACTIVE_STATUSES.has(job.status);
  });

  const handleRenameSubmit = async (job: JobRecord) => {
    const trimmed = nameDraft.trim();
    setEditingId(null);
    if (!trimmed || trimmed === getJobDisplayName(job)) return;
    try {
      await studioApi.updateJobMetadata(job.id, { display_name: trimmed });
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleToggleFavorite = async (job: JobRecord) => {
    try {
      await studioApi.updateJobMetadata(job.id, { is_favorite: !job.is_favorite });
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleToggleArchive = async (job: JobRecord) => {
    try {
      await studioApi.updateJobMetadata(job.id, { is_archived: !job.is_archived });
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleAssignCollection = async (job: JobRecord, colId: string) => {
    try {
      await studioApi.updateJobMetadata(
        job.id,
        colId ? { collection_id: colId } : { clear_collection: true }
      );
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleRetry = async (job: JobRecord) => {
    setBusy(true);
    try {
      const created = await studioApi.retryJob(job.id, false);
      onSelectJob(created.id);
      await onRefresh();
      await loadStorage();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleCompare = async (job: JobRecord, sibling?: JobRecord) => {
    if (job.status !== "COMPLETED") return;
    setBusy(true);
    try {
      if (sibling && sibling.id !== job.id && sibling.status === "COMPLETED") {
        const rep = await studioApi.compareJobs(sibling.id, {
          other_job_id: job.id,
          variant_a: "master",
          variant_b: "master",
        });
        setCompareState({
          title: `${getJobDisplayName(sibling)} → ${getJobDisplayName(job)}`,
          report: rep,
        });
      } else if (job.derivatives?.refined_hard_surface) {
        const rep = await studioApi.compareJobs(job.id, {
          variant_a: "master",
          variant_b: "refined_hard_surface",
        });
        setCompareState({
          title: `${getJobDisplayName(job)}: Master → Hard-Surface`,
          report: rep,
        });
      } else {
        onSelectJob(job.id);
        onSelectVariant("master");
        onError("No secondary version or hard-surface derivative yet to compare against.");
      }
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const handleExportDownload = (job: JobRecord) => {
    const a = document.createElement("a");
    a.href = `/api/jobs/${job.id}/glb?variant=master&download=1`;
    a.download = `${getJobDisplayName(job).replace(/[^a-z0-9._-]+/gi, "_")}.glb`;
    a.click();
  };

  const requestDeleteJob = (job: JobRecord) => {
    if (ACTIVE_STATUSES.has(job.status)) {
      onError(`Active job "${getJobDisplayName(job)}" (${job.status}) is protected from deletion.`);
      return;
    }
    const sz = getJobSizeBytes(job, storage);
    setConfirmState({
      title: `Delete "${getJobDisplayName(job)}"?`,
      detail: `Permanently removes the job record, reference uploads, and ${formatBytes(sz)} of GLB assets.`,
      onConfirm: async () => {
        await studioApi.deleteJob(job.id);
        setSelectedIds((prev) => {
          const next = { ...prev };
          delete next[job.id];
          return next;
        });
        await onRefresh();
        await loadStorage();
      },
    });
  };

  const requestBulkDelete = () => {
    if (selectedList.length === 0) return;
    const activeSkipped = selectedList.length - selectedDeletable.length;
    setConfirmState({
      title: `Delete ${selectedDeletable.length} selected asset(s)?`,
      detail:
        activeSkipped > 0
          ? `${activeSkipped} active/queued job(s) will be protected and skipped automatically.`
          : "Selected assets and their GLB files will be permanently deleted.",
      onConfirm: async () => {
        await studioApi.bulkJobAction(selectedList, "delete");
        setSelectedIds({});
        setBulkMode(false);
        await onRefresh();
        await loadStorage();
      },
    });
  };

  const requestCleanupFailed = () => {
    if (!storage || storage.failed_cancelled_count === 0) return;
    setConfirmState({
      title: `Clean ${storage.failed_cancelled_count} failed / cancelled job(s)?`,
      detail: `Reclaims ${formatBytes(storage.failed_cancelled_bytes)}. Active, queued, and completed assets are untouched.`,
      onConfirm: async () => {
        await studioApi.cleanupFailedCancelled();
        await onRefresh();
        await loadStorage();
      },
    });
  };

  const handleCreateCollection = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = newColName.trim();
    if (!trimmed) return;
    try {
      const col = await studioApi.createCollection(trimmed, newColColor);
      setNewColName("");
      setNewColOpen(false);
      setCollectionFilter(col.id);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    }
  };

  const renderAssetRow = (j: JobRecord, siblingForCompare?: JobRecord, isVersionChild = false) => {
    const isActiveJob = ACTIVE_STATUSES.has(j.status);
    const hasWarn = (j.quality_report?.quality_warnings.length ?? 0) > 0;
    const isFailed = ["FAILED", "FAILED_OOM", "CANCELLED"].includes(j.status);
    const rawParams = (j.params || {}) as Record<string, unknown>;
    const presetName = typeof rawParams._preset_name === "string" ? rawParams._preset_name : null;
    const texSz = rawParams.texture_size ? `${Math.round(Number(rawParams.texture_size) / 1024)}K` : null;
    const resVal =
      j.quality_report?.effective_resolution ??
      j.quality_report?.requested_resolution ??
      rawParams.resolution;
    const col = j.collection_id ? collectionMap.get(j.collection_id) : undefined;
    const bytes = getJobSizeBytes(j, storage);
    const isSelected = Boolean(selectedIds[j.id]);
    const displayName = getJobDisplayName(j);

    return (
      <div
        key={j.id}
        className={`lib-item ${viewMode === "grid" && !isVersionChild ? "is-grid" : "is-list"} ${
          selectedJobId === j.id ? "selected" : ""
        } ${isVersionChild ? "is-child" : ""}`}
        onClick={() => {
          onSelectJob(j.id);
          onSelectVariant("master");
        }}
      >
        <div className="lib-thumb-wrap">
          {bulkMode && (
            <button
              type="button"
              className="lib-check-btn"
              onClick={(e) => {
                e.stopPropagation();
                setSelectedIds((prev) => ({ ...prev, [j.id]: !prev[j.id] }));
              }}
              aria-label={`Select ${displayName}`}
            >
              {isSelected ? <CheckSquare size={14} className="text-accent" /> : <Square size={14} />}
            </button>
          )}
          <img
            src={`/api/jobs/${j.id}/${j.cutout_image_path ? "cutout-image" : "source-image"}?t=${j.updated_at}`}
            alt={displayName}
            className="lib-thumb checkerboard"
            width={56}
            height={56}
          />
          <button
            type="button"
            className={`lib-fav-btn ${j.is_favorite ? "active" : ""}`}
            title={j.is_favorite ? "Remove favorite" : "Favorite"}
            aria-label={j.is_favorite ? `Remove ${displayName} from favorites` : `Add ${displayName} to favorites`}
            onClick={(e) => {
              e.stopPropagation();
              void handleToggleFavorite(j);
            }}
          >
            <Star size={11} fill={j.is_favorite ? "currentColor" : "none"} aria-hidden="true" />
          </button>
        </div>

        <div className="lib-meta">
          <div className="row-between">
            {editingId === j.id ? (
              <input
                type="text"
                className="lib-rename-input"
                value={nameDraft}
                autoFocus
                onClick={(e) => e.stopPropagation()}
                onChange={(e) => setNameDraft(e.target.value)}
                onBlur={() => void handleRenameSubmit(j)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void handleRenameSubmit(j);
                  if (e.key === "Escape") setEditingId(null);
                }}
              />
            ) : (
              <span
                className="row-title"
                title={displayName}
                onDoubleClick={(e) => {
                  e.stopPropagation();
                  setEditingId(j.id);
                  setNameDraft(displayName);
                }}
              >
                {displayName}
              </span>
            )}

            <span className="lib-status-icon" title={j.status}>
              {isActiveJob ? (
                <Loader2 size={12} className="spin text-accent" />
              ) : j.status === "COMPLETED" ? (
                hasWarn ? (
                  <AlertTriangle size={12} className="text-warn" />
                ) : (
                  <CheckCircle2 size={12} className="text-ok" />
                )
              ) : (
                <AlertTriangle size={12} className="text-err" />
              )}
            </span>
          </div>

          <div className="mono-xs muted-text lib-meta-line">
            <span>{formatModelLabel(j.model)}</span>
            {" · "}
            {j.status === "COMPLETED" && j.quality_report
              ? `${(j.quality_report.final_glb_faces / 1000).toFixed(0)}k · ${resVal}${texSz ? ` · ${texSz}` : ""}`
              : j.status.toLowerCase().replace(/_/g, " ")}
            {bytes > 0 ? <span className="nowrap"> · {formatBytes(bytes)}</span> : ""}
          </div>

          <div className="lib-sub-row">
            <span className="muted-xs">
              {presetName
                ? `${formatPresetLabel(presetName)}${rawParams._preset_modified ? " (edited)" : ""} · `
                : ""}
              {new Date(j.created_at * 1000).toLocaleDateString([], { month: "short", day: "numeric" })}
            </span>
            {col && (
              <span className="lib-col-pill" style={{ borderColor: col.color }}>
                <span className="lib-col-dot" style={{ background: col.color }} />
                {col.name}
              </span>
            )}
          </div>

          {/* Compact Per-Asset Action Bar */}
          <div className="lib-actions" onClick={(e) => e.stopPropagation()}>
            <button
              type="button"
              className="btn btn-ghost btn-xxs"
              title="Rename asset"
              aria-label={`Rename ${displayName}`}
              onClick={() => {
                setEditingId(j.id);
                setNameDraft(displayName);
              }}
            >
              <Edit3 size={12} aria-hidden="true" />
            </button>

            <button
              type="button"
              className="btn btn-ghost btn-xxs"
              title="Reuse generation settings"
              aria-label={`Reuse settings from ${displayName}`}
              onClick={() => onReuseJobSettings(j)}
            >
              <Copy size={12} aria-hidden="true" />
            </button>

            <button
              type="button"
              className="btn btn-ghost btn-xxs"
              title="Retry as new version"
              aria-label={`Retry ${displayName} as new version`}
              disabled={busy}
              onClick={() => void handleRetry(j)}
            >
              <RotateCcw size={12} aria-hidden="true" />
            </button>

            {j.status === "COMPLETED" && (
              <>
                <button
                  type="button"
                  className="btn btn-ghost btn-xxs"
                  title="Compare metrics with previous version or derivative"
                  aria-label={`Compare mesh metrics for ${displayName}`}
                  disabled={busy}
                  onClick={() => void handleCompare(j, siblingForCompare)}
                >
                  <GitCompare size={12} aria-hidden="true" />
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-xxs"
                  title="Download Master GLB"
                  aria-label={`Download Master GLB for ${displayName}`}
                  onClick={() => handleExportDownload(j)}
                >
                  <Download size={12} aria-hidden="true" />
                </button>
              </>
            )}

            {(isFailed || j.error_message) && (
              <button
                type="button"
                className="btn btn-ghost btn-xxs text-err"
                title="View error details"
                aria-label={`View error details for ${displayName}`}
                onClick={() => setErrorModalJob(j)}
              >
                <AlertTriangle size={12} aria-hidden="true" />
              </button>
            )}

            {collections.length > 0 && (
              <select
                className="lib-col-select"
                value={j.collection_id || ""}
                title="Assign collection"
                aria-label={`Assign collection for ${displayName}`}
                onChange={(e) => void handleAssignCollection(j, e.target.value)}
              >
                <option value="">No col.</option>
                {collections.map((c) => (
                  <option key={c.id} value={c.id}>
                    {c.name}
                  </option>
                ))}
              </select>
            )}

            <button
              type="button"
              className="btn btn-ghost btn-xxs"
              title={j.is_archived ? "Unarchive" : "Archive"}
              aria-label={j.is_archived ? `Unarchive ${displayName}` : `Archive ${displayName}`}
              onClick={() => void handleToggleArchive(j)}
            >
              {j.is_archived ? (
                <ArchiveRestore size={12} aria-hidden="true" />
              ) : (
                <Archive size={12} aria-hidden="true" />
              )}
            </button>

            <button
              type="button"
              className={`btn btn-ghost btn-xxs ${isActiveJob ? "muted-text" : "text-err"}`}
              title={isActiveJob ? "Active/queued jobs are protected" : "Delete asset"}
              aria-label={isActiveJob ? `Protected active job ${displayName}` : `Delete ${displayName}`}
              onClick={() => requestDeleteJob(j)}
            >
              <Trash2 size={12} aria-hidden="true" />
            </button>
          </div>
        </div>
      </div>
    );
  };

  return (
    <div className={embedded ? "embedded-panel-body" : "side-drawer drawer-right drawer-library"} aria-label="Asset Library">
      <div className={embedded ? "embedded-subtoolbar" : "drawer-header"}>
        <span className={embedded ? "muted-xs" : "drawer-title"}>
          {filteredJobs.length} {filteredJobs.length === 1 ? "asset" : "assets"}
        </span>
        <div className="inline-actions">
          <button
            type="button"
            className={`icon-btn-xs ${groupVersions ? "text-accent" : ""}`}
            title="Group asset versions"
            aria-label="Group asset versions"
            onClick={() => setGroupVersions((v) => !v)}
          >
            <Layers size={14} />
          </button>
          <button
            type="button"
            className={`icon-btn-xs ${viewMode === "list" ? "text-accent" : ""}`}
            title="List view"
            aria-label="List view"
            onClick={() => setViewMode("list")}
          >
            <List size={14} />
          </button>
          <button
            type="button"
            className={`icon-btn-xs ${viewMode === "grid" ? "text-accent" : ""}`}
            title="Grid view"
            aria-label="Grid view"
            onClick={() => setViewMode("grid")}
          >
            <LayoutGrid size={14} />
          </button>
          {!embedded && (
            <button type="button" className="icon-btn-xs" onClick={onClose} aria-label="Close Library drawer">
              <X size={15} />
            </button>
          )}
        </div>
      </div>

      {/* Controls: Search, Filter Pills, Collections, Sort & Bulk */}
      <div className="lib-toolbar">
        <div className="lib-search-row">
          <div className="lib-search-box">
            <Search size={12} className="muted-icon" />
            <input
              type="text"
              placeholder="Search assets, models, presets…"
              value={search}
              onChange={(e) => setSearch(e.target.value)}
            />
            {search && (
              <button type="button" className="icon-btn-xxs" onClick={() => setSearch("")}>
                <X size={11} />
              </button>
            )}
          </div>
          <button
            type="button"
            className={`btn btn-ghost btn-xs ${bulkMode ? "active" : ""}`}
            onClick={() => {
              setBulkMode((v) => !v);
              setSelectedIds({});
            }}
            title="Bulk selection"
          >
            <CheckSquare size={12} />
          </button>
        </div>

        <div className="lib-filter-pills">
          {(
            [
              ["all", "All"],
              ["completed", "Ready"],
              ["favorites", "Favs"],
              ["failed", "Failed"],
              ["archived", "Archived"],
            ] as Array<[LibraryFilter, string]>
          ).map(([k, lbl]) => (
            <button
              key={k}
              type="button"
              className={`seg-btn ${filter === k ? "active" : ""}`}
              onClick={() => setFilter(k)}
            >
              {lbl}
            </button>
          ))}
        </div>

        <div className="lib-sort-row">
          <select
            className="select-xs"
            value={collectionFilter}
            onChange={(e) => setCollectionFilter(e.target.value)}
            aria-label="Filter by collection"
          >
            <option value="all">All Collections</option>
            <option value="unassigned">Unassigned</option>
            {collections.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>

          <button
            type="button"
            className="btn btn-ghost btn-xs"
            title="New collection"
            onClick={() => setNewColOpen((v) => !v)}
          >
            <FolderPlus size={12} />
          </button>

          {collectionFilter !== "all" && collectionFilter !== "unassigned" && (
            <button
              type="button"
              className="btn btn-ghost btn-xs text-err"
              title="Delete active collection"
              onClick={() => {
                const col = collectionMap.get(collectionFilter);
                if (!col) return;
                setConfirmState({
                  title: `Delete collection "${col.name}"?`,
                  detail: "Assets in this collection will be kept and moved to Unassigned.",
                  onConfirm: async () => {
                    await studioApi.deleteCollection(col.id);
                    setCollectionFilter("all");
                    await onRefresh();
                  },
                });
              }}
            >
              <Trash2 size={11} />
            </button>
          )}

          <select
            className="select-xs"
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value as SortBy)}
            aria-label="Sort assets"
          >
            <option value="newest">Newest</option>
            <option value="oldest">Oldest</option>
            <option value="name">Name</option>
            <option value="faces">Faces</option>
            <option value="size">Size</option>
          </select>
        </div>

        {newColOpen && (
          <form className="lib-new-col-form" onSubmit={(e) => void handleCreateCollection(e)}>
            <input
              type="text"
              placeholder="Collection name…"
              value={newColName}
              onChange={(e) => setNewColName(e.target.value)}
              autoFocus
            />
            <input
              type="color"
              value={newColColor}
              onChange={(e) => setNewColColor(e.target.value)}
              title="Collection color"
            />
            <button type="submit" className="btn btn-primary btn-xs">
              <Check size={12} />
            </button>
          </form>
        )}

        {bulkMode && (
          <div className="lib-bulk-bar">
            <button
              type="button"
              className="btn btn-ghost btn-xxs"
              onClick={() => {
                const next: Record<string, boolean> = {};
                const allSelected = filteredJobs.every((j) => selectedIds[j.id]);
                if (!allSelected) {
                  for (const j of filteredJobs) next[j.id] = true;
                }
                setSelectedIds(next);
              }}
            >
              {filteredJobs.length > 0 && filteredJobs.every((j) => selectedIds[j.id])
                ? "Clear All"
                : `Select All (${filteredJobs.length})`}
            </button>
            <div className="inline-actions">
              <button
                type="button"
                className="btn btn-ghost btn-xxs"
                disabled={selectedList.length === 0}
                title="Favorite selected"
                onClick={() =>
                  void studioApi.bulkJobAction(selectedList, "favorite").then(onRefresh)
                }
              >
                <Star size={11} />
              </button>
              <button
                type="button"
                className="btn btn-ghost btn-xxs"
                disabled={selectedList.length === 0}
                title="Archive selected"
                onClick={() =>
                  void studioApi.bulkJobAction(selectedList, "archive").then(onRefresh)
                }
              >
                <Archive size={11} />
              </button>
              <button
                type="button"
                className="btn btn-ghost btn-xxs text-err"
                disabled={selectedDeletable.length === 0}
                title="Delete selected"
                onClick={requestBulkDelete}
              >
                <Trash2 size={11} /> ({selectedDeletable.length})
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Main List / Grid */}
      <div className="drawer-scroll">
        {groupedEntries.length === 0 ? (
          <div className="drawer-section muted-xs">
            No matching assets in library.
          </div>
        ) : (
          <div className={viewMode === "grid" ? "lib-grid" : "lib-list"}>
            {groupedEntries.map(({ key, lead, versions }) => {
              const hasVersions = groupVersions && versions.length > 1;
              const isExpanded = Boolean(expandedGroups[key]);
              const prevSibling = versions.length > 1 ? versions[1] : undefined;
              return (
                <div key={key} className="lib-group">
                  {hasVersions && (
                    <button
                      type="button"
                      className="lib-version-pill"
                      onClick={() =>
                        setExpandedGroups((prev) => ({ ...prev, [key]: !prev[key] }))
                      }
                    >
                      {isExpanded ? <ChevronDown size={11} /> : <ChevronRight size={11} />}
                      <span>{versions.length} versions</span>
                    </button>
                  )}
                  {renderAssetRow(lead, prevSibling, false)}
                  {hasVersions && isExpanded && (
                    <div className="lib-version-children">
                      {versions.slice(1).map((v, idx) =>
                        renderAssetRow(v, versions[idx + 2], true)
                      )}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>

      {/* Storage Usage Footer + Cleanup */}
      <div className="lib-footer">
        <div className="row-between">
          <span className="mono-xs muted-text">
            Storage: {storage ? formatBytes(storage.total_bytes) : "—"}
          </span>
          {storage && storage.failed_cancelled_count > 0 && (
            <button
              type="button"
              className="btn btn-ghost btn-xxs text-warn"
              onClick={requestCleanupFailed}
              title="Remove failed & cancelled jobs (active jobs are protected)"
            >
              <Sparkles size={11} /> Clean {storage.failed_cancelled_count} failed (
              {formatBytes(storage.failed_cancelled_bytes)})
            </button>
          )}
        </div>
      </div>

      {/* Destructive Action Confirmation Dialog */}
      {confirmState && (
        <div className="modal-backdrop" role="dialog" aria-modal="true">
          <div className="modal-card modal-compact">
            <div className="modal-header">
              <span>{confirmState.title}</span>
              <button
                type="button"
                className="icon-btn-xs"
                onClick={() => setConfirmState(null)}
              >
                <X size={14} />
              </button>
            </div>
            <div className="modal-body">
              <p className="muted-sm">{confirmState.detail}</p>
            </div>
            <div className="modal-footer">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setConfirmState(null)}
              >
                Cancel
              </button>
              <button
                type="button"
                className="btn btn-danger btn-sm"
                disabled={busy}
                onClick={() => {
                  setBusy(true);
                  void confirmState
                    .onConfirm()
                    .then(() => setConfirmState(null))
                    .catch((e) => onError(e instanceof Error ? e.message : String(e)))
                    .finally(() => setBusy(false));
                }}
              >
                Confirm Delete
              </button>
            </div>
          </div>
        </div>
      )}

      {/* View Error Modal */}
      {errorModalJob && (
        <div className="modal-backdrop" role="dialog" aria-modal="true">
          <div className="modal-card modal-compact">
            <div className="modal-header">
              <span>Job Error · {getJobDisplayName(errorModalJob)}</span>
              <button
                type="button"
                className="icon-btn-xs"
                onClick={() => setErrorModalJob(null)}
              >
                <X size={14} />
              </button>
            </div>
            <div className="modal-body">
              <div className="kv-row">
                <span className="kv-label">Status / Stage</span>
                <span className="mono-xs">
                  {errorModalJob.status} · {errorModalJob.stage}
                </span>
              </div>
              {errorModalJob.error_code && (
                <div className="kv-row">
                  <span className="kv-label">Error Code</span>
                  <span className="mono-xs text-err">{errorModalJob.error_code}</span>
                </div>
              )}
              <div className="alert-error-sm">
                {errorModalJob.error_message || errorModalJob.stage_detail || "Job failed or was cancelled."}
              </div>
            </div>
            <div className="modal-footer">
              <button
                type="button"
                className="btn btn-secondary btn-sm"
                onClick={() => setErrorModalJob(null)}
              >
                Close
              </button>
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => {
                  const j = errorModalJob;
                  setErrorModalJob(null);
                  void handleRetry(j);
                }}
              >
                <RotateCcw size={12} /> Retry as New Version
              </button>
            </div>
          </div>
        </div>
      )}

      {/* Quantitative Compare Modal */}
      {compareState && (
        <div className="modal-backdrop" role="dialog" aria-modal="true">
          <div className="modal-card modal-compact">
            <div className="modal-header">
              <span>{compareState.title}</span>
              <button
                type="button"
                className="icon-btn-xs"
                onClick={() => setCompareState(null)}
              >
                <X size={14} />
              </button>
            </div>
            <div className="modal-body">
              <div className="telemetry-kv-grid">
                <div className="kv-row">
                  <span className="kv-label">Face Delta</span>
                  <span className="mono-xs">{compareState.report.deltas.face_count_delta}</span>
                </div>
                <div className="kv-row">
                  <span className="kv-label">Flatness Improvement</span>
                  <span className="mono-xs">
                    {compareState.report.deltas.flatness_improvement_deg.toFixed(3)}°
                  </span>
                </div>
                <div className="kv-row">
                  <span className="kv-label">p95 Surface Deviation</span>
                  <span className="mono-xs">
                    {(compareState.report.deltas.p95_surface_distance_ratio * 100).toFixed(3)}%
                  </span>
                </div>
                <div className="kv-row">
                  <span className="kv-label">UV Utilization Δ</span>
                  <span className="mono-xs">
                    {compareState.report.deltas.uv_utilization_delta_pct.toFixed(2)}%
                  </span>
                </div>
              </div>
            </div>
          </div>
        </div>
      )}
    </div>
  );
};
