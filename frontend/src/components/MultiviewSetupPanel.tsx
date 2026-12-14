import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertTriangle,
  ArrowLeftRight,
  Check,
  Eye,
  EyeOff,
  FlipHorizontal2,
  Grid2x2,
  Loader2,
  Trash2,
  Upload,
} from "lucide-react";
import { studioApi } from "../api";
import type { CanonicalViewSlot, JobRecord, TurnaroundLayout } from "../types";

export type StagedMvFiles = Partial<Record<CanonicalViewSlot, File>>;

interface Props {
  stagedFiles: StagedMvFiles;
  onChangeStagedFiles: React.Dispatch<React.SetStateAction<StagedMvFiles>>;
  uploading: boolean;
  onUploadMultiview: () => Promise<void>;
  activeReviewJob: JobRecord | null;
  onRefresh: () => Promise<void>;
  onError: (msg: string) => void;
}

const SLOT_META: Array<{
  slot: CanonicalViewSlot;
  title: string;
  angle: string;
  hint: string;
  required?: boolean;
}> = [
  { slot: "front", title: "Front", angle: "0°", hint: "Head-on · anchor", required: true },
  { slot: "left", title: "Left", angle: "90°", hint: "Faces image-left" },
  { slot: "back", title: "Back", angle: "180°", hint: "Rear view" },
  { slot: "right", title: "Right", angle: "270°", hint: "Faces image-right" },
];

async function dataUrlToPngFile(dataUrl: string, name: string): Promise<File> {
  const res = await fetch(dataUrl);
  const blob = await res.blob();
  return new File([blob], name, { type: "image/png" });
}

export const MultiviewSetupPanel: React.FC<Props> = ({
  stagedFiles,
  onChangeStagedFiles,
  uploading,
  onUploadMultiview,
  activeReviewJob,
  onRefresh,
  onError,
}) => {
  const turnaroundRef = useRef<HTMLInputElement | null>(null);
  const [layout, setLayout] = useState<TurnaroundLayout>("auto");
  const [slicing, setSlicing] = useState(false);
  const [busySlot, setBusySlot] = useState<string | null>(null);
  const [swapSource, setSwapSource] = useState<CanonicalViewSlot | null>(null);

  const stagedUrls = useMemo(() => {
    const out: Partial<Record<CanonicalViewSlot, string>> = {};
    for (const { slot } of SLOT_META) {
      const f = stagedFiles[slot];
      if (f) out[slot] = URL.createObjectURL(f);
    }
    return out;
  }, [stagedFiles]);

  useEffect(() => {
    return () => {
      for (const u of Object.values(stagedUrls)) {
        if (u) URL.revokeObjectURL(u);
      }
    };
  }, [stagedUrls]);

  const handleTurnaroundImport = async (file: File | undefined) => {
    if (!file) return;
    setSlicing(true);
    try {
      const res = await studioApi.sliceTurnaround(file, layout);
      const next: StagedMvFiles = {};
      for (const { slot } of SLOT_META) {
        const durl = res.slots[slot];
        if (durl) {
          next[slot] = await dataUrlToPngFile(durl, `turnaround_${slot}.png`);
        }
      }
      onChangeStagedFiles(next);
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setSlicing(false);
      if (turnaroundRef.current) turnaroundRef.current.value = "";
    }
  };

  const handleStagedSwap = (target: CanonicalViewSlot) => {
    if (!swapSource) {
      setSwapSource(target);
      return;
    }
    if (swapSource === target) {
      setSwapSource(null);
      return;
    }
    onChangeStagedFiles((prev) => {
      const next = { ...prev };
      const a = prev[swapSource];
      const b = prev[target];
      if (b) next[swapSource] = b;
      else delete next[swapSource];
      if (a) next[target] = a;
      else delete next[target];
      return next;
    });
    setSwapSource(null);
  };

  const reviewParams = (activeReviewJob?.params || {}) as NonNullable<JobRecord["params"]>;
  const isMultiviewReview =
    activeReviewJob &&
    activeReviewJob.model === "pixal3d_multiview" &&
    ["AWAITING_CUTOUT_APPROVAL", "FAILED", "FAILED_OOM"].includes(activeReviewJob.status);

  const reviewDiagnostics = reviewParams._multiview_diagnostics || {};
  const excludedSet = new Set<CanonicalViewSlot>(reviewParams._multiview_excluded || []);
  const flippedSet = new Set<CanonicalViewSlot>(reviewParams._multiview_flipped || []);
  const reviewMvPaths = reviewParams._multiview_paths || {};

  const applyReviewPatch = async (payload: {
    excluded_views?: Array<"left" | "back" | "right">;
    flipped_views?: CanonicalViewSlot[];
    swap_slots?: [CanonicalViewSlot, CanonicalViewSlot];
  }) => {
    if (!activeReviewJob) return;
    setBusySlot("patch");
    try {
      await studioApi.updateMultiview(activeReviewJob.id, payload);
      await onRefresh();
    } catch (err) {
      onError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusySlot(null);
    }
  };

  const stagedCount = SLOT_META.filter(({ slot }) => Boolean(stagedFiles[slot])).length;

  return (
    <div className="mv-setup-wrap">
      {/* Turnaround Sheet Import Bar */}
      <div className="mv-turnaround-bar">
        <input
          ref={turnaroundRef}
          type="file"
          accept="image/png,image/jpeg,image/webp"
          hidden
          onChange={(e) => void handleTurnaroundImport(e.target.files?.[0])}
        />
        <button
          type="button"
          className="btn btn-secondary btn-xs"
          disabled={slicing || uploading}
          onClick={() => turnaroundRef.current?.click()}
          title="Slice a 4x1 strip or 2x2 grid turnaround sheet into canonical Front/Left/Back/Right slots"
        >
          {slicing ? <Loader2 size={12} className="spin" /> : <Grid2x2 size={12} />}
          <span>Import Turnaround</span>
        </button>
        <select
          className="select-xs"
          value={layout}
          onChange={(e) => setLayout(e.target.value as TurnaroundLayout)}
          aria-label="Turnaround sheet layout"
        >
          <option value="auto">Auto Layout</option>
          <option value="4x1">4×1 Strip</option>
          <option value="2x2">2×2 Grid</option>
          <option value="3x1">3×1 Strip</option>
          <option value="2x1">2×1 Front/Back</option>
        </select>
      </div>

      {/* Staged 4 Canonical Slots */}
      <div className="mv-canonical-grid">
        {SLOT_META.map(({ slot, title, angle, hint, required }) => {
          const file = stagedFiles[slot];
          const url = stagedUrls[slot];
          const isSwapOrigin = swapSource === slot;
          return (
            <div
              key={slot}
              className={`mv-card ${file ? "filled" : ""} ${isSwapOrigin ? "swap-active" : ""}`}
              onDragOver={(e) => e.preventDefault()}
              onDrop={(e) => {
                e.preventDefault();
                const f = e.dataTransfer.files?.[0];
                if (f) onChangeStagedFiles((prev) => ({ ...prev, [slot]: f }));
              }}
            >
              <div className="mv-card-head">
                <span className="mv-card-title">
                  {title}
                  {required ? "*" : ""}
                </span>
                <span className="mono-xs muted-text">{angle}</span>
              </div>

              <label className="mv-card-thumb checkerboard" title={hint}>
                <input
                  type="file"
                  accept="image/png,image/jpeg,image/webp"
                  hidden
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) onChangeStagedFiles((prev) => ({ ...prev, [slot]: f }));
                  }}
                />
                {url ? (
                  <img src={url} alt={`${title} reference`} />
                ) : (
                  <div className="mv-card-empty">
                    <Upload size={13} />
                    <span>{hint}</span>
                  </div>
                )}
              </label>

              {file && (
                <div className="mv-card-actions">
                  <button
                    type="button"
                    className={`icon-btn-xxs ${isSwapOrigin ? "text-accent" : ""}`}
                    title={swapSource ? `Swap with ${swapSource}` : "Swap slot"}
                    onClick={() => handleStagedSwap(slot)}
                  >
                    <ArrowLeftRight size={11} />
                  </button>
                  <button
                    type="button"
                    className="icon-btn-xxs"
                    title={`Clear ${title}`}
                    onClick={() =>
                      onChangeStagedFiles((prev) => {
                        const next = { ...prev };
                        delete next[slot];
                        return next;
                      })
                    }
                  >
                    <Trash2 size={11} />
                  </button>
                </div>
              )}
            </div>
          );
        })}
      </div>

      {stagedFiles.front && (
        <button
          type="button"
          className="btn btn-primary btn-block"
          disabled={uploading}
          onClick={() => void onUploadMultiview()}
        >
          {uploading ? <Loader2 size={13} className="spin" /> : <Check size={13} />}
          Normalize &amp; Prepare Cutouts ({stagedCount} view{stagedCount > 1 ? "s" : ""})
        </button>
      )}

      {/* Active Multiview Job Normalization & Consistency Review */}
      {isMultiviewReview && activeReviewJob && (
        <div className="mv-review-panel">
          <div className="row-between">
            <span className="section-heading">Normalized Rig Views</span>
            <span className="mono-xs muted-text">Shared 1:1.1 scale · BF16</span>
          </div>

          {reviewParams._multiview_fallback_single_view && (
            <div className="compat-warning-box">
              <AlertTriangle size={13} />
              <span>
                Only Front is active — approving will automatically fall back to single-view{" "}
                <strong>Pixal3D (MoGe)</strong>.
              </span>
            </div>
          )}

          <div className="mv-canonical-grid">
            {SLOT_META.map(({ slot, title, angle }) => {
              const hasView = slot === "front" || Boolean(reviewMvPaths[slot]);
              if (!hasView) return null;
              const isExcluded = excludedSet.has(slot);
              const isFlipped = flippedSet.has(slot);
              const diag = reviewDiagnostics[slot];
              const hasWarn = diag && (diag.status === "warning" || diag.status === "error");
              return (
                <div
                  key={slot}
                  className={`mv-card filled ${isExcluded ? "is-excluded" : ""} ${
                    diag?.status === "error" ? "is-error" : hasWarn ? "is-warn" : ""
                  }`}
                >
                  <div className="mv-card-head">
                    <span className="mv-card-title">
                      {title} · {angle}
                    </span>
                    {hasWarn && (
                      <span
                        className={`mv-diag-badge ${diag.status}`}
                        title={diag.warnings.join(" ")}
                      >
                        <AlertTriangle size={10} />
                      </span>
                    )}
                  </div>
                  <div className="mv-card-thumb checkerboard">
                    <img
                      src={`/api/jobs/${activeReviewJob.id}/view-image/${slot}?t=${activeReviewJob.updated_at}`}
                      alt={`Normalized ${title}`}
                    />
                  </div>
                  {hasWarn && diag.warnings[0] && (
                    <div className="mv-warn-line" title={diag.warnings.join("\n")}>
                      {diag.warnings[0]}
                    </div>
                  )}
                  <div className="mv-card-actions">
                    <button
                      type="button"
                      className={`btn btn-ghost btn-xxs ${isFlipped ? "active" : ""}`}
                      disabled={busySlot !== null}
                      title="Flip horizontally"
                      onClick={() => {
                        const nextFlip = new Set(flippedSet);
                        if (isFlipped) nextFlip.delete(slot);
                        else nextFlip.add(slot);
                        void applyReviewPatch({ flipped_views: Array.from(nextFlip) });
                      }}
                    >
                      <FlipHorizontal2 size={11} />
                    </button>
                    {slot !== "front" && (
                      <>
                        <button
                          type="button"
                          className="btn btn-ghost btn-xxs"
                          disabled={busySlot !== null}
                          title="Make this view Front (swap with Front)"
                          onClick={() => void applyReviewPatch({ swap_slots: [slot, "front"] })}
                        >
                          <ArrowLeftRight size={11} />
                        </button>
                        <button
                          type="button"
                          className={`btn btn-ghost btn-xxs ${isExcluded ? "text-warn" : ""}`}
                          disabled={busySlot !== null}
                          title={isExcluded ? "Include view" : "Exclude problematic view"}
                          onClick={() => {
                            const nextEx = new Set(
                              Array.from(excludedSet).filter((s): s is "left" | "back" | "right" => s !== "front")
                            );
                            if (isExcluded) nextEx.delete(slot);
                            else nextEx.add(slot);
                            void applyReviewPatch({ excluded_views: Array.from(nextEx) });
                          }}
                        >
                          {isExcluded ? <EyeOff size={11} /> : <Eye size={11} />}
                          <span>{isExcluded ? "Excluded" : "Use"}</span>
                        </button>
                      </>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
};
