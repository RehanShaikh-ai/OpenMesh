import React, { useCallback, useEffect, useState } from "react";
import { CheckCircle2, HardDrive, Loader2, RefreshCw, Trash2 } from "lucide-react";
import { studioApi } from "../../api";
import type { StorageBreakdown, StorageCleanupAction } from "../../types";

interface Props {
  onRefresh: () => Promise<void>;
  onError: (msg: string) => void;
}

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0\u00A0MB";
  if (bytes >= 1_000_000_000) return `${(bytes / 1_000_000_000).toFixed(2)}\u00A0GB`;
  if (bytes >= 1_000_000) return `${(bytes / 1_000_000).toFixed(1)}\u00A0MB`;
  return `${Math.max(1, Math.round(bytes / 1000))}\u00A0KB`;
}

export const StoragePanel: React.FC<Props> = ({ onRefresh, onError }) => {
  const [breakdown, setBreakdown] = useState<StorageBreakdown | null>(null);
  const [loading, setLoading] = useState(false);
  const [cleaning, setCleaning] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<string | null>(null);

  const loadBreakdown = useCallback(async () => {
    setLoading(true);
    try {
      const data = await studioApi.getStorageBreakdown();
      setBreakdown(data);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setLoading(false);
    }
  }, [onError]);

  useEffect(() => {
    void loadBreakdown();
  }, [loadBreakdown]);

  const runCleanup = async (actions: StorageCleanupAction[], label: string) => {
    setCleaning(label);
    setLastResult(null);
    try {
      const res = await studioApi.cleanupStorage(actions);
      setBreakdown(res.breakdown);
      setLastResult(
        res.reclaimed_bytes > 0
          ? `Reclaimed ${formatBytes(res.reclaimed_bytes)} safely without touching saved assets.`
          : "Already clean — no redundant files found."
      );
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setCleaning(null);
    }
  };

  const totalBytes = breakdown?.total_bytes ?? 0;
  const reclaimableBytes = breakdown?.reclaimable_bytes ?? 0;

  return (
    <section className="inspector-section">
      <div className="section-header-row">
        <div className="section-heading">
          <HardDrive size={14} aria-hidden="true" />
          <span>Storage &amp; Cache Health</span>
        </div>
        <button
          type="button"
          className="btn btn-ghost btn-xs"
          onClick={() => void loadBreakdown()}
          disabled={loading}
          aria-label="Refresh storage breakdown"
        >
          {loading ? <Loader2 size={13} className="spin" /> : <RefreshCw size={13} />}
          <span>Refresh</span>
        </button>
      </div>

      {breakdown ? (
        <>
          <div className="storage-summary-strip">
            <div className="storage-metric">
              <span className="muted-xs">Total Studio Data</span>
              <strong className="mono-num">{formatBytes(totalBytes)}</strong>
            </div>
            <div className="storage-metric">
              <span className="muted-xs">Safe to Reclaim</span>
              <strong className={`mono-num ${reclaimableBytes > 0 ? "text-accent" : "muted-text"}`}>
                {formatBytes(reclaimableBytes)}
              </strong>
            </div>
          </div>

          <div className="storage-category-list">
            {breakdown.categories
              .filter((c) => c.bytes > 0 || c.protected)
              .map((cat) => {
                const pct = totalBytes > 0 ? Math.min(100, Math.round((cat.bytes / totalBytes) * 100)) : 0;
                return (
                  <div key={cat.key} className="storage-cat-row" title={cat.description}>
                    <div className="row-between">
                      <span className="storage-cat-name">
                        {cat.label}
                        {cat.count > 0 && <span className="muted-xs"> ({cat.count})</span>}
                      </span>
                      <span className="mono-xs mono-num">{formatBytes(cat.bytes)}</span>
                    </div>
                    <div className="storage-bar-track" aria-hidden="true">
                      <div
                        className={`storage-bar-fill ${cat.reclaimable ? "is-reclaimable" : ""}`}
                        style={{ width: `${Math.max(cat.bytes > 0 ? 3 : 0, pct)}%` }}
                      />
                    </div>
                  </div>
                );
              })}
          </div>

          <div className="storage-actions-col">
            {reclaimableBytes > 0 ? (
              <button
                type="button"
                className="btn btn-primary btn-sm full-width"
                disabled={cleaning !== null}
                onClick={() =>
                  void runCleanup(
                    ["temp_exports", "duplicate_hf_cache", "hf_logs", "deduplicate_intermediates"],
                    "all_safe"
                  )
                }
              >
                {cleaning === "all_safe" ? (
                  <Loader2 size={14} className="spin" aria-hidden="true" />
                ) : (
                  <Trash2 size={14} aria-hidden="true" />
                )}
                <span>Safe Cleanup ({formatBytes(reclaimableBytes)})</span>
              </button>
            ) : (
              <div className="storage-clean-note">
                <CheckCircle2 size={14} className="text-ok" aria-hidden="true" />
                <span>No redundant cache to clean</span>
              </div>
            )}

            {(breakdown.reclaimable_breakdown.temp_exports > 0 ||
              breakdown.reclaimable_breakdown.duplicate_hf_cache > 0) && (
              <div className="storage-quick-row">
                <button
                  type="button"
                  className="btn btn-ghost btn-xs"
                  disabled={cleaning !== null || breakdown.reclaimable_breakdown.temp_exports === 0}
                  onClick={() => void runCleanup(["temp_exports"], "temp")}
                >
                  Temp Exports ({formatBytes(breakdown.reclaimable_breakdown.temp_exports)})
                </button>
                <button
                  type="button"
                  className="btn btn-ghost btn-xs"
                  disabled={
                    cleaning !== null || breakdown.reclaimable_breakdown.duplicate_hf_cache === 0
                  }
                  onClick={() => void runCleanup(["duplicate_hf_cache"], "hf_dup")}
                >
                  Duplicate Cache ({formatBytes(breakdown.reclaimable_breakdown.duplicate_hf_cache)})
                </button>
              </div>
            )}
          </div>

          {lastResult && (
            <div className="inline-notice is-ok" role="status" aria-live="polite">
              <CheckCircle2 size={13} aria-hidden="true" />
              <span>{lastResult}</span>
            </div>
          )}

          <p className="field-hint">
            Safe cleanup only removes temporary download buffers, duplicate download cache blobs, and
            logs. Master 3D models, variants, and source cutouts are never deleted.
          </p>
        </>
      ) : (
        <div className="muted-xs">Measuring studio storage…</div>
      )}
    </section>
  );
};
