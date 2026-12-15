import React, { useState } from "react";
import { CheckCircle2, ExternalLink, KeyRound, Loader2, ShieldCheck, Trash2 } from "lucide-react";
import { studioApi } from "../api";
import type {
  GenerationPresetRecord,
  GoogleAuthStatus,
  IntermediateCacheSummary,
  PreparationState,
  StudioSettings,
} from "../types";
import { DisclosureSection } from "./ui/DisclosureSection";
import { StoragePanel } from "./ui/StoragePanel";

interface Props {
  google: GoogleAuthStatus;
  hfConfigured: boolean;
  preparation: PreparationState;
  settings: StudioSettings;
  comfyVersion: string;
  intermediateCache?: IntermediateCacheSummary;
  generationPresets: GenerationPresetRecord[];
  onRefresh: () => Promise<void>;
  onError: (msg: string) => void;
}

function formatBytes(bytes: number): string {
  if (!bytes || bytes <= 0) return "0\u00A0MB";
  if (bytes >= 1_000_000_000) return `${(bytes / 1_000_000_000).toFixed(2)}\u00A0GB`;
  return `${(bytes / 1_000_000).toFixed(1)}\u00A0MB`;
}

export const SettingsPanel: React.FC<Props> = ({
  google,
  hfConfigured,
  preparation,
  settings,
  comfyVersion,
  intermediateCache,
  generationPresets,
  onRefresh,
  onError,
}) => {
  const [authState, setAuthState] = useState<GoogleAuthStatus>(google);
  const [googleCode, setGoogleCode] = useState("");
  const [hfToken, setHfToken] = useState("");
  const [mirror3d, setMirror3d] = useState(settings.local_mirror_enabled);
  const [busy, setBusy] = useState<string | null>(null);

  const gStatus = google.awaiting_code || google.authenticated ? google : authState;
  const cacheReady = preparation.cache.birefnet_cached && preparation.cache.worker_bundle_cached;

  const handleStartGoogle = async () => {
    setBusy("google_start");
    try {
      const res = await studioApi.googleStartLogin();
      setAuthState(res);
      if (res.auth_url) window.open(res.auth_url, "_blank", "noopener,noreferrer");
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const handleVerifyGoogle = async () => {
    setBusy("google_verify");
    try {
      const res = await studioApi.googleVerifyCode(googleCode);
      setAuthState(res);
      setGoogleCode("");
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const handleLogoutGoogle = async () => {
    setBusy("google_logout");
    try {
      const res = await studioApi.googleLogout();
      setAuthState(res);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const handleVerifyHf = async () => {
    setBusy("hf");
    try {
      await studioApi.saveHfToken(hfToken);
      setHfToken("");
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const handlePrepare = async () => {
    setBusy("prep");
    try {
      await studioApi.updateSettings({ local_mirror_enabled: mirror3d });
      await studioApi.runPreparation(mirror3d);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const handleUpdateSetting = async (patch: Partial<StudioSettings>) => {
    try {
      await studioApi.updateSettings(patch);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    }
  };

  const handleCleanupIntermediates = async (mode: "expired" | "all") => {
    setBusy(`cache_${mode}`);
    try {
      await studioApi.cleanupIntermediateCache({ mode });
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="inspector-stack">
      <section className="inspector-section">
        <div className="section-header-row">
          <div className="section-heading">
            <ShieldCheck size={14} aria-hidden="true" />
            <span>Google Colab Account</span>
          </div>
          {gStatus.authenticated ? (
            <span className="status-badge is-ok">
              <CheckCircle2 size={12} aria-hidden="true" /> Connected
            </span>
          ) : (
            <span className="status-badge is-warn">Sign-in required</span>
          )}
        </div>
        <p className="field-hint">
          Connect your Google account so OpenMesh Studio can launch remote GPUs via Colab CLI.
        </p>

        {gStatus.authenticated ? (
          <div className="row-between">
            <span className="mono-xs muted-text">
              {gStatus.ccu_balance !== null ? `Balance: ${gStatus.ccu_balance.toFixed(2)} CU` : "Session authenticated"}
            </span>
            <button
              type="button"
              className="btn btn-ghost btn-xs"
              onClick={() => void handleLogoutGoogle()}
              disabled={busy !== null}
            >
              Sign Out
            </button>
          </div>
        ) : (
          <div className="auth-box">
            <div className="inline-actions">
              <button
                type="button"
                className="btn btn-primary btn-sm"
                onClick={() => void handleStartGoogle()}
                disabled={busy === "google_start"}
              >
                {busy === "google_start" ? <Loader2 size={14} className="spin" /> : <ExternalLink size={14} />}
                <span>Sign in with Google</span>
              </button>
              {gStatus.auth_url && (
                <a href={gStatus.auth_url} target="_blank" rel="noopener noreferrer" className="link-inline">
                  Open sign-in link
                </a>
              )}
            </div>
            {gStatus.awaiting_code && (
              <div className="code-row">
                <input
                  type="text"
                  className="input"
                  placeholder="Paste verification code…"
                  value={googleCode}
                  onChange={(e) => setGoogleCode(e.target.value)}
                />
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => void handleVerifyGoogle()}
                  disabled={!googleCode.trim() || busy === "google_verify"}
                >
                  {busy === "google_verify" ? <Loader2 size={14} className="spin" /> : "Verify"}
                </button>
              </div>
            )}
          </div>
        )}
      </section>

      <section className="inspector-section">
        <div className="section-header-row">
          <div className="section-heading">
            <KeyRound size={14} aria-hidden="true" />
            <span>Hugging Face &amp; Local Models</span>
          </div>
          <span className={`status-badge ${cacheReady ? "is-ok" : "is-warn"}`}>
            {cacheReady ? "Ready" : "Setup needed"}
          </span>
        </div>

        <div className="cache-grid">
          <div className="cache-item">
            <span>Local Background Removal (BiRefNet)</span>
            <strong>{preparation.cache.birefnet_cached ? "Cached (444\u00A0MB)" : "Missing"}</strong>
          </div>
          <div className="cache-item">
            <span>Remote Worker Package (ComfyUI)</span>
            <strong>
              {preparation.cache.worker_bundle_cached
                ? `Ready (${formatBytes(preparation.cache.worker_bundle_size_bytes)})`
                : "Not built"}
            </strong>
          </div>
        </div>

        <button
          type="button"
          className="btn btn-secondary btn-sm full-width"
          onClick={() => void handlePrepare()}
          disabled={busy === "prep" || preparation.running}
        >
          {busy === "prep" || preparation.running ? (
            <>
              <Loader2 size={14} className="spin" /> Preparing ({preparation.stage})…
            </>
          ) : cacheReady ? (
            "Verify & Refresh Local Cache"
          ) : (
            "Download BiRefNet & Build Worker Package"
          )}
        </button>

        <DisclosureSection
          title="Hugging Face token & mirroring"
          summary={hfConfigured ? "Token saved" : "Optional"}
        >
          <div className="code-row">
            <input
              type="password"
              className="input"
              placeholder={hfConfigured ? "Enter new HF token to replace…" : "Paste hf_… read token"}
              value={hfToken}
              onChange={(e) => setHfToken(e.target.value)}
            />
            <button
              type="button"
              className="btn btn-secondary btn-sm"
              onClick={() => void handleVerifyHf()}
              disabled={busy === "hf"}
            >
              {busy === "hf" ? <Loader2 size={14} className="spin" /> : "Save"}
            </button>
          </div>
          <label className="checkbox-row">
            <input
              type="checkbox"
              checked={mirror3d}
              onChange={(e) => setMirror3d(e.target.checked)}
            />
            <span>Mirror remote 3D weights locally (uses extra disk space)</span>
          </label>
        </DisclosureSection>
      </section>

      <section className="inspector-section">
        <div className="section-heading">Workflow Defaults</div>
        <div className="field-row">
          <label htmlFor="settings-default-preset" className="field-label">
            Default quality preset
          </label>
          <select
            id="settings-default-preset"
            className="select-sm"
            value={settings.default_generation_preset_id || "maximum_quality"}
            onChange={(e) => void handleUpdateSetting({ default_generation_preset_id: e.target.value })}
          >
            {generationPresets.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
        </div>

        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={Boolean(settings.auto_orient_on_generate)}
            onChange={(e) => void handleUpdateSetting({ auto_orient_on_generate: e.target.checked })}
          />
          <span>Auto-align upright orientation after generation</span>
        </label>

        <label className="checkbox-row">
          <input
            type="checkbox"
            checked={settings.intermediate_sync_enabled !== false}
            onChange={(e) => void handleUpdateSetting({ intermediate_sync_enabled: e.target.checked })}
          />
          <span>Sync resumable stage checkpoints locally (zstd)</span>
        </label>

        {intermediateCache && (
          <div className="cache-item">
            <span>
              Cached stages ({intermediateCache.stage_count} · {intermediateCache.compression_ratio}x)
            </span>
            <div className="inline-actions nowrap-group">
              <strong className="mono-xs mono-num">{formatBytes(intermediateCache.total_bytes)}</strong>
              <button
                type="button"
                className="btn btn-ghost btn-xs"
                disabled={busy !== null || intermediateCache.total_bytes === 0}
                onClick={() => void handleCleanupIntermediates("expired")}
              >
                Trim
              </button>
              <button
                type="button"
                className="icon-btn-sm"
                disabled={busy !== null || intermediateCache.total_bytes === 0}
                onClick={() => void handleCleanupIntermediates("all")}
                title="Clear inactive stage checkpoints"
                aria-label="Clear inactive stage checkpoints"
              >
                <Trash2 size={13} aria-hidden="true" />
              </button>
            </div>
          </div>
        )}

        <div className="kv-row">
          <span className="kv-label">Engine</span>
          <code className="mono-xs">ComfyUI {comfyVersion}</code>
        </div>
      </section>

      <StoragePanel onRefresh={onRefresh} onError={onError} />
    </div>
  );
};
