import React, { useState } from "react";
import { CheckCircle2, ExternalLink, HardDrive, KeyRound, Loader2, ShieldCheck, X } from "lucide-react";
import { studioApi } from "../api";
import { useExitPresence } from "../hooks/useExitPresence";
import type { GoogleAuthStatus, PreparationState, StudioSettings } from "../types";

interface Props {
  open: boolean;
  onClose: () => void;
  google: GoogleAuthStatus;
  hfConfigured: boolean;
  preparation: PreparationState;
  settings: StudioSettings;
  comfyVersion: string;
  onRefresh: () => Promise<void>;
}

function formatBytes(bytes: number): string {
  if (bytes <= 0) return "0 MB";
  if (bytes >= 1_000_000_000) return `${(bytes / 1_000_000_000).toFixed(2)} GB`;
  return `${(bytes / 1_000_000).toFixed(1)} MB`;
}

export const SetupWizardModal: React.FC<Props> = ({
  open,
  onClose,
  google,
  hfConfigured,
  preparation,
  settings,
  comfyVersion,
  onRefresh,
}) => {
  const [authState, setAuthState] = useState<GoogleAuthStatus>(google);
  const [googleCode, setGoogleCode] = useState("");
  const [hfToken, setHfToken] = useState("");
  const [mirror3d, setMirror3d] = useState(settings.local_mirror_enabled);
  const [busy, setBusy] = useState<string | null>(null);
  const [err, setErr] = useState<string | null>(null);

  const { present, exitClass, exitProps } = useExitPresence(open);
  if (!present) return null;

  const gStatus = google.awaiting_code || google.authenticated ? google : authState;
  const cacheReady = preparation.cache.birefnet_cached && preparation.cache.worker_bundle_cached;

  const handleStartGoogle = async () => {
    setErr(null);
    setBusy("google_start");
    try {
      const res = await studioApi.googleStartLogin();
      setAuthState(res);
      if (res.auth_url) {
        window.open(res.auth_url, "_blank", "noopener,noreferrer");
      }
      await onRefresh();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const handleVerifyGoogle = async () => {
    setErr(null);
    setBusy("google_verify");
    try {
      const res = await studioApi.googleVerifyCode(googleCode);
      setAuthState(res);
      setGoogleCode("");
      await onRefresh();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const handleLogoutGoogle = async () => {
    setErr(null);
    setBusy("google_logout");
    try {
      const res = await studioApi.googleLogout();
      setAuthState(res);
      await onRefresh();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const handleVerifyHf = async () => {
    setErr(null);
    setBusy("hf");
    try {
      await studioApi.saveHfToken(hfToken);
      setHfToken("");
      await onRefresh();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  const handlePrepare = async () => {
    setErr(null);
    setBusy("prep");
    try {
      await studioApi.updateSettings({ local_mirror_enabled: mirror3d });
      await studioApi.runPreparation(mirror3d);
      await onRefresh();
    } catch (e) {
      setErr(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className={`modal-backdrop${exitClass}`} {...exitProps} role="dialog" aria-modal={open || undefined}>
      <div className="modal-card">
        <div className="modal-header">
          <div>
            <h2>OpenMesh Studio Setup & Cache</h2>
            <p className="muted-sm">
              Pinned Engine: Native Headless ComfyUI <code>{comfyVersion}</code> • BF16 Pipeline
            </p>
          </div>
          <button className="icon-btn" onClick={onClose} aria-label="Close setup">
            <X size={18} />
          </button>
        </div>

        {(err || preparation.error) && (
          <div className="alert-error">{err || preparation.error}</div>
        )}

        <div className="setup-steps">
          {/* Step 1: Google Sign-In */}
          <section className="setup-step">
            <div className="step-title-row">
              <div className="step-heading">
                <ShieldCheck size={18} />
                <h3>1. Google Colab Authentication</h3>
              </div>
              {gStatus.authenticated ? (
                <span className="pill pill-ok">
                  <CheckCircle2 size={13} /> Signed In
                  {gStatus.ccu_balance !== null ? ` (${gStatus.ccu_balance.toFixed(2)} CU)` : ""}
                </span>
              ) : (
                <span className="pill pill-warn">Sign-In Required</span>
              )}
            </div>
            <p className="muted-sm">
              Uses Google&apos;s official Colab CLI remote sign-in flow. Credentials persist across restarts.
            </p>
            {gStatus.authenticated ? (
              <div className="inline-actions">
                <button
                  className="btn btn-ghost btn-sm"
                  onClick={handleLogoutGoogle}
                  disabled={busy !== null}
                >
                  Sign Out of Google
                </button>
              </div>
            ) : (
              <div className="auth-box">
                <div className="inline-actions">
                  <button
                    className="btn btn-primary"
                    onClick={handleStartGoogle}
                    disabled={busy === "google_start"}
                  >
                    {busy === "google_start" ? <Loader2 size={15} className="spin" /> : <ExternalLink size={15} />}
                    Sign in with Google
                  </button>
                  {gStatus.auth_url && (
                    <a
                      href={gStatus.auth_url}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="link-inline"
                    >
                      Re-open Google Sign-In Link
                    </a>
                  )}
                </div>
                {gStatus.awaiting_code && (
                  <div className="code-row">
                    <input
                      type="text"
                      className="input"
                      placeholder="Paste verification code from Google..."
                      value={googleCode}
                      onChange={(e) => setGoogleCode(e.target.value)}
                    />
                    <button
                      className="btn btn-primary"
                      onClick={handleVerifyGoogle}
                      disabled={!googleCode.trim() || busy === "google_verify"}
                    >
                      {busy === "google_verify" ? <Loader2 size={15} className="spin" /> : "Verify Code"}
                    </button>
                  </div>
                )}
              </div>
            )}
          </section>

          {/* Step 2: Hugging Face Authentication & Preflight */}
          <section className="setup-step">
            <div className="step-title-row">
              <div className="step-heading">
                <KeyRound size={18} />
                <h3>2. Hugging Face Token & Checkpoint Verification</h3>
              </div>
              {preparation.cache.preflight?.ok ? (
                <span className="pill pill-ok">
                  <CheckCircle2 size={13} /> Manifest Verified
                  {hfConfigured ? " (Token Saved)" : ""}
                </span>
              ) : (
                <span className="pill pill-neutral">
                  {hfConfigured ? "Token Saved" : "Optional Token / Unverified"}
                </span>
              )}
            </div>
            <p className="muted-sm">
              <code>Comfy-Org/Pixal3D</code>, <code>Comfy-Org/TRELLIS.2</code>, <code>Comfy-Org/MoGe</code>, and{" "}
              <code>Comfy-Org/BiRefNet</code> have component-specific terms, including MIT and the custom DINOv3
              License. Review the model notices before redistribution. Saving a Hugging Face Read token avoids rate
              limits and accelerates downloads.
            </p>
            <div className="code-row">
              <input
                type="password"
                className="input"
                placeholder={hfConfigured ? "Token configured (enter new token to replace)..." : "hf_... (optional read token)"}
                value={hfToken}
                onChange={(e) => setHfToken(e.target.value)}
              />
              <button className="btn btn-secondary" onClick={handleVerifyHf} disabled={busy === "hf"}>
                {busy === "hf" ? <Loader2 size={15} className="spin" /> : "Save & Verify Checkpoints"}
              </button>
            </div>
          </section>

          {/* Step 3: Local Preparation & Persistent Cache */}
          <section className="setup-step">
            <div className="step-title-row">
              <div className="step-heading">
                <HardDrive size={18} />
                <h3>3. Prepare Local Cache (Zero GPU Cost)</h3>
              </div>
              {cacheReady ? (
                <span className="pill pill-ok">
                  <CheckCircle2 size={13} /> Local Cache Ready
                </span>
              ) : (
                <span className="pill pill-warn">Preparation Recommended</span>
              )}
            </div>
            <p className="muted-sm">
              Caches <code>BiRefNet</code> ({formatBytes(preparation.cache.birefnet_size_bytes)}) locally so background
              cutouts run on your CPU before any Colab GPU is allocated, and builds the pinned worker archive.
            </p>

            <label className="checkbox-row">
              <input
                type="checkbox"
                checked={mirror3d}
                onChange={(e) => setMirror3d(e.target.checked)}
              />
              <span>
                Also mirror all 3D BF16 checkpoints locally (~
                {formatBytes(preparation.cache.total_remote_3d_bytes)}) as an offline backup
              </span>
            </label>

            {preparation.running && (
              <div className="prep-progress-box">
                <div className="prep-progress-meta">
                  <span>{preparation.stage}</span>
                  {preparation.bytes_total > 0 && (
                    <span>
                      {formatBytes(preparation.bytes_done)} / {formatBytes(preparation.bytes_total)}
                      {preparation.speed_mbps > 0 ? ` • ${preparation.speed_mbps.toFixed(1)} MB/s` : ""}
                    </span>
                  )}
                </div>
                {preparation.bytes_total > 0 && (
                  <div className="progress-track">
                    <div
                      className="progress-fill"
                      style={{
                        width: `${Math.min(100, (preparation.bytes_done / preparation.bytes_total) * 100)}%`,
                      }}
                    />
                  </div>
                )}
              </div>
            )}

            <div className="inline-actions" style={{ marginTop: 10 }}>
              <button
                className="btn btn-primary"
                onClick={handlePrepare}
                disabled={preparation.running || busy === "prep"}
              >
                {preparation.running || busy === "prep" ? (
                  <>
                    <Loader2 size={15} className="spin" /> Preparing Cache...
                  </>
                ) : cacheReady ? (
                  "Re-verify & Refresh Local Cache"
                ) : (
                  "Prepare & Cache Dependencies"
                )}
              </button>
              <span className="muted-xs">
                Worker bundle:{" "}
                {preparation.cache.worker_bundle_cached
                  ? formatBytes(preparation.cache.worker_bundle_size_bytes)
                  : "not built"}{" "}
                • Local 3D mirror: {formatBytes(preparation.cache.mirrored_bytes)}
              </span>
            </div>
          </section>
        </div>

        <div className="modal-footer">
          <button className="btn btn-primary" onClick={onClose}>
            Done — Open Studio
          </button>
        </div>
      </div>
    </div>
  );
};
