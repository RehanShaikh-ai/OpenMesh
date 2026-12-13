import React, { useRef, useState } from "react";
import {
  Check,
  ChevronDown,
  ChevronRight,
  Dices,
  ImagePlus,
  Layers,
  Loader2,
  Play,
  RotateCcw,
  Scissors,
  Sparkles,
  XCircle,
} from "lucide-react";
import { studioApi } from "../api";
import {
  MAX_QUALITY_DEFAULTS,
  type BgMode,
  type GenerationParams,
  type JobRecord,
  type ModelId,
  type RuntimeState,
} from "../types";

interface Props {
  jobs: JobRecord[];
  runtime: RuntimeState;
  activeReviewJob: JobRecord | null;
  onSelectJob: (jobId: string) => void;
  onRefresh: () => Promise<void>;
  onError: (msg: string) => void;
}

export const CreateAndQueuePanel: React.FC<Props> = ({
  jobs,
  runtime,
  activeReviewJob,
  onSelectJob,
  onRefresh,
  onError,
}) => {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [model, setModel] = useState<ModelId>("pixal3d");
  const [bgMode, setBgMode] = useState<BgMode>("auto");
  const [randomSeed, setRandomSeed] = useState(true);
  const [params, setParams] = useState<GenerationParams>({ ...MAX_QUALITY_DEFAULTS });
  const [showAdvanced, setShowAdvanced] = useState(false);
  const [cutoutViewMode, setCutoutViewMode] = useState<"cutout" | "source" | "split">("split");
  const [uploading, setUploading] = useState(false);
  const [busyJobId, setBusyJobId] = useState<string | null>(null);

  const isModifiedQuality =
    params.resolution !== 1536 ||
    params.texture_size !== 4096 ||
    params.max_num_tokens !== 49152 ||
    params.target_faces !== 1_000_000 ||
    !params.bake_normal_map ||
    !params.bake_ao_map;

  const effectiveParams = (): GenerationParams => ({
    ...params,
    seed: randomSeed ? Math.floor(Math.random() * 2_147_483_647) : params.seed,
  });

  const handleFiles = async (files: FileList | null) => {
    if (!files || files.length === 0) return;
    setUploading(true);
    try {
      for (const f of Array.from(files)) {
        const created = await studioApi.uploadImage(f, model, bgMode, effectiveParams());
        onSelectJob(created.id);
      }
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  };

  const handleReprocessCutout = async (job: JobRecord, nextMode: BgMode) => {
    setBgMode(nextMode);
    setBusyJobId(job.id);
    try {
      await studioApi.reprocessCutout(job.id, nextMode);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyJobId(null);
    }
  };

  const handleApproveAndQueue = async (job: JobRecord, alsoConnectL4 = false) => {
    setBusyJobId(job.id);
    try {
      const nextP = effectiveParams();
      await studioApi.enqueueJob(job.id, model, nextP);
      if (alsoConnectL4 && runtime.status === "DISCONNECTED") {
        await studioApi.connectRuntime("L4");
      }
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyJobId(null);
    }
  };

  const handleCancel = async (jobId: string) => {
    setBusyJobId(jobId);
    try {
      await studioApi.cancelJob(jobId);
      await onRefresh();
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusyJobId(null);
    }
  };

  const pendingOrActiveQueue = jobs.filter((j) =>
    ["CUTOUT_PROCESSING", "AWAITING_CUTOUT_APPROVAL", "QUEUED", "PREPARING_MODELS", "RUNNING", "TRANSFERRING_GLB", "VALIDATING"].includes(
      j.status
    )
  );

  return (
    <aside className="left-rail">
      {/* 1. Upload Reference Image */}
      <div className="panel-section">
        <div className="section-label">1. Reference Image & Local Cutout</div>
        <div
          className="dropzone"
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault();
            void handleFiles(e.dataTransfer.files);
          }}
        >
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            multiple
            hidden
            onChange={(e) => void handleFiles(e.target.files)}
          />
          {uploading ? (
            <Loader2 size={22} className="spin" />
          ) : (
            <ImagePlus size={22} className="accent-icon" />
          )}
          <div className="dropzone-title">
            {uploading ? "Uploading & extracting cutout..." : "Drop image(s) or click to upload"}
          </div>
          <div className="muted-xs">
            Runs BiRefNet locally on CPU ($0 GPU cost). Transparent PNGs auto-skip matting.
          </div>
        </div>

        <div className="bg-mode-bar">
          <span className="muted-xs">Background:</span>
          {(["auto", "force", "skip"] as BgMode[]).map((m) => (
            <button
              key={m}
              type="button"
              className={`chip-btn ${
                (activeReviewJob ? activeReviewJob.bg_mode : bgMode) === m ? "chip-active" : ""
              }`}
              onClick={() => {
                if (
                  activeReviewJob &&
                  ["AWAITING_CUTOUT_APPROVAL", "FAILED"].includes(activeReviewJob.status)
                ) {
                  void handleReprocessCutout(activeReviewJob, m);
                } else {
                  setBgMode(m);
                }
              }}
            >
              {m === "auto" ? "Auto" : m === "force" ? "Force BiRefNet" : "Skip"}
            </button>
          ))}
        </div>
      </div>

      {/* Cutout Review Card before Inference */}
      {activeReviewJob &&
        ["CUTOUT_PROCESSING", "AWAITING_CUTOUT_APPROVAL", "FAILED", "FAILED_OOM"].includes(
          activeReviewJob.status
        ) && (
          <div className="panel-section cutout-review-card">
            <div className="row-between">
              <span className="section-label">
                <Scissors size={13} /> Cutout Preview — {activeReviewJob.source_filename}
              </span>
              <div className="seg-mini">
                {(["split", "cutout", "source"] as const).map((v) => (
                  <button
                    key={v}
                    className={cutoutViewMode === v ? "active" : ""}
                    onClick={() => setCutoutViewMode(v)}
                  >
                    {v}
                  </button>
                ))}
              </div>
            </div>

            {activeReviewJob.status === "CUTOUT_PROCESSING" ? (
              <div className="cutout-loading">
                <Loader2 size={20} className="spin" />
                <span>{activeReviewJob.stage_detail || "Running local CPU BiRefNet..."}</span>
              </div>
            ) : (
              <>
                <div className={`cutout-compare-grid mode-${cutoutViewMode}`}>
                  {(cutoutViewMode === "source" || cutoutViewMode === "split") && (
                    <div className="img-frame">
                      <img
                        src={`/api/jobs/${activeReviewJob.id}/source-image?t=${activeReviewJob.updated_at}`}
                        alt="Original"
                      />
                      <span className="img-tag">Original</span>
                    </div>
                  )}
                  {(cutoutViewMode === "cutout" || cutoutViewMode === "split") &&
                    activeReviewJob.cutout_image_path && (
                      <div className="img-frame checkerboard">
                        <img
                          src={`/api/jobs/${activeReviewJob.id}/cutout-image?t=${activeReviewJob.updated_at}`}
                          alt="Cutout"
                        />
                        <span className="img-tag">Cutout</span>
                      </div>
                    )}
                </div>

                {activeReviewJob.stage_detail && (
                  <div className="muted-xs" style={{ marginTop: 6 }}>
                    {activeReviewJob.stage_detail}
                  </div>
                )}

                {activeReviewJob.error_message && (
                  <div className="alert-error-sm">{activeReviewJob.error_message}</div>
                )}

                <div className="approve-actions">
                  <button
                    className="btn btn-primary btn-block"
                    disabled={!activeReviewJob.cutout_image_path || busyJobId === activeReviewJob.id}
                    onClick={() => void handleApproveAndQueue(activeReviewJob, false)}
                  >
                    {busyJobId === activeReviewJob.id ? (
                      <Loader2 size={15} className="spin" />
                    ) : (
                      <Check size={15} />
                    )}
                    {runtime.status === "ACTIVE_IDLE" || runtime.status === "ACTIVE_BUSY"
                      ? "Approve & Generate 3D"
                      : "Approve & Add to FIFO Queue"}
                  </button>

                  {runtime.status === "DISCONNECTED" && activeReviewJob.cutout_image_path && (
                    <button
                      className="btn btn-secondary btn-block"
                      disabled={busyJobId === activeReviewJob.id}
                      onClick={() => void handleApproveAndQueue(activeReviewJob, true)}
                    >
                      <Play size={14} /> Approve, Connect L4 & Generate
                    </button>
                  )}
                </div>
              </>
            )}
          </div>
        )}

      {/* 2. Model Selection */}
      <div className="panel-section">
        <div className="section-label">2. 3D AI Model (Unquantized BF16)</div>
        <div className="model-grid">
          <button
            type="button"
            className={`model-card ${model === "pixal3d" ? "selected" : ""}`}
            onClick={() => setModel("pixal3d")}
          >
            <div className="row-between">
              <strong>Pixal3D</strong>
              <span className="tag-default">Default</span>
            </div>
            <p>Pixel-aligned 3D back-projection + MoGe-2 camera FoV + 4K PBR</p>
          </button>

          <button
            type="button"
            className={`model-card ${model === "trellis2" ? "selected" : ""}`}
            onClick={() => setModel("trellis2")}
          >
            <div className="row-between">
              <strong>TRELLIS.2</strong>
              <span className="tag-alt">4B Flow</span>
            </div>
            <p>Microsoft 4B O-Voxel structured latent cascade + 4K PBR</p>
          </button>
        </div>
      </div>

      {/* 3. Collapsible Advanced Generation Settings */}
      <div className="panel-section">
        <button
          type="button"
          className="drawer-toggle"
          onClick={() => setShowAdvanced((s) => !s)}
        >
          <span className="row-gap">
            {showAdvanced ? <ChevronDown size={15} /> : <ChevronRight size={15} />}
            <Sparkles size={14} />
            Generation Settings
          </span>
          <span className={`pill ${isModifiedQuality ? "pill-warn" : "pill-ok"}`}>
            {isModifiedQuality ? "Custom" : "Max Quality (1536 / 4K / 1M)"}
          </span>
        </button>

        {showAdvanced && (
          <div className="advanced-drawer">
            <div className="form-grid-2">
              <label>
                <span>Geometry Resolution</span>
                <select
                  className="select-sm"
                  value={params.resolution}
                  onChange={(e) => setParams({ ...params, resolution: Number(e.target.value) })}
                >
                  <option value={1536}>1536 (Maximum)</option>
                  <option value={1280}>1280</option>
                  <option value={1024}>1024</option>
                </select>
              </label>

              <label>
                <span>PBR Texture Resolution</span>
                <select
                  className="select-sm"
                  value={params.texture_size}
                  onChange={(e) => setParams({ ...params, texture_size: Number(e.target.value) })}
                >
                  <option value={4096}>4096 (4K Master)</option>
                  <option value={2048}>2048 (2K)</option>
                  <option value={1024}>1024 (1K)</option>
                </select>
              </label>

              <label>
                <span>Sparse Token Budget</span>
                <input
                  type="number"
                  className="input-sm"
                  step={1024}
                  min={8192}
                  max={131072}
                  value={params.max_num_tokens}
                  onChange={(e) => setParams({ ...params, max_num_tokens: Number(e.target.value) })}
                />
              </label>

              <label>
                <span>Master Mesh Target Faces</span>
                <input
                  type="number"
                  className="input-sm"
                  step={50000}
                  min={50000}
                  max={5000000}
                  value={params.target_faces}
                  onChange={(e) => setParams({ ...params, target_faces: Number(e.target.value) })}
                />
              </label>

              <label>
                <span>Structure Steps / CFG</span>
                <div className="split-inputs">
                  <input
                    type="number"
                    className="input-sm"
                    min={4}
                    max={50}
                    value={params.structure_steps}
                    onChange={(e) => setParams({ ...params, structure_steps: Number(e.target.value) })}
                  />
                  <input
                    type="number"
                    className="input-sm"
                    step={0.5}
                    value={params.structure_cfg}
                    onChange={(e) => setParams({ ...params, structure_cfg: Number(e.target.value) })}
                  />
                </div>
              </label>

              <label>
                <span>512 Shape Steps / CFG</span>
                <div className="split-inputs">
                  <input
                    type="number"
                    className="input-sm"
                    min={4}
                    max={50}
                    value={params.shape_512_steps}
                    onChange={(e) => setParams({ ...params, shape_512_steps: Number(e.target.value) })}
                  />
                  <input
                    type="number"
                    className="input-sm"
                    step={0.5}
                    value={params.shape_512_cfg}
                    onChange={(e) => setParams({ ...params, shape_512_cfg: Number(e.target.value) })}
                  />
                </div>
              </label>

              <label>
                <span>1536 HR Steps / CFG</span>
                <div className="split-inputs">
                  <input
                    type="number"
                    className="input-sm"
                    min={4}
                    max={50}
                    value={params.shape_hr_steps}
                    onChange={(e) => setParams({ ...params, shape_hr_steps: Number(e.target.value) })}
                  />
                  <input
                    type="number"
                    className="input-sm"
                    step={0.5}
                    value={params.shape_hr_cfg}
                    onChange={(e) => setParams({ ...params, shape_hr_cfg: Number(e.target.value) })}
                  />
                </div>
              </label>

              <label>
                <span>Texture Steps / Remesh</span>
                <div className="split-inputs">
                  <input
                    type="number"
                    className="input-sm"
                    min={4}
                    max={50}
                    value={params.texture_steps}
                    onChange={(e) => setParams({ ...params, texture_steps: Number(e.target.value) })}
                  />
                  <input
                    type="number"
                    className="input-sm"
                    step={64}
                    min={256}
                    max={1024}
                    value={params.remesh_resolution}
                    onChange={(e) => setParams({ ...params, remesh_resolution: Number(e.target.value) })}
                  />
                </div>
              </label>
            </div>

            <div className="seed-row">
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={randomSeed}
                  onChange={(e) => setRandomSeed(e.target.checked)}
                />
                <Dices size={14} />
                <span>Random Seed</span>
              </label>
              {!randomSeed && (
                <input
                  type="number"
                  className="input-sm"
                  value={params.seed}
                  onChange={(e) => setParams({ ...params, seed: Number(e.target.value) })}
                />
              )}
            </div>

            <div className="row-between" style={{ marginTop: 8 }}>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={params.bake_normal_map}
                  onChange={(e) => setParams({ ...params, bake_normal_map: e.target.checked })}
                />
                <span>Bake Normal Map</span>
              </label>
              <label className="checkbox-row">
                <input
                  type="checkbox"
                  checked={params.bake_ao_map}
                  onChange={(e) => setParams({ ...params, bake_ao_map: e.target.checked })}
                />
                <span>Bake AO Map</span>
              </label>
            </div>

            {isModifiedQuality && (
              <button
                type="button"
                className="btn btn-ghost btn-xs"
                style={{ marginTop: 8 }}
                onClick={() => setParams({ ...MAX_QUALITY_DEFAULTS })}
              >
                <RotateCcw size={12} /> Restore Maximum Quality Defaults
              </button>
            )}
          </div>
        )}
      </div>

      {/* 4. FIFO Job Queue */}
      <div className="panel-section queue-section">
        <div className="row-between">
          <span className="section-label">
            <Layers size={13} /> FIFO Queue ({pendingOrActiveQueue.length})
          </span>
          {runtime.loaded_models.length > 0 && (
            <span className="muted-xs">Warm: {runtime.loaded_models.join(", ")}</span>
          )}
        </div>

        {pendingOrActiveQueue.length === 0 ? (
          <div className="empty-queue muted-xs">
            No pending jobs. Upload an image above to preview its cutout and queue 3D generation.
          </div>
        ) : (
          <div className="queue-list">
            {pendingOrActiveQueue.map((j) => (
              <div
                key={j.id}
                className={`queue-item ${activeReviewJob?.id === j.id ? "selected" : ""}`}
                onClick={() => onSelectJob(j.id)}
              >
                <img
                  src={`/api/jobs/${j.id}/${j.cutout_image_path ? "cutout-image" : "source-image"}`}
                  alt={j.source_filename}
                  className="queue-thumb checkerboard"
                />
                <div className="queue-meta">
                  <div className="queue-name">{j.source_filename}</div>
                  <div className="muted-xs">
                    {j.model.toUpperCase()} • {j.stage}
                  </div>
                </div>
                {["AWAITING_CUTOUT_APPROVAL", "QUEUED", "PREPARING_MODELS", "RUNNING"].includes(j.status) && (
                  <button
                    className="icon-btn-sm"
                    title="Cancel job"
                    onClick={(e) => {
                      e.stopPropagation();
                      void handleCancel(j.id);
                    }}
                  >
                    <XCircle size={15} />
                  </button>
                )}
              </div>
            ))}
          </div>
        )}
      </div>
    </aside>
  );
};
