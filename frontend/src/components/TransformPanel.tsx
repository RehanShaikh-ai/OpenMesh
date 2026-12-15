import React, { useMemo, useState } from "react";
import {
  ArrowDownToLine,
  Compass,
  Loader2,
  Maximize2,
  Redo2,
  RotateCcw,
  RotateCw,
  Scaling,
  Undo2,
  X,
} from "lucide-react";
import * as THREE from "three";
import { studioApi } from "../api";
import type { JobRecord, PivotMode, TransformConfig, TransformGizmoMode } from "../types";

export const DEFAULT_TRANSFORM_CONFIG: TransformConfig = {
  pivot_mode: "bottom_center",
  rotation_deg: [0, 0, 0],
  translation: [0, 0, 0],
  scale: [1, 1, 1],
  uniform_scale: true,
  auto_upright_applied: false,
  origin_source: null,
  tilt_deg: null,
  diagnosis: null,
};

interface Props {
  open: boolean;
  embedded?: boolean;
  onClose: () => void;
  job: JobRecord | null;
  transformConfig: TransformConfig;
  rawDimensions: [number, number, number] | null;
  gizmoMode: TransformGizmoMode;
  canUndo: boolean;
  canRedo: boolean;
  onChangeGizmoMode: (mode: TransformGizmoMode) => void;
  onCommitTransform: (next: TransformConfig) => void;
  onUndo: () => void;
  onRedo: () => void;
  onReset: () => void;
  onError: (msg: string) => void;
}

function roundNum(v: number, digits = 3): number {
  const f = Math.pow(10, digits);
  return Math.round(v * f) / f;
}

function computeAlignedDimensions(
  rawDims: [number, number, number],
  rotDeg: [number, number, number],
  scale: [number, number, number]
): [number, number, number] {
  const hw = (rawDims[0] * scale[0]) / 2;
  const hh = (rawDims[1] * scale[1]) / 2;
  const hd = (rawDims[2] * scale[2]) / 2;
  const euler = new THREE.Euler(
    THREE.MathUtils.degToRad(rotDeg[0]),
    THREE.MathUtils.degToRad(rotDeg[1]),
    THREE.MathUtils.degToRad(rotDeg[2]),
    "XYZ"
  );
  const mat = new THREE.Matrix4().makeRotationFromEuler(euler);
  const box = new THREE.Box3();
  const pt = new THREE.Vector3();
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      for (const sz of [-1, 1]) {
        pt.set(sx * hw, sy * hh, sz * hd).applyMatrix4(mat);
        box.expandByPoint(pt);
      }
    }
  }
  const size = box.getSize(new THREE.Vector3());
  return [roundNum(size.x, 3), roundNum(size.y, 3), roundNum(size.z, 3)];
}

export const TransformPanel: React.FC<Props> = ({
  open,
  embedded = false,
  onClose,
  job,
  transformConfig,
  rawDimensions,
  gizmoMode,
  canUndo,
  canRedo,
  onChangeGizmoMode,
  onCommitTransform,
  onUndo,
  onRedo,
  onReset,
  onError,
}) => {
  const [autoOrienting, setAutoOrienting] = useState(false);

  const rawDims: [number, number, number] = rawDimensions || [1, 1, 1];
  const currentDims = useMemo(
    () =>
      computeAlignedDimensions(
        rawDims,
        transformConfig.rotation_deg,
        transformConfig.scale
      ),
    [rawDims, transformConfig.rotation_deg, transformConfig.scale]
  );

  if (!open) return null;

  const updateTuple = (
    field: "rotation_deg" | "translation" | "scale",
    axis: 0 | 1 | 2,
    val: number
  ) => {
    if (!Number.isFinite(val)) return;
    const next: TransformConfig = {
      ...transformConfig,
      rotation_deg: [...transformConfig.rotation_deg] as [number, number, number],
      translation: [...transformConfig.translation] as [number, number, number],
      scale: [...transformConfig.scale] as [number, number, number],
    };
    if (field === "scale") {
      const clamped = Math.max(0.05, Math.min(20, val));
      if (transformConfig.uniform_scale) {
        next.scale = [clamped, clamped, clamped];
      } else {
        next.scale[axis] = clamped;
      }
    } else {
      next[field][axis] = val;
    }
    onCommitTransform(next);
  };

  const handleAutoUpright = async () => {
    if (!job || job.status !== "COMPLETED") return;
    setAutoOrienting(true);
    try {
      const res = await studioApi.autoOrientJob(job.id, {
        pivot_mode: transformConfig.pivot_mode,
        normalize_scale: false,
      });
      onCommitTransform(res.config);
    } catch (e) {
      onError(e instanceof Error ? e.message : String(e));
    } finally {
      setAutoOrienting(false);
    }
  };

  const handleSnapToGround = () => {
    // Compute rotated bounding box min Y relative to pivot and snap translation.y so bottom sits on y = 0
    const [rw, rh, rd] = rawDims;
    const [sx, sy, sz] = transformConfig.scale;
    const euler = new THREE.Euler(
      THREE.MathUtils.degToRad(transformConfig.rotation_deg[0]),
      THREE.MathUtils.degToRad(transformConfig.rotation_deg[1]),
      THREE.MathUtils.degToRad(transformConfig.rotation_deg[2]),
      "XYZ"
    );
    const rotMat = new THREE.Matrix4().makeRotationFromEuler(euler);

    // Local bounding corners relative to selected pivot
    const yMinLocal = transformConfig.pivot_mode === "bottom_center" ? 0 : -rh / 2;
    const yMaxLocal = transformConfig.pivot_mode === "bottom_center" ? rh : rh / 2;
    const box = new THREE.Box3();
    const v = new THREE.Vector3();
    for (const x of [-rw / 2, rw / 2]) {
      for (const y of [yMinLocal, yMaxLocal]) {
        for (const z of [-rd / 2, rd / 2]) {
          v.set(x * sx, y * sy, z * sz).applyMatrix4(rotMat);
          box.expandByPoint(v);
        }
      }
    }
    const center = box.getCenter(new THREE.Vector3());
    onCommitTransform({
      ...transformConfig,
      translation: [
        roundNum(-center.x, 4),
        roundNum(-box.min.y, 4),
        roundNum(-center.z, 4),
      ],
    });
  };

  const handleNormalizeScale = () => {
    const maxDim = Math.max(currentDims[0], currentDims[1], currentDims[2], 1e-4);
    const factor = 1.0 / maxDim;
    const nextScale: [number, number, number] = [
      roundNum(transformConfig.scale[0] * factor, 4),
      roundNum(transformConfig.scale[1] * factor, 4),
      roundNum(transformConfig.scale[2] * factor, 4),
    ];
    onCommitTransform({
      ...transformConfig,
      scale: nextScale,
      translation: [
        roundNum(transformConfig.translation[0] * factor, 4),
        roundNum(transformConfig.translation[1] * factor, 4),
        roundNum(transformConfig.translation[2] * factor, 4),
      ],
    });
  };

  const handleDimensionChange = (axis: 0 | 1 | 2, targetDim: number) => {
    if (!Number.isFinite(targetDim) || targetDim <= 0.01) return;
    const curDim = Math.max(1e-4, currentDims[axis]);
    const ratio = targetDim / curDim;
    const nextScale: [number, number, number] = transformConfig.uniform_scale
      ? [
          roundNum(transformConfig.scale[0] * ratio, 4),
          roundNum(transformConfig.scale[1] * ratio, 4),
          roundNum(transformConfig.scale[2] * ratio, 4),
        ]
      : [
          axis === 0 ? roundNum(transformConfig.scale[0] * ratio, 4) : transformConfig.scale[0],
          axis === 1 ? roundNum(transformConfig.scale[1] * ratio, 4) : transformConfig.scale[1],
          axis === 2 ? roundNum(transformConfig.scale[2] * ratio, 4) : transformConfig.scale[2],
        ];
    onCommitTransform({ ...transformConfig, scale: nextScale });
  };

  const rotateBy = (axis: 0 | 1 | 2, deltaDeg: number) => {
    const nextRot = [...transformConfig.rotation_deg] as [number, number, number];
    nextRot[axis] = roundNum(nextRot[axis] + deltaDeg, 2);
    onCommitTransform({ ...transformConfig, rotation_deg: nextRot });
  };

  return (
    <div className={embedded ? "embedded-panel-body" : "side-drawer drawer-right lookdev-drawer"} aria-label="Orientation and Transform Tools">
      <div className={embedded ? "embedded-subtoolbar" : "drawer-header"}>
        <span className={embedded ? "muted-xs" : "drawer-title"}>
          {embedded ? "Non-destructive placement" : "Orientation & Transform"}
        </span>
        <div className="drawer-header-actions">
          <button
            type="button"
            className="icon-btn"
            onClick={onUndo}
            disabled={!canUndo}
            title="Undo transform"
            aria-label="Undo transform"
          >
            <Undo2 size={14} />
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={onRedo}
            disabled={!canRedo}
            title="Redo transform"
            aria-label="Redo transform"
          >
            <Redo2 size={14} />
          </button>
          <button
            type="button"
            className="icon-btn"
            onClick={onReset}
            title="Reset all transforms"
            aria-label="Reset transforms"
          >
            <RotateCcw size={14} />
          </button>
          {!embedded && (
            <button type="button" className="icon-btn" onClick={onClose} title="Close" aria-label="Close Transform">
              <X size={15} />
            </button>
          )}
        </div>
      </div>

      <div className="drawer-scroll lookdev-body">
        {transformConfig.diagnosis && (
          <div className="diagnosis-banner">
            <Compass size={13} />
            <span>{transformConfig.diagnosis}</span>
          </div>
        )}

        <div className="look-group">
          <div className="look-group-title">Automatic Alignment</div>
          <div className="btn-row-wrap">
            <button
              type="button"
              className="btn btn-primary btn-xs"
              disabled={!job || job.status !== "COMPLETED" || autoOrienting}
              onClick={handleAutoUpright}
            >
              {autoOrienting ? <Loader2 size={12} className="spin" /> : <Compass size={12} />}
              Auto Upright
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-xs"
              disabled={!job || job.status !== "COMPLETED"}
              onClick={handleSnapToGround}
            >
              <ArrowDownToLine size={12} />
              Snap to Ground
            </button>
            <button
              type="button"
              className="btn btn-secondary btn-xs"
              disabled={!job || job.status !== "COMPLETED"}
              onClick={handleNormalizeScale}
            >
              <Maximize2 size={12} />
              Normalize
            </button>
          </div>

          <div className="inline-field-row">
            <span className="muted-xs">Pivot</span>
            <div className="seg-group">
              {(
                [
                  ["bottom_center", "Bottom"],
                  ["center", "Center"],
                  ["origin", "Origin"],
                ] as Array<[PivotMode, string]>
              ).map(([pm, label]) => (
                <button
                  key={pm}
                  type="button"
                  className={`seg-btn ${transformConfig.pivot_mode === pm ? "active" : ""}`}
                  onClick={() => onCommitTransform({ ...transformConfig, pivot_mode: pm })}
                >
                  {label}
                </button>
              ))}
            </div>
          </div>
        </div>

        <div className="look-group">
          <div className="look-group-title">Viewport Gizmo</div>
          <div className="seg-group">
            {(
              [
                ["off", "Off"],
                ["translate", "Move"],
                ["rotate", "Rotate"],
                ["scale", "Scale"],
              ] as Array<[TransformGizmoMode, string]>
            ).map(([gm, label]) => (
              <button
                key={gm}
                type="button"
                className={`seg-btn ${gizmoMode === gm ? "active" : ""}`}
                onClick={() => onChangeGizmoMode(gm)}
              >
                {label}
              </button>
            ))}
          </div>
        </div>

        <div className="look-group">
          <div className="row-between">
            <span className="look-group-title">Rotation (deg)</span>
            <div className="quick-rot-row">
              {(["X", "Y", "Z"] as const).map((ax, i) => (
                <button
                  key={ax}
                  type="button"
                  className="btn btn-ghost btn-xxs"
                  onClick={() => rotateBy(i as 0 | 1 | 2, 90)}
                  title={`Rotate +90° around ${ax}`}
                >
                  <RotateCw size={10} /> {ax}90
                </button>
              ))}
            </div>
          </div>
          <div className="xyz-grid">
            {(["X", "Y", "Z"] as const).map((label, idx) => (
              <label key={label} className="xyz-field">
                <span className="xyz-axis">{label}</span>
                <input
                  type="number"
                  step={0.5}
                  value={roundNum(transformConfig.rotation_deg[idx], 2)}
                  onChange={(e) => updateTuple("rotation_deg", idx as 0 | 1 | 2, Number(e.target.value))}
                />
              </label>
            ))}
          </div>
        </div>

        <div className="look-group">
          <div className="look-group-title">Translation (m)</div>
          <div className="xyz-grid">
            {(["X", "Y", "Z"] as const).map((label, idx) => (
              <label key={label} className="xyz-field">
                <span className="xyz-axis">{label}</span>
                <input
                  type="number"
                  step={0.02}
                  value={roundNum(transformConfig.translation[idx], 3)}
                  onChange={(e) => updateTuple("translation", idx as 0 | 1 | 2, Number(e.target.value))}
                />
              </label>
            ))}
          </div>
        </div>

        <div className="look-group">
          <div className="row-between">
            <span className="look-group-title">
              <Scaling size={12} /> Scale
            </span>
            <label className="checkbox-row-sm">
              <input
                type="checkbox"
                checked={transformConfig.uniform_scale}
                onChange={(e) => {
                  const uni = e.target.checked;
                  const s = transformConfig.scale[0];
                  onCommitTransform({
                    ...transformConfig,
                    uniform_scale: uni,
                    scale: uni ? [s, s, s] : transformConfig.scale,
                  });
                }}
              />
              <span>Uniform</span>
            </label>
          </div>
          <div className="xyz-grid">
            {(["X", "Y", "Z"] as const).map((label, idx) => (
              <label key={label} className="xyz-field">
                <span className="xyz-axis">{label}</span>
                <input
                  type="number"
                  step={0.05}
                  min={0.05}
                  max={20}
                  value={roundNum(transformConfig.scale[idx], 3)}
                  onChange={(e) => updateTuple("scale", idx as 0 | 1 | 2, Number(e.target.value))}
                />
              </label>
            ))}
          </div>
        </div>

        <div className="look-group">
          <div className="look-group-title">World Dimensions (W × H × D)</div>
          <div className="xyz-grid">
            {(["W", "H", "D"] as const).map((label, idx) => (
              <label key={label} className="xyz-field">
                <span className="xyz-axis">{label}</span>
                <input
                  type="number"
                  step={0.05}
                  min={0.02}
                  value={currentDims[idx]}
                  onChange={(e) => handleDimensionChange(idx as 0 | 1 | 2, Number(e.target.value))}
                />
              </label>
            ))}
          </div>
          <span className="muted-xs">
            Approved transforms are non-destructive in the viewport and automatically baked into exported GLBs while preserving UVs and materials.
          </span>
        </div>
      </div>
    </div>
  );
};
