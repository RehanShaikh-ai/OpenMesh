import type { JobRecord } from "../types";

const UUID_RE = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}/i;

function modelShortLabel(model: string): string {
  if (model === "pixal3d_multiview") return "Multi-View";
  if (model === "trellis2") return "TRELLIS.2";
  return "Pixal3D";
}

export function formatAssetTitle(job: Pick<JobRecord, "id" | "display_name" | "source_filename" | "model">): string {
  const explicit = (job.display_name || "").trim();
  if (explicit && !UUID_RE.test(explicit)) {
    return explicit;
  }

  const rawSource = (job.source_filename || "").trim();
  if (rawSource) {
    const base = rawSource.replace(/\.[^/.]+$/, "");
    const withoutUuidPrefix = base.replace(/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}[_-]?/i, "");
    if (withoutUuidPrefix && !UUID_RE.test(withoutUuidPrefix)) {
      return withoutUuidPrefix.replace(/[_-]+/g, " ").trim();
    }
  }

  const shortHex = job.id.replace(/-/g, "").slice(0, 6).toUpperCase();
  return `${modelShortLabel(job.model)} · ${shortHex}`;
}

export function formatShortCode(id: string): string {
  return id.replace(/-/g, "").slice(0, 6).toUpperCase();
}
