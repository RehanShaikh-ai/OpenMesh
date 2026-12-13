import React, { useCallback, useEffect, useState } from "react";
import { studioApi } from "./api";
import { AssetHistoryDrawer } from "./components/AssetHistoryDrawer";
import { CreateAndQueuePanel } from "./components/CreateAndQueuePanel";
import { ProgressAndDiagnostics } from "./components/ProgressAndDiagnostics";
import { RuntimeHeader } from "./components/RuntimeHeader";
import { SetupWizardModal } from "./components/SetupWizardModal";
import { Viewport3D } from "./components/Viewport3D";
import { MAX_QUALITY_DEFAULTS, type BootstrapPayload, type JobRecord } from "./types";

export const App: React.FC = () => {
  const [data, setData] = useState<BootstrapPayload | null>(null);
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const [activeVariant, setActiveVariant] = useState<string>("master");
  const [setupOpen, setSetupOpen] = useState(false);
  const [toastError, setToastError] = useState<string | null>(null);
  const [didInitialWizardCheck, setDidInitialWizardCheck] = useState(false);

  const refresh = useCallback(async () => {
    try {
      const boot = await studioApi.bootstrap();
      setData(boot);
      if (!didInitialWizardCheck) {
        setDidInitialWizardCheck(true);
        if (!boot.auth.google.authenticated || !boot.preparation.cache.birefnet_cached) {
          setSetupOpen(true);
        }
      }
      setSelectedJobId((prev) => {
        if (prev && boot.jobs.some((j) => j.id === prev)) return prev;
        return boot.jobs[0]?.id ?? null;
      });
    } catch (e) {
      setToastError(e instanceof Error ? e.message : String(e));
    }
  }, [didInitialWizardCheck]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  // Subscribe to backend SSE live updates
  useEffect(() => {
    const es = new EventSource("/api/events");
    es.onmessage = (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg.type === "snapshot") {
          setData((prev) =>
            prev
              ? {
                  ...prev,
                  runtime: msg.data.runtime ?? prev.runtime,
                  settings: msg.data.settings ?? prev.settings,
                  preparation: msg.data.preparation?.cache
                    ? msg.data.preparation
                    : { ...prev.preparation, ...msg.data.preparation },
                }
              : prev
          );
        } else if (msg.type === "job_updated" && msg.data?.job) {
          const updatedJob: JobRecord = msg.data.job;
          setData((prev) => {
            if (!prev) return prev;
            const exists = prev.jobs.some((j) => j.id === updatedJob.id);
            const nextJobs = exists
              ? prev.jobs.map((j) => (j.id === updatedJob.id ? updatedJob : j))
              : [updatedJob, ...prev.jobs];
            return { ...prev, jobs: nextJobs };
          });
        }
      } catch {
        // ignore malformed SSE comment
      }
    };
    return () => es.close();
  }, []);

  if (!data) {
    return (
      <div className="loading-screen">
        <div className="brand-mark">OM</div>
        <div>Starting OpenMesh Studio...</div>
      </div>
    );
  }

  const activeRunningJob =
    data.jobs.find((j) => j.id === data.runtime.active_job_id) ||
    data.jobs.find((j) =>
      ["PREPARING_MODELS", "RUNNING", "TRANSFERRING_GLB", "VALIDATING"].includes(j.status)
    ) ||
    null;

  const selectedJob = data.jobs.find((j) => j.id === selectedJobId) || activeRunningJob || null;

  const handleRetryJob = async (job: JobRecord) => {
    try {
      const merged = { ...MAX_QUALITY_DEFAULTS, ...(job.params || {}) };
      await studioApi.enqueueJob(job.id, job.model, merged);
      await refresh();
    } catch (e) {
      setToastError(e instanceof Error ? e.message : String(e));
    }
  };

  return (
    <div className="studio-shell">
      <RuntimeHeader
        runtime={data.runtime}
        settings={data.settings}
        googleAuthenticated={data.auth.google.authenticated}
        onOpenSetup={() => setSetupOpen(true)}
        onRefresh={refresh}
        onError={setToastError}
      />

      {toastError && (
        <div className="top-toast-error" onClick={() => setToastError(null)}>
          <span>{toastError}</span>
          <button className="btn-link-xs">Dismiss</button>
        </div>
      )}

      <div className="workspace-grid">
        <CreateAndQueuePanel
          jobs={data.jobs}
          runtime={data.runtime}
          activeReviewJob={selectedJob}
          onSelectJob={(id) => {
            setSelectedJobId(id);
            setActiveVariant("master");
          }}
          onRefresh={refresh}
          onError={setToastError}
        />

        <div className="center-column">
          <Viewport3D job={selectedJob} activeVariant={activeVariant} />
          <ProgressAndDiagnostics
            job={activeRunningJob || selectedJob}
            runtime={data.runtime}
            settings={data.settings}
            onRetryJob={(j) => void handleRetryJob(j)}
          />
        </div>

        <AssetHistoryDrawer
          jobs={data.jobs}
          selectedJobId={selectedJob?.id ?? null}
          activeVariant={activeVariant}
          exportPresets={data.export_presets}
          onSelectJob={setSelectedJobId}
          onSelectVariant={setActiveVariant}
          onRefresh={refresh}
          onError={setToastError}
        />
      </div>

      <SetupWizardModal
        open={setupOpen}
        onClose={() => setSetupOpen(false)}
        google={data.auth.google}
        hfConfigured={data.auth.hf_token_configured}
        preparation={data.preparation}
        settings={data.settings}
        comfyVersion={`${data.comfyui.version_tag} (${data.comfyui.commit_sha.slice(0, 8)})`}
        onRefresh={refresh}
      />
    </div>
  );
};
