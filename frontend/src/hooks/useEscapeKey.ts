import { useEffect } from "react";

/**
 * Calls `onEscape` when Esc is pressed while `active`.
 * With `yieldToModal`, a modal dialog (`aria-modal="true"`) above the caller takes Esc first.
 */
export function useEscapeKey(active: boolean, onEscape: () => void, yieldToModal = false): void {
  useEffect(() => {
    if (!active) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      if (yieldToModal && document.querySelector('[aria-modal="true"]')) return;
      onEscape();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [active, onEscape, yieldToModal]);
}
