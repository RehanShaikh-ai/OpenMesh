import { useCallback, useLayoutEffect, useRef, useState } from "react";

export function useExitPresence(open: boolean) {
  const [present, setPresent] = useState(open);
  const elementRef = useRef<HTMLElement | null>(null);
  const ref = useCallback((element: HTMLElement | null) => {
    elementRef.current = element;
  }, []);

  useLayoutEffect(() => {
    if (open) {
      setPresent(true);
      return;
    }
    if (!present) return;

    let current = true;
    const animations = elementRef.current?.getAnimations() ?? [];
    void Promise.allSettled(animations.map((animation) => animation.finished)).then(() => {
      if (current) setPresent(false);
    });
    return () => { current = false; };
  }, [open, present]);

  return {
    present: open || present,
    exitClass: open ? "" : " is-leaving",
    exitProps: { ref, inert: open ? undefined : "", "aria-hidden": open ? undefined : true },
  };
}
