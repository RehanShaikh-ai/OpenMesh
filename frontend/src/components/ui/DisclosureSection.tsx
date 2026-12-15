import React, { useState } from "react";
import { ChevronDown, ChevronRight } from "lucide-react";

interface Props {
  title: string;
  summary?: string;
  defaultOpen?: boolean;
  children: React.ReactNode;
}

export const DisclosureSection: React.FC<Props> = ({
  title,
  summary,
  defaultOpen = false,
  children,
}) => {
  const [open, setOpen] = useState(defaultOpen);

  return (
    <div className="om-disclosure">
      <button
        type="button"
        className="om-disclosure-trigger"
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        <span className="om-disclosure-left">
          {open ? (
            <ChevronDown size={15} aria-hidden="true" />
          ) : (
            <ChevronRight size={15} aria-hidden="true" />
          )}
          <span>{title}</span>
        </span>
        {summary && <span className="om-disclosure-summary">{summary}</span>}
      </button>
      {open && <div className="om-disclosure-body">{children}</div>}
    </div>
  );
};
