"use client";

import dynamic from "next/dynamic";
import { Suspense } from "react";

const AnnotateWorkspace = dynamic(
  () => import("./AnnotateWorkspace").then((mod) => mod.AnnotateWorkspace),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-screen w-screen items-center justify-center bg-neutral-950 text-xs text-neutral-400">
        Initializing Annotation Studio...
      </div>
    ),
  },
);

export function AnnotateClientLoader() {
  return (
    <Suspense
      fallback={
        <div className="flex h-screen w-screen items-center justify-center bg-neutral-950 text-xs text-neutral-400">
          Loading Annotation Studio...
        </div>
      }
    >
      <AnnotateWorkspace />
    </Suspense>
  );
}
