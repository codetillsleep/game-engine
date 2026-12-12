"use client";

import dynamic from "next/dynamic";
import { Suspense } from "react";

const AnnotateWorkspace = dynamic(
  () => import("./AnnotateWorkspace").then((mod) => mod.AnnotateWorkspace),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-screen w-screen items-center justify-center bg-[#2b2b2b] text-xs text-[#9a9a9a]">
        Initializing Annotation Studio...
      </div>
    ),
  },
);

export function AnnotateClientLoader() {
  return (
    <Suspense
      fallback={
        <div className="flex h-screen w-screen items-center justify-center bg-[#2b2b2b] text-xs text-[#9a9a9a]">
          Loading Annotation Studio...
        </div>
      }
    >
      <AnnotateWorkspace />
    </Suspense>
  );
}
