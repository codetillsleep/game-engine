"use client";

import dynamic from "next/dynamic";
import { Suspense } from "react";

const RigWorkspace = dynamic(
  () => import("./RigWorkspace").then((mod) => mod.RigWorkspace),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-screen w-screen items-center justify-center bg-[#19191c] text-xs text-[#9a9a9a]">
        Initializing Rig Editor...
      </div>
    ),
  },
);

export function RigClientLoader() {
  return (
    <Suspense
      fallback={
        <div className="flex h-screen w-screen items-center justify-center bg-[#19191c] text-xs text-[#9a9a9a]">
          Loading Rig Editor...
        </div>
      }
    >
      <RigWorkspace />
    </Suspense>
  );
}
