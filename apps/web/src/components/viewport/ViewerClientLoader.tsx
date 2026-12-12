"use client";

import dynamic from "next/dynamic";
import { Suspense } from "react";

const ViewportWorkspace = dynamic(
  () => import("./ViewportWorkspace").then((mod) => mod.ViewportWorkspace),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-screen w-screen items-center justify-center bg-[#2b2b2b] text-xs text-[#9a9a9a]">
        Initializing WebGL2 3D Viewport...
      </div>
    ),
  },
);

export function ViewerClientLoader() {
  return (
    <Suspense
      fallback={
        <div className="flex h-screen w-screen items-center justify-center bg-[#2b2b2b] text-xs text-[#9a9a9a]">
          Loading 3D Viewport...
        </div>
      }
    >
      <ViewportWorkspace />
    </Suspense>
  );
}
