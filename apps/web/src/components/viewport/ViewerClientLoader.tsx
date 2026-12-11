"use client";

import dynamic from "next/dynamic";
import { Suspense } from "react";

const ViewportWorkspace = dynamic(
  () => import("./ViewportWorkspace").then((mod) => mod.ViewportWorkspace),
  {
    ssr: false,
    loading: () => (
      <div className="flex h-screen w-screen items-center justify-center bg-neutral-950 text-xs text-neutral-400">
        Initializing WebGL2 3D Viewport...
      </div>
    ),
  },
);

export function ViewerClientLoader() {
  return (
    <Suspense
      fallback={
        <div className="flex h-screen w-screen items-center justify-center bg-neutral-950 text-xs text-neutral-400">
          Loading 3D Viewport...
        </div>
      }
    >
      <ViewportWorkspace />
    </Suspense>
  );
}
