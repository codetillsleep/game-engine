import Link from "next/link";

export default function HomePage() {
  return (
    <main className="mx-auto flex min-h-screen max-w-4xl flex-col justify-center gap-6 px-6 py-16">
      <div className="space-y-2">
        <p className="text-xs font-semibold uppercase tracking-widest text-neutral-400">
          Phase 1 Foundation
        </p>
        <h1 className="text-3xl font-bold tracking-tight">AI 3D Platform</h1>
        <p className="max-w-2xl text-sm text-neutral-300">
          Upload, analyze, repair, auto-rig, animate, and export 3D models. Open
          the persistent 3D viewport or sign in to manage your projects.
        </p>
      </div>

      <div className="flex flex-wrap gap-3">
        <Link
          href="/viewer"
          className="rounded-md bg-sky-500 px-4 py-2 text-sm font-semibold text-neutral-950 hover:bg-sky-400"
        >
          Open 3D Viewport
        </Link>
        <Link
          href="/projects"
          className="rounded-md bg-neutral-100 px-4 py-2 text-sm font-semibold text-neutral-950 hover:bg-neutral-200"
        >
          Open Projects
        </Link>
        <Link
          href="/login"
          className="rounded-md border border-neutral-700 px-4 py-2 text-sm hover:bg-neutral-800"
        >
          Sign in
        </Link>
        <Link
          href="/register"
          className="rounded-md border border-neutral-700 px-4 py-2 text-sm hover:bg-neutral-800"
        >
          Create account
        </Link>
      </div>

      <div className="grid gap-4 sm:grid-cols-2">
        <div className="rounded-lg border border-neutral-800 bg-neutral-900/60 p-4">
          <h2 className="text-sm font-semibold">Projects Workspace</h2>
          <p className="mt-1 text-xs text-neutral-400">
            Org-scoped CRUD, search, sort, 24/page cursor pagination, and 30-day
            soft-delete restore.
          </p>
        </div>
        <div className="rounded-lg border border-neutral-800 bg-neutral-900/60 p-4">
          <h2 className="text-sm font-semibold">3D R3F Viewport</h2>
          <p className="mt-1 text-xs text-neutral-400">
            Orbit/pan/zoom, auto-frame, turntable, 6 shading modes, grid/axes/bbox,
            inspector, and adaptive LOD.
          </p>
        </div>
      </div>
    </main>
  );
}
