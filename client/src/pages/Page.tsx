import type { ReactNode } from "react";

export function Page({ title, children }: { title: string; children: ReactNode }) {
  return (
    <main className="page">
      <a className="text-button back-link" href="#/">Battle Line</a>
      <h1>{title}</h1>
      {children}
    </main>
  );
}
