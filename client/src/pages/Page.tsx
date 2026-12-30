import type { ReactNode } from "react";

export function Page({ title, children }: { title: string; children: ReactNode }) {
  return (
    <main>
      <header className="page-head">
        <div>
          <a className="text-button" href="#/">Battle Line</a>
          <h1>{title}</h1>
        </div>
      </header>
      <div className="page">{children}</div>
    </main>
  );
}
