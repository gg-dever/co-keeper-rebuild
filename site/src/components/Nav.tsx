import { useEffect, useRef, useState } from "react";

const SECTIONS = [
  ["summary", "Summary"],
  ["problem", "Problem"],
  ["data", "Data"],
  ["pipeline", "Pipeline"],
  ["evaluation", "Evaluation"],
  ["study", "What was tried"],
  ["auto-post", "Auto-posting"],
  ["try", "Try it"],
  ["real-data", "Real data"],
  ["history", "History"],
  ["limits", "Limits"],
] as const;

export function Nav() {
  const [current, setCurrent] = useState<string>("");
  const list = useRef<HTMLUListElement>(null);

  useEffect(() => {
    // the current section is the one crossing a line just under the nav bar
    const observer = new IntersectionObserver(
      (entries) => entries.forEach((e) => e.isIntersecting && setCurrent(e.target.id)),
      { rootMargin: "-20% 0px -75% 0px" },
    );
    document.querySelectorAll("main > section").forEach((s) => observer.observe(s));
    return () => observer.disconnect();
  }, []);

  useEffect(() => {
    const box = list.current;
    const link = box?.querySelector<HTMLElement>("[aria-current]");
    if (box && link) box.scrollLeft = link.offsetLeft - (box.clientWidth - link.offsetWidth) / 2;
  }, [current]);

  return (
    <nav aria-label="Sections">
      <a className="brand" href="#top">
        Co-Keeper
      </a>
      <ul ref={list}>
        {SECTIONS.map(([id, label]) => (
          <li key={id}>
            <a href={`#${id}`} aria-current={current === id ? "location" : undefined}>
              {label}
            </a>
          </li>
        ))}
      </ul>
    </nav>
  );
}
