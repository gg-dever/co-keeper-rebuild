import { useEffect } from "react";

const SETTLE_MS = 4000;
const USER_INPUT = ["wheel", "touchstart", "keydown", "mousedown"] as const;

/**
 * Land on the section named in the URL fragment on a fresh load.
 *
 * The page is rendered on the client, so when the browser looks for `#try` the element does not
 * exist yet and it stays at the top. Sections above the target also change height once the model
 * has loaded, so the target is re-aligned while the layout settles, until the reader scrolls
 * themselves or a few seconds pass.
 */
export function useHashAnchor(): void {
  useEffect(() => {
    const id = decodeURIComponent(window.location.hash.slice(1));
    if (!id) return;
    const target = document.getElementById(id);
    if (!target) return;

    const align = () => target.scrollIntoView({ block: "start", behavior: "instant" });
    align();

    const observer = new ResizeObserver(align);
    observer.observe(document.body);
    const stop = () => {
      observer.disconnect();
      window.clearTimeout(timer);
      USER_INPUT.forEach((t) => window.removeEventListener(t, stop));
    };
    const timer = window.setTimeout(stop, SETTLE_MS);
    USER_INPUT.forEach((t) => window.addEventListener(t, stop, { passive: true, once: true }));
    return stop;
  }, []);
}
