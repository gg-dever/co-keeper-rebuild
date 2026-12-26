import { Nav } from "./components/Nav";
import { REPO, file } from "./data";
import { AutoPost } from "./sections/AutoPost";
import { Data } from "./sections/Data";
import { Evaluation } from "./sections/Evaluation";
import { Hero } from "./sections/Hero";
import { History } from "./sections/History";
import { Limits } from "./sections/Limits";
import { Pipeline } from "./sections/Pipeline";
import { Problem } from "./sections/Problem";
import { RealData } from "./sections/RealData";
import { Study } from "./sections/Study";
import { Summary } from "./sections/Summary";
import { TryIt } from "./sections/TryIt";
import { useHashAnchor } from "./useHashAnchor";

export function App() {
  useHashAnchor();
  return (
    <>
      <a className="skip" href="#main">
        Skip to content
      </a>
      <Nav />
      <main id="main">
        <Hero />
        <Summary />
        <Problem />
        <Data />
        <Pipeline />
        <Evaluation />
        <Study />
        <AutoPost />
        <TryIt />
        <RealData />
        <History />
        <Limits />
      </main>
      <footer>
        <p>
          All data on this page is synthetic unless a section says otherwise. Numbers are read from the
          repository's <a href={file("results/results.md")}>result files</a> when the page is built.
        </p>
        <p>
          <a href={REPO}>Source on GitHub</a> · <a href={file("AUDIT.md")}>Self-audit</a> · MIT license
        </p>
      </footer>
    </>
  );
}
