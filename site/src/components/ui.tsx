import type { ReactNode } from "react";
import type { Tier } from "../model/types";

export function Section(props: {
  id: string;
  title: string;
  lead?: ReactNode;
  children: ReactNode;
}) {
  return (
    <section id={props.id} aria-labelledby={`${props.id}-title`}>
      <h2 id={`${props.id}-title`}>{props.title}</h2>
      {props.lead && <p className="lead">{props.lead}</p>}
      {props.children}
    </section>
  );
}

export function Card(props: { title?: string; note?: ReactNode; children: ReactNode; className?: string }) {
  return (
    <div className={`card ${props.className ?? ""}`}>
      {props.title && <h3>{props.title}</h3>}
      {props.note && <p className="note">{props.note}</p>}
      {props.children}
    </div>
  );
}

const TIER_TEXT: Record<Tier, string> = {
  green: "Green: accept",
  yellow: "Yellow: quick check",
  red: "Red: a person decides",
};

export function TierBadge({ tier }: { tier: Tier }) {
  return <span className={`tier tier-${tier}`}>{TIER_TEXT[tier]}</span>;
}

export function DataTable(props: { caption: string; head: string[]; rows: ReactNode[][] }) {
  return (
    <div className="scroll" tabIndex={0} role="region" aria-label={props.caption}>
      <table>
        <caption>{props.caption}</caption>
        <thead>
          <tr>
            {props.head.map((h) => (
              <th key={h} scope="col">
                {h}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {props.rows.map((row, i) => (
            <tr key={i}>
              {row.map((cell, j) =>
                j === 0 ? (
                  <th key={j} scope="row">
                    {cell}
                  </th>
                ) : (
                  <td key={j}>{cell}</td>
                ),
              )}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function TableToggle(props: { caption: string; head: string[]; rows: ReactNode[][] }) {
  return (
    <details className="table-toggle">
      <summary>Show the numbers as a table</summary>
      <DataTable {...props} />
    </details>
  );
}

export function Link(props: { href: string; children: ReactNode }) {
  return <a href={props.href}>{props.children}</a>;
}
