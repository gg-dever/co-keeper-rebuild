/**
 * Hand-made SVG charts. Positions are percentages of the plot width, so text and strokes keep their
 * size on a phone and nothing needs measuring.
 */
import { Fragment, useId, useState, type ReactNode } from "react";
import { pct, type Interval } from "../data";

type Tone = "accent" | "muted" | "green" | "yellow" | "red";

interface AxisProps {
  min?: number;
  max?: number;
  ticks?: number[];
}
const QUARTERS = [0, 0.25, 0.5, 0.75, 1];
const position = (x: number, min: number, max: number) => `${(100 * (x - min)) / (max - min)}%`;

function Grid({ min = 0, max = 1, ticks = QUARTERS }: AxisProps) {
  return ticks.map((t) => (
    <line key={t} className="grid" x1={position(t, min, max)} x2={position(t, min, max)} y1="0" y2="100%" />
  ));
}

function Axis({ min = 0, max = 1, ticks = QUARTERS }: AxisProps) {
  return (
    <div className="chart-row axis" aria-hidden="true">
      <span className="chart-label" />
      <svg className="plot" height="18">
        {ticks.map((t) => (
          <text
            key={t}
            x={position(t, min, max)}
            y="13"
            textAnchor={t === min ? "start" : t === max ? "end" : "middle"}
          >
            {pct(t, 0)}
          </text>
        ))}
      </svg>
      <span className="chart-value" />
    </div>
  );
}

function Row(props: { label: ReactNode; value: ReactNode; strong?: boolean; children: ReactNode }) {
  return (
    <li className={`chart-row ${props.strong ? "strong" : ""}`}>
      <span className="chart-label">{props.label}</span>
      {props.children}
      <span className="chart-value">{props.value}</span>
    </li>
  );
}

export function Legend({ items }: { items: { tone: Tone; label: string; hollow?: boolean }[] }) {
  return (
    <ul className="legend">
      {items.map((i) => (
        <li key={i.label}>
          <svg width="12" height="12" aria-hidden="true">
            <circle cx="6" cy="6" r="4.5" className={`${i.hollow ? "ring" : "dot"} ${i.tone}`} />
          </svg>
          {i.label}
        </li>
      ))}
    </ul>
  );
}

function Figure(props: { title: string; children: ReactNode; note?: ReactNode }) {
  const id = useId();
  return (
    <figure className="chart" aria-labelledby={id}>
      <figcaption id={id}>{props.title}</figcaption>
      {props.children}
      {props.note && <p className="note">{props.note}</p>}
    </figure>
  );
}

export interface Bar {
  label: string;
  value: number;
  tone?: Tone;
  strong?: boolean;
  ci?: Interval;
}

export function BarChart(props: { title: string; bars: Bar[]; note?: ReactNode } & AxisProps) {
  const { min = 0, max = 1 } = props;
  return (
    <Figure title={props.title} note={props.note}>
      <ul className="rows">
        {props.bars.map((b) => (
          <Row key={b.label} label={b.label} value={pct(b.value)} strong={b.strong}>
            <svg className="plot" height="30" aria-hidden="true">
              <Grid {...props} />
              {/* the rounded rect starts off-canvas, which keeps the baseline end square */}
              <svg width={position(b.value, min, max)} height="30">
                <rect x="-6" y="8" width="100%" height="14" rx="4" className={`fill ${b.tone ?? "muted"}`} style={{ width: "calc(100% + 6px)" }} />
              </svg>
              {b.ci && (
                <line className="whisker" x1={position(b.ci[0], min, max)} x2={position(b.ci[1], min, max)} y1="15" y2="15" />
              )}
            </svg>
          </Row>
        ))}
      </ul>
      <Axis {...props} />
    </Figure>
  );
}

export interface Pair {
  label: string;
  from: number;
  to: number;
  strong?: boolean;
}

export function PairChart(
  props: { title: string; fromLabel: string; toLabel: string; pairs: Pair[]; note?: ReactNode } & AxisProps,
) {
  const { min = 0, max = 1 } = props;
  return (
    <Figure title={props.title} note={props.note}>
      <Legend
        items={[
          { tone: "muted", label: props.fromLabel, hollow: true },
          { tone: "accent", label: props.toLabel },
        ]}
      />
      <ul className="rows">
        {props.pairs.map((p) => (
          <Row
            key={p.label}
            label={p.label}
            strong={p.strong}
            value={
              <>
                <span className="quiet">
                  <span className="sr-only">{props.fromLabel}: </span>
                  {pct(p.from)}
                </span>
                <span aria-hidden="true"> → </span>
                <span className="sr-only">, {props.toLabel}: </span>
                {pct(p.to)}
              </>
            }
          >
            <svg className="plot" height="30" aria-hidden="true">
              <Grid {...props} />
              <line className="link" x1={position(p.from, min, max)} x2={position(p.to, min, max)} y1="15" y2="15" />
              <circle className="ring muted" cx={position(p.from, min, max)} cy="15" r="5" />
              <circle className="dot accent" cx={position(p.to, min, max)} cy="15" r="6" />
            </svg>
          </Row>
        ))}
      </ul>
      <Axis {...props} />
    </Figure>
  );
}

export interface IntervalRow {
  label: string;
  value: number;
  ci: Interval;
  strong?: boolean;
}

export function IntervalChart(props: { title: string; rows: IntervalRow[]; note?: ReactNode } & AxisProps) {
  const { min = 0, max = 1 } = props;
  return (
    <Figure title={props.title} note={props.note}>
      <ul className="rows">
        {props.rows.map((r) => (
          <Row
            key={r.label}
            label={r.label}
            strong={r.strong}
            value={
              <>
                {pct(r.value)}
                <small>
                  {pct(r.ci[0]).slice(0, -1)} to {pct(r.ci[1]).slice(0, -1)}
                </small>
              </>
            }
          >
            <svg className="plot" height="36" aria-hidden="true">
              <Grid {...props} />
              <line
                className={`span ${r.strong ? "accent" : "muted"}`}
                x1={position(r.ci[0], min, max)}
                x2={position(r.ci[1], min, max)}
                y1="18"
                y2="18"
              />
              <circle className={`dot ${r.strong ? "accent" : "muted"}`} cx={position(r.value, min, max)} cy="18" r="6" />
            </svg>
          </Row>
        ))}
      </ul>
      <Axis {...props} />
    </Figure>
  );
}

export interface CurvePoint {
  threshold: number;
  share: number;
  accuracy: number;
  rows: number;
}

/** Accuracy of the accepted rows as the threshold rises. The slider is also the keyboard control. */
export function ThresholdExplorer(props: { points: CurvePoint[]; start: number; total: number; title: string }) {
  const { points, total } = props;
  const [at, setAt] = useState(() => Math.max(0, points.findIndex((p) => p.threshold === props.start)));
  const slider = useId();
  const now = points[at]!;
  const MIN = 0.75;
  const W = 100;
  const H = 100;
  const x = (p: CurvePoint) => p.share * W;
  const y = (p: CurvePoint) => H - ((p.accuracy - MIN) / (1 - MIN)) * H;
  const path = points.map((p, i) => `${i ? "L" : "M"}${x(p).toFixed(2)},${y(p).toFixed(2)}`).join("");
  const nearest = (fraction: number) =>
    points.reduce((best, p, i) => (Math.abs(p.share - fraction) < Math.abs(points[best]!.share - fraction) ? i : best), 0);

  return (
    <Figure title={props.title}>
      <div className="curve">
        <span className="curve-y" aria-hidden="true">
          Accuracy of accepted rows
        </span>
        <div
          className="curve-plot"
          onPointerMove={(e) => {
            if (e.pointerType !== "mouse") return;
            const box = e.currentTarget.getBoundingClientRect();
            setAt(nearest((e.clientX - box.left) / box.width));
          }}
        >
          <svg viewBox={`0 0 ${W} ${H}`} preserveAspectRatio="none" aria-hidden="true">
            {[0.8, 0.85, 0.9, 0.95].map((t) => (
              <line key={t} className="grid" x1="0" x2={W} y1={H - ((t - MIN) / (1 - MIN)) * H} y2={H - ((t - MIN) / (1 - MIN)) * H} />
            ))}
            <line className="cross" x1={x(now)} x2={x(now)} y1="0" y2={H} />
            <path d={path} className="line" />
          </svg>
          {[0.8, 0.85, 0.9, 0.95].map((t) => (
            <span key={t} className="curve-tick" style={{ top: `${100 - ((t - MIN) / (1 - MIN)) * 100}%` }} aria-hidden="true">
              {pct(t, 0)}
            </span>
          ))}
          <span className="curve-dot" style={{ left: `${x(now)}%`, top: `${y(now)}%` }} aria-hidden="true" />
        </div>
        <div className="curve-x" aria-hidden="true">
          <span>{pct(0, 0)}</span>
          <span>Share of rows accepted</span>
          <span>{pct(1, 0)}</span>
        </div>
      </div>
      <label htmlFor={slider}>Accept a row when confidence is at least</label>
      <input
        id={slider}
        type="range"
        min={0}
        max={points.length - 1}
        value={at}
        onChange={(e) => setAt(Number(e.target.value))}
        aria-valuetext={`${now.threshold}: ${pct(now.share)} of rows accepted, ${pct(now.accuracy)} of them right`}
      />
      <dl className="readout">
        {[
          ["Threshold", now.threshold.toFixed(3).replace(/0$/, "")],
          ["Rows accepted", pct(now.share)],
          ["Of those, right", pct(now.accuracy)],
          ["Left for a person", `${total - now.rows} rows`],
        ].map(([k, v]) => (
          <div key={k}>
            <dt>{k}</dt>
            <dd>{v}</dd>
          </div>
        ))}
      </dl>
    </Figure>
  );
}

/** Shares of one whole. Every part is also named in text below the bar. */
export function TierBar(props: { parts: { tone: Tone; name: string; share: number; accuracy: number }[]; title: string }) {
  return (
    <Figure title={props.title}>
      <div className="tier-bar" aria-hidden="true">
        {props.parts.map((p) => (
          <span key={p.name} className={`bg-${p.tone}`} style={{ flexGrow: p.share }} />
        ))}
      </div>
      <dl className="tier-key">
        {props.parts.map((p) => (
          <Fragment key={p.name}>
            <div>
              <dt>
                <span className={`swatch bg-${p.tone}`} aria-hidden="true" />
                {p.name}
              </dt>
              <dd>
                {pct(p.share)} of rows, {pct(p.accuracy)} right
              </dd>
            </div>
          </Fragment>
        ))}
      </dl>
    </Figure>
  );
}
