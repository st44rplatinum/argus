import React from 'react';

import { TrackResult, TrackRow } from '../api';

// one colour per lesion, readable on the dark panel
const COLOURS = ['#60a5fa', '#f59e0b', '#34d399', '#f472b6', '#a78bfa', '#f87171'];

const prettyDate = (d: string) => (d?.length === 8 ? `${d.slice(0, 4)}-${d.slice(4, 6)}-${d.slice(6)}` : d);
const time = (d: string) => Date.UTC(+d.slice(0, 4), +d.slice(4, 6) - 1, +d.slice(6, 8));
const signed = (p: number) => `${p > 0 ? '+' : ''}${p.toFixed(0)}%`;
const colour = (id: number) => COLOURS[(id - 1) % COLOURS.length];

/** Long axis over time, one line per lesion, spaced by real dates. */
function Chart({ result }: { result: TrackResult }) {
  const W = 260;
  const H = 120;
  const pad = { left: 30, right: 8, top: 8, bottom: 18 };

  const times = result.dates.map(time);
  const [t0, t1] = [Math.min(...times), Math.max(...times)];
  const x = (d: string) =>
    t1 === t0 ? W / 2 : pad.left + ((time(d) - t0) / (t1 - t0)) * (W - pad.left - pad.right);

  const sizes = result.lesions.flatMap(l => l.measurements.filter(m => m.seen).map(m => m.long_axis_mm));
  const top = Math.max(10, ...sizes) * 1.1;
  const y = (mm: number) => pad.top + (1 - mm / top) * (H - pad.top - pad.bottom);

  return (
    <svg
      viewBox={`0 0 ${W} ${H}`}
      className="mt-2 w-full"
      role="img"
      aria-label="Long axis of each lesion over time"
    >
      {/* axes, in the panel's muted colour */}
      <g
        stroke="currentColor"
        className="text-muted-foreground"
        strokeWidth="0.5"
        fill="currentColor"
        fontSize="8"
      >
        <line
          x1={pad.left}
          y1={H - pad.bottom}
          x2={W - pad.right}
          y2={H - pad.bottom}
        />
        <line
          x1={pad.left}
          y1={pad.top}
          x2={pad.left}
          y2={H - pad.bottom}
        />
        {[0, top / 2, top].map(mm => (
          <text
            key={mm}
            x={pad.left - 3}
            y={y(mm) + 3}
            textAnchor="end"
            stroke="none"
          >
            {mm.toFixed(0)}
          </text>
        ))}
        {result.dates.map((d, i) => (
          <text
            key={d}
            x={x(d)}
            y={H - 5}
            textAnchor={i === 0 ? 'start' : i === result.dates.length - 1 ? 'end' : 'middle'}
            stroke="none"
          >
            {d.slice(2, 4)}/{d.slice(4, 6)}
          </text>
        ))}
      </g>

      {result.lesions.map(lesion => {
        const seen = lesion.measurements.filter(m => m.seen);
        return (
          <g
            key={lesion.id}
            stroke={colour(lesion.id)}
            fill={colour(lesion.id)}
          >
            <polyline
              fill="none"
              strokeWidth="1.5"
              points={seen.map(m => `${x(m.date)},${y(m.long_axis_mm)}`).join(' ')}
            />
            {seen.map(m => (
              <circle
                key={m.date}
                cx={x(m.date)}
                cy={y(m.long_axis_mm)}
                r="2"
              />
            ))}
          </g>
        );
      })}
    </svg>
  );
}

/** Each date for one lesion: size, and change since it was first seen. */
function LesionTable({ id, rows }: { id: number; rows: TrackRow[] }) {
  const first = rows.find(r => r.seen);

  return (
    <div className="mt-3">
      <p className="font-medium">
        <span
          className="mr-1.5 inline-block h-2 w-2 rounded-full"
          style={{ background: colour(id) }}
        />
        Lesion {id}
        <span className="text-muted-foreground float-right font-normal">change in long axis</span>
      </p>
      <table className="mt-1 w-full">
        <tbody className="font-mono">
          {rows.map(row =>
            row.seen ? (
              <tr key={row.date}>
                <td className="font-sans">{prettyDate(row.date)}</td>
                <td className="text-right">
                  {row.long_axis_mm.toFixed(1)} × {row.short_axis_mm.toFixed(1)} mm
                </td>
                <td className="pl-2 text-right">{(row.volume_mm3 / 1000).toFixed(2)} ml</td>
                <td className="w-12 text-right">
                  {row === first ? '' : signed(((row.long_axis_mm - first.long_axis_mm) / first.long_axis_mm) * 100)}
                </td>
              </tr>
            ) : (
              <tr
                key={row.date}
                className="text-muted-foreground"
                title={row.reason}
              >
                <td className="font-sans">{prettyDate(row.date)}</td>
                <td
                  className="text-right font-sans"
                  colSpan={3}
                >
                  not seen
                </td>
              </tr>
            )
          )}
        </tbody>
      </table>
    </div>
  );
}

/**
 * Sum of long axes per date, the number RECIST response is judged on.
 *
 * Only lesions present at the first measurable scan count: adding a lesion
 * that turned up later would compare sums of different things. Those are
 * listed on their own instead.
 */
function Sums({ result }: { result: TrackResult }) {
  const at = (lesion: TrackResult['lesions'][0], date: string) => lesion.measurements.find(m => m.date === date);
  const baseline = result.dates.find(d => result.lesions.some(l => at(l, d)?.seen));
  const targets = result.lesions.filter(l => at(l, baseline)?.seen);
  const later = result.lesions.filter(l => !targets.includes(l));

  const sums = result.dates.map(date => {
    const seen = targets.map(l => at(l, date)).filter(m => m?.seen);
    // a missing lesion would make the sum look like a response
    const complete = seen.length === targets.length;
    return { date, count: seen.length, sum: complete ? seen.reduce((t, m) => t + m.long_axis_mm, 0) : null };
  });
  const first = sums.find(s => s.date === baseline)?.sum;

  return (
    <div className="border-border mt-4 border-t pt-2">
      <p className="font-medium">Sum of long axes</p>
      <table className="mt-1 w-full">
        <tbody className="font-mono">
          {sums.map(s => (
            <tr
              key={s.date}
              className={s.sum === null ? 'text-muted-foreground' : ''}
            >
              <td className="font-sans">{prettyDate(s.date)}</td>
              <td className="text-right">
                {s.sum === null ? `– (${s.count} of ${targets.length} seen)` : `${s.sum.toFixed(1)} mm`}
              </td>
              <td className="w-12 text-right">
                {s.sum !== null && first && s.date !== baseline ? signed(((s.sum - first) / first) * 100) : ''}
              </td>
            </tr>
          ))}
        </tbody>
      </table>

      {later.map(l => (
        <p
          key={l.id}
          className="text-muted-foreground mt-1"
        >
          Lesion {l.id} not in the sum: first seen {prettyDate(l.measurements.find(m => m.seen)?.date)}.
        </p>
      ))}
    </div>
  );
}

export default function Timeline({ result }: { result: TrackResult }) {
  return (
    <div>
      <Chart result={result} />
      {result.lesions.map(lesion => (
        <LesionTable
          key={lesion.id}
          id={lesion.id}
          rows={lesion.measurements}
        />
      ))}
      <Sums result={result} />
    </div>
  );
}
