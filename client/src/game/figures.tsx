import type { ReactNode } from "react";

/**
 * One drawn mark per Troop type: the arms or the animal, never a scene. All are flat shapes on a
 * 48-unit square in the current color, with details cut back to the card's own color (`--c`).
 */
const cut = { fill: "none", stroke: "var(--c)", strokeWidth: 2 } as const;
const line = { fill: "none", stroke: "currentColor" } as const;

const horse =
  "M6 46C5 29 9 15 20 9L21.5 2 26.5 7.5C31 9.5 34 14 36.5 19.5L43 28.5C44.5 31 43 34.5 39.5 35 36.5 35.4 34.5 33.5 32.5 32.3 29.5 32.2 27 31.5 25.5 30 26 36 29 40 31 46Z";
const spear = "M0-7C2.6-3.5 2.6-.5 1 3H-1C-2.6-.5-2.6-3.5 0-7Z";

function Spear({ x, y, turn, length }: { x: number; y: number; turn: number; length: number }) {
  return (
    <g transform={`translate(${x} ${y}) rotate(${turn})`}>
      <path d={spear} />
      <path d={`M0 2V${length}`} {...line} strokeWidth="2.6" />
    </g>
  );
}

const star = Array.from({ length: 16 }, (_, i) => {
  const r = i % 2 ? 3.6 : 11.5;
  const a = (i * Math.PI) / 8;
  return `${(24 + r * Math.sin(a)).toFixed(2)} ${(24 - r * Math.cos(a)).toFixed(2)}`;
}).join(" ");

const shield = (
  <>
    <circle cx="24" cy="24" r="21" />
    <circle cx="24" cy="24" r="15.5" {...cut} />
    <polygon points={star} fill="var(--c)" />
  </>
);

const heavyHorse = (
  <>
    <path d={horse} />
    {/* A cut crest, a face plate and a barded neck */}
    <path d="M3.5 38C2 20 7 7 18.5 2.5L19.5 6C9.5 11 5.5 22 6 38Z" />
    <path d="M24.5 12.5 37 31.5M22.5 13 25.5 30M8 30C14 35 20 35 25.8 32.5M7 38C14 43 21 43 27.5 39.5" {...cut} />
  </>
);

export const FIGURES: Record<number, ReactNode> = {
  1: (
    <>
      <path d="M17 4C29 9 35 16 35 24S29 39 17 44" {...line} strokeWidth="4.5" />
      <path d="M17 4 9 24 17 44" {...line} strokeWidth="1.5" />
      <path d="M5 24H41" {...line} strokeWidth="2.5" />
      <path d="M47 24 38.5 19.5V28.5ZM3 19.5H8L12 24 8 28.5H3L7 24Z" />
    </>
  ),
  2: (
    <>
      <path d="M4 9C1 32 12 44 24 44S47 32 44 9C40 19 33 23.5 24 23.5S8 19 4 9Z" />
      <path d="M7.7 20C9 32 15.5 39 24 39S39 32 40.3 20" {...cut} />
      <circle cx="24" cy="31" r="3" fill="var(--c)" />
    </>
  ),
  3: (
    <>
      <Spear x={9} y={9} turn={-40} length={43} />
      <Spear x={39} y={9} turn={40} length={43} />
      {/* Throwing loops */}
      <path d="M12.5 24 19 18.5M35.5 24 29 18.5" {...line} strokeWidth="3" />
    </>
  ),
  4: (
    <>
      <path d="M5 17C6 5 14 1 24 1S42 5 43 17L37.5 18C36.5 10 31 7 24 7S11.5 10 10.5 18Z" />
      <path d="M24 9.5C33 9.5 37 15 37 24V35L31 46 26.5 43V30.5L25.5 28.5H22.5L21.5 30.5V43L17 46 11 35V24C11 15 15 9.5 24 9.5Z" />
      <path d="M13.5 24.5C16.5 22 20 22.5 21.5 26 19 28.5 15.5 28 13.5 24.5ZM34.5 24.5C31.5 22 28 22.5 26.5 26 29 28.5 32.5 28 34.5 24.5Z" fill="var(--c)" />
    </>
  ),
  5: (
    <>
      {[0, 1, 2, 3].map((i) => <Spear key={i} x={17 + i * 9} y={9 + (i % 2) * 5} turn={18} length={40} />)}
    </>
  ),
  6: shield,
  7: (
    <>
      <path d={horse} />
      <path d="M17 5C9 6 5 10 2 16 6 14.5 8 14.5 9 15 5 18 2.5 22 1.5 28 5 25 7 24.5 8.5 25L20 12Z" />
      <circle cx="28" cy="16" r="1.8" fill="var(--c)" />
    </>
  ),
  8: heavyHorse,
  9: (
    <>
      <path d="M9 3H14C14 14 17 19 25 19H46V23H40V27H12C9 21 8 12 9 3Z" />
      <circle cx="25" cy="31" r="15.5" fill="var(--c)" />
      <circle cx="25" cy="31" r="12.5" {...line} strokeWidth="4" />
      <path d="M25 19V43M14.6 25 35.4 37M35.4 25 14.6 37" {...line} strokeWidth="2.2" />
      <circle cx="25" cy="31" r="3.5" />
    </>
  ),
  10: (
    <>
      <path d="M15.5 11C9 3 1 7 1 17S7 33 15 30ZM32.5 11C39 3 47 7 47 17S41 33 33 30Z" />
      <path d="M24 5C31 5 33.5 9 33 16L31.5 26C30 31 29 34 29 38 29 41 31 41.5 33 40V45C28 48.5 23 46 22.5 40 22 34 18 31 16.5 26L15 16C14.5 9 17 5 24 5Z" />
      <path d="M15.5 29C13.5 35 11 38 7 39.5 13 41.5 18 38.5 19.5 33ZM32.5 29C34.5 35 37 38 41 39.5 35.5 41 32 39 30.5 35Z" />
      <path d="M19 18.5H21.5M26.5 18.5H29" {...cut} />
    </>
  ),
};

export const TACTICS_FIGURES: Record<string, ReactNode> = {
  // A laurel wreath
  alexander: (
    <>
      <path d="M22 44C9 41 5 28 10 12M26 44C39 41 43 28 38 12" {...line} strokeWidth="2" />
      {[[10, 13, 10], [7.5, 22, -8], [9, 31, -30], [15, 39, -52]].map(([x, y, r]) => (
        <g key={y}>
          <path d="M0 3C-4.5-1-4.5-6-1-10 3-6 3.5-1 0 3Z" transform={`translate(${x} ${y}) rotate(${r - 25})`} />
          <path d="M0 3C-3.5-1-3-6 1-10 4.5-6 4.5-1 0 3Z" transform={`translate(${x + 1} ${y}) rotate(${r + 40})`} />
          <path d="M0 3C4.5-1 4.5-6 1-10-3-6-3.5-1 0 3Z" transform={`translate(${48 - x} ${y}) rotate(${25 - r})`} />
          <path d="M0 3C3.5-1 3-6-1-10-4.5-6-4.5-1 0 3Z" transform={`translate(${47 - x} ${y}) rotate(${-40 - r})`} />
        </g>
      ))}
    </>
  ),
  // A stepped royal crown
  darius: (
    <>
      <path d="M7 41V17H10V11H13V17H17.5V11H22V6H26V11H30.5V17H35V11H38V17H41V41Z" />
      <path d="M7 35.5H41M7 23.5H41" {...cut} />
      <path d="M12 29.5H15M20 29.5H23M25 29.5H28M33 29.5H36" {...cut} strokeWidth="3" />
    </>
  ),
  companion_cavalry: heavyHorse,
  shield_bearers: shield,
};
