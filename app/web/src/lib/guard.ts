// The Live path guard: a method's marker is placed on the probed path only where its probe
// total agrees with the path's own clock at its stop; otherwise it is not drawn (no number is
// adjusted) and one line says the two runs disagree.

// The path is a staged search and carries resume overhead; a plain search stopping between checkpoints can finish a little under it; 5% = the probe-to-timed noise measured in UI-3c.
export const GUARD_BELOW = 0.95;
// At most 1.25 times the path's clock at the checkpoint at or above the stop (UI-3b).
export const GUARD_ABOVE = 1.25;

/** The path's own clock at list size `stop`: [time at the last checkpoint at or below it,
 * time at the first checkpoint at or above it] (equal when `stop` is a checkpoint). */
export function pathClock(path: {list: number[] | null; stage_us: number[]}, stop: number): [number, number] | null {
  const list = path.list;
  if (!list?.length) return null;
  let lo = -1, hi = -1;
  list.forEach((l, i) => { if (l <= stop) lo = i; if (l >= stop && hi < 0) hi = i; });
  return lo < 0 || hi < 0 ? null : [path.stage_us[lo], path.stage_us[hi]];
}

/** Whether a probe total agrees with the path's clock [below, above] at its stop. */
export function agrees(total: number, clock: [number, number] | null): boolean {
  return !!clock && total >= GUARD_BELOW * clock[0] && total <= GUARD_ABOVE * clock[1];
}
