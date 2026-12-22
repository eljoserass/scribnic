/** Times and durations as the clinician reads them. */

import { language } from "./strings.js";

const CLOCK = new Intl.DateTimeFormat(language, { hour: "2-digit", minute: "2-digit" });
const DAY = new Intl.DateTimeFormat(language, { day: "numeric", month: "long" });

export function clockTime(iso) {
  return CLOCK.format(new Date(iso));
}

export function dayAndTime(iso) {
  return `${DAY.format(new Date(iso))}, ${clockTime(iso)}`;
}

export function isToday(iso) {
  return new Date(iso).toDateString() === new Date().toDateString();
}

/** Formats seconds as 03:07, or 1:03:07 from one hour. */
export function duration(seconds) {
  const whole = Math.floor(seconds);
  const pad = (value) => String(value).padStart(2, "0");
  const minutesAndSeconds = `${pad(Math.floor(whole / 60) % 60)}:${pad(whole % 60)}`;
  const hours = Math.floor(whole / 3600);
  return hours > 0 ? `${hours}:${minutesAndSeconds}` : minutesAndSeconds;
}

/** Formats a local time for a file name: 2026-12-22-1042. */
export function fileTime(iso) {
  const date = new Date(iso);
  const pad = (value) => String(value).padStart(2, "0");
  const day = [date.getFullYear(), pad(date.getMonth() + 1), pad(date.getDate())];
  return `${day.join("-")}-${pad(date.getHours())}${pad(date.getMinutes())}`;
}
