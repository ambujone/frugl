// The pictures on the memories, drawn around 0,0 and about 52 wide and 44 high.
"use strict";
const PICTURES = (() => {
  const eyes = (x, y, r = 2.6) => `<circle cx="${-x}" cy="${y}" r="${r}" fill="#1b2140"/><circle cx="${x}" cy="${y}" r="${r}" fill="#1b2140"/>`;
  const line = (d, color, width) => `<path d="${d}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round"/>`;
  const shape = (d, color) => `<path d="${d}" fill="${color}"/>`;

  // Flags are 54 by 36.
  const flag = (inside) => `<g><rect x="-27" y="-18" width="54" height="36" fill="#fff"/>${inside}<rect x="-27" y="-18" width="54" height="36" fill="none" stroke="#1b2140" stroke-opacity="0.25" stroke-width="1.5"/></g>`;
  const part = (x, y, w, h, color) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${color}"/>`;
  const upright = (...c) => flag(c.map((x, i) => part(-27 + 18 * i, -18, 18, 36, x)).join(""));
  const across = (...c) => flag(c.map((x, i) => part(-27, -18 + 36 / c.length * i, 54, 36 / c.length, x)).join(""));
  const cross = (field, color) => flag(part(-27, -18, 54, 36, field) + part(-12, -18, 8, 36, color) + part(-27, -4, 54, 8, color));

  return {
    earth: `<circle r="24" fill="#2f9bf0"/>${shape("M-19,-14C-12,-23 -2,-23 2,-20C4,-15 -2,-13 -4,-9C-6,-5 -12,-5 -13,0C-17,1 -22,-3 -19,-14Z", "#46c46a")}${shape("M-9,4C-3,1 5,5 4,10C3,15 -2,17 -4,22C-10,20 -11,10 -9,4Z", "#46c46a")}${shape("M9,-15C15,-16 21,-9 23,-3C23,5 20,9 16,10C11,8 14,2 10,-1C5,-4 4,-12 9,-15Z", "#46c46a")}<path d="M-16,-13A21,21 0 0 1 -4,-20" fill="none" stroke="#fff" stroke-opacity="0.75" stroke-width="3" stroke-linecap="round"/>`,
    flat: `${shape("M-28,-3C-26,14 -10,21 -2,21C10,21 26,14 28,-3Z", "#a8703d")}${shape("M-18,10C-14,18 -8,20 -2,21C4,21 10,18 13,14C6,12 2,17 -4,13C-9,10 -13,14 -18,10Z", "#8a5729")}<ellipse cy="-3" rx="28" ry="11" fill="#2f9bf0"/>${shape("M-19,-6C-12,-12 -2,-11 0,-8C0,-5 -6,-5 -8,-3C-12,-1 -20,-2 -19,-6Z", "#46c46a")}${shape("M3,-1C8,-5 19,-5 20,-2C20,2 12,5 7,4C3,4 1,2 3,-1Z", "#46c46a")}${line("M-25,2V10M27,0V7", "#2f9bf0", 4)}`,
    cat: `${shape("M-21,-22L-5,-13L-19,-2ZM21,-22L5,-13L19,-2Z", "#f39a3e")}${shape("M-18,-16L-10,-12L-17,-7ZM18,-16L10,-12L17,-7Z", "#ffc9c0")}<ellipse cy="3" rx="22" ry="19" fill="#f39a3e"/>${line("M0,-15V-9M-6,-14V-10M6,-14V-10", "#c96f1c", 3)}<ellipse cy="10" rx="9" ry="7" fill="#ffe6c9"/>${eyes(9, 0, 3.2)}${shape("M-3,6H3L0,9.5Z", "#e0526a")}${line("M0,10C-1,13 -4,13 -5,12M0,10C1,13 4,13 5,12", "#1b2140", 1.6)}${line("M-14,8L-26,5M-14,11L-26,13M14,8L26,5M14,11L26,13", "#1b2140", 1.3)}`,
    dog: `<ellipse cy="0" rx="18" ry="20" fill="#b97a45"/>${shape("M-15,-15C-25,-18 -28,-4 -24,9C-20,14 -14,6 -14,-3ZM15,-15C25,-18 28,-4 24,9C20,14 14,6 14,-3Z", "#7b4a22")}<ellipse cy="10" rx="11" ry="10" fill="#f6e3cd"/>${shape("M-3,13C-3,23 5,23 5,13Z", "#f0697f")}${eyes(8, -4, 3)}<ellipse cy="5" rx="5" ry="3.6" fill="#1b2140"/>${line("M0,8V12M-6,12C-4,14 -1,14 0,12C1,14 4,14 6,12", "#1b2140", 1.7)}`,
    cow: `${shape("M-12,-15C-20,-16 -21,-21 -18,-24C-16,-20 -12,-20 -8,-19ZM12,-15C20,-16 21,-21 18,-24C16,-20 12,-20 8,-19Z", "#d9c48f")}<ellipse cx="-21" cy="-8" rx="7" ry="4.5" fill="#2a2d42"/><ellipse cx="21" cy="-8" rx="7" ry="4.5" fill="#2a2d42"/>${shape("M-15,-14C-10,-21 10,-21 15,-14C17,-4 14,6 12,14H-12C-14,6 -17,-4 -15,-14Z", "#ffffff")}${line("M-15,-14C-10,-21 10,-21 15,-14C17,-4 14,6 12,14H-12C-14,6 -17,-4 -15,-14Z", "#2a2d42", 1.2)}${shape("M2,-19C10,-20 15,-15 15,-13C16,-5 14,2 10,2C4,1 2,-10 2,-19Z", "#2a2d42")}<circle cx="-7" cy="-5" r="3" fill="#1b2140"/><circle cx="8" cy="-5" r="3" fill="#fff"/><circle cx="8" cy="-5" r="1.6" fill="#1b2140"/><ellipse cy="13" rx="15" ry="9.5" fill="#f7a8b4"/><ellipse cx="-6" cy="11" rx="2.2" ry="3" fill="#a34a5c"/><ellipse cx="6" cy="11" rx="2.2" ry="3" fill="#a34a5c"/>${line("M-5,18C-2,20 2,20 5,18", "#a34a5c", 1.6)}`,
    duck: `${shape("M-23,4C-20,8 -14,6 -8,4C-2,2 4,2 8,4C14,10 12,23 -4,23C-18,23 -24,14 -23,4Z", "#ffd23c")}<circle cx="5" cy="-9" r="13" fill="#ffd23c"/>${shape("M15,-13C21,-14 27,-11 27,-8C25,-4 18,-4 14,-5Z", "#f58220")}<circle cx="8" cy="-12" r="2.7" fill="#1b2140"/>${shape("M-15,10C-10,9 -3,9 1,11C0,18 -12,20 -15,10Z", "#f0b41c")}`,
    sky: `<rect x="-27" y="-21" width="54" height="42" rx="10" fill="#4cb4f7"/><circle cx="12" cy="-7" r="8" fill="#ffd23c"/>${shape("M-15,12C-23,12 -22,1 -14,2C-13,-8 1,-9 3,0C12,-2 14,12 5,12Z", "#ffffff")}`,
    grass: `${shape("M-25,20C-22,8 -23,0 -27,-7C-17,-2 -14,8 -14,12C-14,0 -14,-10 -19,-18C-7,-11 -4,4 -4,10C-2,-4 1,-15 8,-22C7,-10 6,2 7,10C9,2 13,-6 21,-11C17,-2 18,6 17,12C20,7 23,4 27,3C24,8 24,14 25,20Z", "#3dbb5b")}${shape("M-14,20C-13,12 -10,8 -11,2C-5,8 -3,14 -3,20ZM4,20C5,12 8,8 13,4C11,10 12,15 12,20Z", "#259447")}`,
    sum: `<text y="10" text-anchor="middle" font-size="29" font-weight="800" fill="#6a3fd0" letter-spacing="-1">2+2</text>`,
    bee: `<ellipse cx="-6" cy="-14" rx="8" ry="11" transform="rotate(-22 -6 -14)" fill="#bfe3ff" stroke="#6fb2e3" stroke-width="1.2"/><ellipse cx="7" cy="-14" rx="8" ry="11" transform="rotate(22 7 -14)" fill="#bfe3ff" stroke="#6fb2e3" stroke-width="1.2"/><ellipse cy="5" rx="23" ry="15" fill="#ffcb2e"/>${shape("M-9,-9C-4,-11 -2,-10 0,-10V20C-3,20 -6,19 -9,18.6ZM6,-9.5C10,-8.6 12,-7.6 14,-6.6V16.6C12,17.8 9,18.8 6,19.4Z", "#1b2140")}<circle cx="-16" cy="2" r="2.5" fill="#1b2140"/>${line("M-19,8C-17,10 -15,10 -13,9M-17,-6C-19,-12 -22,-13 -24,-13", "#1b2140", 1.7)}${shape("M22,2L29,5L22,9Z", "#1b2140")}`,
    moon: `<circle r="23" fill="#d5d7e2"/>${shape("M8,-21.5A23,23 0 1 1 -18,14.5A24,24 0 0 0 8,-21.5Z", "#b6bacb")}<circle cx="-8" cy="-8" r="5.5" fill="#a3a8bc"/><circle cx="7" cy="5" r="7" fill="#969cb3"/><circle cx="-9" cy="10" r="3.6" fill="#a3a8bc"/><circle cx="10" cy="-11" r="3" fill="#a3a8bc"/>`,
    idea: `${shape("M0,-23C13,-23 18,-13 16,-5C14,2 9,4 8,11H-8C-9,4 -14,2 -16,-5C-18,-13 -13,-23 0,-23Z", "#ffd23c")}${line("M-5,10V1L0,-4L5,1V10", "#d98a12", 2.4)}<rect x="-8" y="12" width="16" height="4.4" rx="2.2" fill="#7c84a6"/><rect x="-6" y="18" width="12" height="4.4" rx="2.2" fill="#7c84a6"/>`,
    france: upright("#2743a5", "#fff", "#e8323e"),
    italy: upright("#159a4c", "#fff", "#e03a3e"),
    ireland: upright("#1d9b62", "#fff", "#ff8a3c"),
    belgium: upright("#22232b", "#fbd12f", "#e8323e"),
    germany: across("#22232b", "#dd2a2a", "#fbc92f"),
    austria: across("#e23744", "#fff", "#e23744"),
    hungary: across("#d63a47", "#fff", "#3f8158"),
    russia: across("#fff", "#2a50b8", "#dc3030"),
    poland: across("#fff", "#dc2b4a"),
    japan: flag(`<circle r="11" fill="#d21f3c"/>`),
    sweden: cross("#1b67b2", "#fccc2f"),
    finland: cross("#fff", "#1f4a94"),
  };
})();
