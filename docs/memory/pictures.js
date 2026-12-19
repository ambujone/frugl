// The pictures on the memories, drawn around 0,0 and about 56 wide and 46 high. The light comes from the top left.
"use strict";
const PICTURES = (() => {
  const ink = "#262d38", land = "#7fa566";
  const line = (d, color, width, more = "") => `<path d="${d}" fill="none" stroke="${color}" stroke-width="${width}" stroke-linecap="round" stroke-linejoin="round" ${more}/>`;
  const shape = (d, color, more = "") => `<path d="${d}" fill="${color}" ${more}/>`;
  const dot = (x, y, r, color = ink) => `<circle cx="${x}" cy="${y}" r="${r}" fill="${color}"/>`;
  const tones = { cat: ["#d9a066", "#a96e38"], dog: ["#a77c57", "#6d4a30"], cow: ["#fbf7f0", "#cfc5b8"], duck: ["#f7f4ee", "#cfc9be"], sky: ["#a9d3ee", "#5f9fcb"], grass: ["#86ac5c", "#4d7a38"], bee: ["#e3ac3c", "#a8721b"], rock: ["#b49372", "#6f5238"], sea: ["#8fc7ea", "#3f86bd"], bulb: ["#f6dc9a", "#c8962f"] };
  const ball = (id, a, b, c) => `<radialGradient id="o-${id}" cx="0.34" cy="0.28" r="0.82"><stop offset="0" stop-color="${a}"/><stop offset="0.5" stop-color="${b}"/><stop offset="1" stop-color="${c}"/></radialGradient>`;
  const defs = ball("globe", "#8fc7ea", "#3f86bd", "#1d4c78") + ball("moon", "#eceae5", "#a5a29b", "#6f6d69")
    + Object.entries(tones).map(([id, [a, b]]) => `<linearGradient id="o-${id}" x1="0.2" y1="0" x2="0.7" y2="1"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join("")
    + `<radialGradient id="o-dusk" cx="0.34" cy="0.28" r="0.82"><stop offset="0.55" stop-color="#1d4c78" stop-opacity="0"/><stop offset="1" stop-color="#1d4c78" stop-opacity="0.75"/></radialGradient><clipPath id="o-round"><circle r="23"/></clipPath>`;

  // Flags are 48 by 32.
  const part = (x, y, w, h, color) => `<rect x="${x}" y="${y}" width="${w}" height="${h}" fill="${color}"/>`;
  const flag = (inside) => `${part(-24, -16, 48, 32, "#fff")}${inside}<rect x="-24" y="-16" width="48" height="32" fill="none" stroke="${ink}" stroke-opacity="0.35"/>`;
  const upright = (...c) => flag(c.map((x, i) => part(-24 + 16 * i, -16, 16, 32, x)).join(""));
  const across = (...c) => flag(c.map((x, i) => part(-24, -16 + 32 / c.length * i, 48, 32 / c.length, x)).join(""));
  const cross = (field, color) => flag(part(-24, -16, 48, 32, field) + part(-11, -16, 7, 32, color) + part(-24, -3.5, 48, 7, color));

  return {
    defs,
    earth: `<circle r="23" fill="url(#o-globe)"/><g clip-path="url(#o-round)">${shape("M-21,-13C-17,-21 -9,-25 -1,-23C-3,-20 1,-19 0,-16C-3,-15 -4,-12 -7,-10C-9,-9 -8,-6 -10,-5C-12,-4 -14,-6 -15,-4C-14,-2 -11,-2 -10,0C-13,0 -17,-3 -19,-7Z", land)}${shape("M-10,0C-6,-2 -1,0 1,3C4,4 4,8 1,11C0,15 -3,18 -5,22C-8,20 -8,14 -9,10C-12,7 -12,3 -10,0Z", land)}${shape("M8,-14C10,-17 13,-18 16,-18C20,-16 23,-11 24,-5C21,-4 19,-7 16,-7C13,-6 11,-8 8,-8C7,-10 7,-12 8,-14Z", land)}${shape("M9,-5C13,-7 18,-5 21,-1C22,3 18,6 17,11C15,14 12,13 12,9C12,5 8,4 7,1C7,-2 7,-4 9,-5Z", land)}</g><circle r="23" fill="url(#o-dusk)"/>${line("M-18,-11A21,21 0 0 1 -8,-19.4", "#fff", 2.2, 'stroke-opacity="0.65"')}`,
    flat: `${shape("M-27,0C-24,8 -15,11 -9,17C-5,14 -3,22 1,20C5,13 8,16 12,11C19,9 25,7 27,0Z", "url(#o-rock)")}${shape("M-15,6C-12,11 -9,11 -9,17C-5,14 -3,22 1,20C-2,14 -4,11 -5,7Z", "#6f5238", 'opacity="0.55"')}${shape("M-29,-6V-1C-29,5 -16,9 0,9C16,9 29,5 29,-1V-6Z", "#1d4c78")}<ellipse cy="-6" rx="29" ry="11.5" fill="#fff"/><ellipse cy="-6" rx="26.6" ry="9.8" fill="url(#o-sea)"/>${shape("M-20,-9C-16,-14 -6,-15 -2,-14C-1,-12 -6,-11 -8,-9C-10,-7 -13,-8 -14,-6C-17,-6 -20,-7 -20,-9Z", land)}${shape("M-10,-4C-6,-6 -1,-5 0,-3C0,-1 -4,0 -5,2C-9,1 -12,-2 -10,-4Z", land)}${shape("M5,-13C10,-14 17,-12 21,-9C20,-7 14,-8 11,-8C7,-8 4,-11 5,-13Z", land)}${shape("M8,-6C13,-7 19,-5 18,-3C17,-1 14,0 12,1C9,0 6,-4 8,-6Z", land)}`,
    cat: `${line("M-9,19C-20,21 -25,13 -20,7C-17,3 -20,-1 -22,-2", "url(#o-cat)", 4.2)}${shape("M2,-9C-9,-5 -14,7 -13,21H13C14,10 14,0 12,-7Z", "url(#o-cat)")}${shape("M-2,-23L3.5,-19.5H10L15,-23.5L15.6,-13C15.6,-7 11.5,-3.6 7,-3.6C2,-3.6 -2,-7 -2,-13Z", "url(#o-cat)")}${shape("M5,-3.6C10,-3 12,3 11,9C8,11 5,9 4,5Z", "#fff", 'opacity="0.55"')}${line("M3,21V12M8.5,21V13", "#a96e38", 1.4)}${dot(4, -13, 1.5)}${dot(10.6, -13, 1.5)}`,
    dog: `${line("M-17,-3C-22,-5 -24,-11 -22,-16", "url(#o-dog)", 4)}${shape("M-12,4L-9,21H-4.5L-5,5ZM5,4L4,21H8.6L11,5Z", "#6d4a30")}${shape("M-18,-5C-10,-8 2,-7 7,-9C8,-15 11,-21 17,-21C20,-21 22,-19 23,-17L29,-15C30.5,-12 28.5,-9.4 25,-9.2L21,-8.4C19,-4 18,0 15.6,4L16,21H11L9.6,8C3,9.4 -5,8.6 -10,7L-13,21H-18L-18.6,6C-20.6,2 -20,-2 -18,-5Z", "url(#o-dog)")}${shape("M15,-20.6C10,-19 8.6,-12 11,-7C15.4,-7.6 17.6,-13 17.6,-19Z", "#6d4a30")}${dot(21, -15.2, 1.4)}${dot(28.6, -13.8, 1.8)}`,
    cow: `${line("M-22,-9C-27,-7 -26,3 -26,7", "#cfc5b8", 1.8)}${shape("M-15,4V20H-10.6V5ZM8,4V20H12V5Z", "#cfc5b8")}${shape("M17,-17C16,-21 18,-23 20,-24C19.6,-21 21,-19 22,-18Z", "#dd9a35")}${shape("M-22,-11C-14,-13.6 4,-13.4 11,-13C14,-18 19,-19 22,-17C26,-15 30,-9.6 30.4,-6C30.4,-2.6 26,-1.6 22.6,-3C19.6,-1 18,3 16,6L15.4,20H11L9.6,8.4C2,9.6 -6,9.6 -11.4,8L-14,20H-18.6L-20,6C-24,1 -25,-7 -22,-11Z", "url(#o-cow)")}${shape("M-17,-12.4C-10,-13.6 -5,-13.3 -3,-13.2C-1,-8 -4,-2 -10,-2C-16,-2 -19,-8 -17,-12.4ZM3,-13.2C6,-13.2 8,-13.1 10.6,-13C12,-9 11,-3 7,-2.4C3,-3 1,-9 3,-13.2ZM-19,3C-16,0 -11,2 -12,6C-13,8 -18,7.6 -20,6ZM16,-17C12,-18.6 9,-17 8.4,-15C11,-13 15,-13.6 17,-14.6Z", "#3a3533")}${dot(22, -11.6, 1.4)}${shape("M25.6,-11.4C29,-9 31,-6 30.4,-4.4C29.6,-2 26,-1.8 24,-2.8C23.6,-6 24,-9 25.6,-11.4Z", "#c9a59a")}`,
    duck: `${shape("M-26,-1C-22,3 -14,0 -7,-1C-2,-2 2,-3 4,-6C3,-9 2,-11 2,-13C2,-18 6,-21 10.6,-21C15.6,-21 19,-17.6 19,-13C19,-9 16,-6 16,-2C20,8 11,15 -2,15C-16,15 -25,9 -26,-1Z", "url(#o-duck)")}${shape("M18.4,-15.4C21,-14.6 24,-13.6 27,-12.6C27.4,-10.4 23,-9.4 18,-10Z", "#dd9a35")}${shape("M-17,2C-11,-1 -2,0 4,3C2,9 -5,11 -11,9C-14,8 -16,5 -17,2Z", "#cfc9be")}${dot(13, -14.6, 1.6)}${line("M-25,16.4C-21,14 -17,14 -13,16.4S-5,18.8 -1,16.4S7,14 11,16.4S19,18.8 23,16.4", "#8fb6cf", 2.2)}`,
    sky: `<circle r="22" fill="url(#o-sky)"/>${shape("M-11,10C-18,10 -18,1 -11,1C-10,-7 1,-9 4,-2C11,-4 15,1 13.4,4C17,5 16,10 12,10Z", "#fff")}`,
    grass: `${shape("M-3,21C-4,8 -9,-4 -20,-12C-8,-9 0,3 2,21ZM4,21C4,8 9,-3 21,-9C13,0 10,9 9,21Z", "#4d7a38")}${shape("M-12,21C-13,12 -17,5 -25,1C-15,1 -8,9 -7,21ZM-1,21C-2,4 0,-11 6,-23C6,-9 6,5 5,21ZM9,21C10,14 16,7 25,5C18,10 15,15 14,21Z", "url(#o-grass)")}`,
    sum: `<text class="sum" y="10" text-anchor="middle" font-size="28" font-weight="600" letter-spacing="-0.5">2+2</text>`,
    bee: `<g transform="rotate(38)">${line("M-2.4,-16C-4,-20 -6,-22 -9,-22M2.4,-16C4,-20 6,-22 9,-22", ink, 1.5)}${shape("M-3,-7C-12,-17 -27,-13 -25,-5C-23,2 -10,1 -3,-3ZM3,-7C12,-17 27,-13 25,-5C23,2 10,1 3,-3ZM-3,-2C-12,0 -19,7 -14,11C-9,13 -4,6 -2,1ZM3,-2C12,0 19,7 14,11C9,13 4,6 2,1Z", "#c9dbe6", `opacity="0.92" stroke="${ink}" stroke-opacity="0.28" stroke-width="0.8"`)}<ellipse cy="10" rx="8.4" ry="13" fill="url(#o-bee)"/>${shape("M-7.4,3.4H7.4C8,5 8.3,6.4 8.4,8H-8.4C-8.3,6.4 -8,5 -7.4,3.4ZM-8.2,12H8.2C7.9,14 7.2,15.8 6.4,17.2H-6.4C-7.2,15.8 -7.9,14 -8.2,12Z", ink)}<circle cy="-6" r="6.6" fill="url(#o-bee)"/>${dot(0, -14, 4.6)}</g>`,
    moon: `<circle r="22" fill="url(#o-moon)"/><g fill="#6f6d69" fill-opacity="0.42"><ellipse cx="-7" cy="-8" rx="6" ry="5.4"/><ellipse cx="7" cy="3" rx="7" ry="6.4"/><ellipse cx="-9" cy="9" rx="3.8" ry="3.6"/><ellipse cx="9" cy="-12" rx="3.2" ry="2.8"/><circle cx="1" cy="15" r="2.4"/><circle cx="-16" cy="1" r="2"/></g>`,
    idea: `${shape("M0,-23C12,-23 17,-14 15,-6C13,1 8,4 7,11H-7C-8,4 -13,1 -15,-6C-17,-14 -12,-23 0,-23Z", "url(#o-bulb)")}${line("M-4.5,10V1L0,-4L4.5,1V10", "#8a6420", 1.8)}${line("M-9,-12A11,11 0 0 1 -3,-18", "#fff", 2, 'stroke-opacity="0.75"')}${line("M-6,14.5H6M-5,19H5", "#8593a1", 3.4)}`,
    france: upright("#2c468f", "#fff", "#c8383f"),
    italy: upright("#2b8a50", "#fff", "#c43c40"),
    ireland: upright("#2f8f60", "#fff", "#e08a44"),
    belgium: upright("#26282f", "#eec745", "#c8383f"),
    germany: across("#26282f", "#c33232", "#eebf3c"),
    austria: across("#c43f49", "#fff", "#c43f49"),
    hungary: across("#bd404b", "#fff", "#44775a"),
    russia: across("#fff", "#30509c", "#c23a38"),
    poland: across("#fff", "#c4374f"),
    japan: flag(dot(0, 0, 9.6, "#b9273d")),
    sweden: cross("#2a669f", "#eec745"),
    finland: cross("#fff", "#2a4c85"),
  };
})();
