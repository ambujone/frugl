// Plays docs/untangle in headless Chromium and fails on what a visitor must never see.
//
//   python3 scripts/untangle.py model WEIGHTS     # makes the model of the page
//   node scripts/untangle.mjs                     # needs Playwright
//
// The marks, written down before the page had a look:
export const MARKS = {
  seconds: 5,          // the longest solve of 20 random puzzles, in a tab on one core
  moreGates: 2,        // on average over them, against `circuits.py solve` with its full search
  bytes: 4 * 2 ** 20,  // the page with its model
};
// The page at phone and laptop size has to tangle, solve and replay the gates. A wrong answer, text
// that runs out of the screen, an error in the console or a request to another server fails.
// Two of three people who know nothing of it say after one minute what the AI did and why fewer moves matter.
