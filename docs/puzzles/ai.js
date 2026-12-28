// The opponent. Each file that this line can name has the same two exports:
//   answer(task, onProgress) gives { tries: [grid, grid], seconds, live }
//     task is { id, train: [{ input, output }], input } and never holds the right answer
//     onProgress gets a number from 0 to 1
//     live is false if the answer was recorded earlier
//   opponent is { name, note }, the words for it on the page
// ./ai-practice.js   simple rules, until the AI is ready
// ./ai-recorded.js   the recorded answers of the AI in answers.json
// ./ai-live.js       the AI itself in the page, from `frugl build --target web`
export { answer, opponent } from "./ai-practice.js";
