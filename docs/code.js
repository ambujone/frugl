// The last step of memory.html and teach.html: the program behind the game, the lines that did it and how to run it at home.
// seeCode("memory", { zeros })   zeros: how many numbers the reader set to zero, or nothing at the end of the whole story
// seeCode("teach", { dog })      dog: its name, for the lines to run
"use strict";
const seeCode = (() => {
  const SITE = "https://ambujone.github.io/frugl/", REPO = "https://github.com/ambujone/frugl", INSTALL = "brew install ambujone/tap/frugl\n";
  // marks: how a line starts and what it did. run: what people paste. It trains the same program.
  const GAMES = {
    memory: {
      file: "teach/names.frugl",
      title: (n, { zeros }) => `You ${zeros ? "erased" : "played with"} an AI that is only ${n} lines long.`,
      small: "The gold lines did it.",
      marks: ({ zeros }) => [
        ["model Names {", `This is its whole brain: 108,864 numbers.${zeros ? ` You set ${zeros.toLocaleString("en-US")} of them to zero.` : ""}`],
        ["let share = softmax(", "Here each letter looks back at the letters before it. That is how it reads the question."],
        ["return norm(x, m.n3) @ m.head.T;", "Here every possible next letter gets a score and the best one wins." + (zeros ? " You set so many numbers to zero that a wrong letter won." : "")],
        ["p = p - ", "This line taught it. It moves every number a little toward a better guess."],
      ],
      note: "On this page it learns ten short lines in 120 steps.",
      run: () => `curl -fO ${SITE}teach/names.frugl\ncurl -fo names.txt ${SITE}memory/facts.txt\nfrugl train names.frugl --save brain.bin\necho "What shape is Earth?" | frugl chat names.frugl --load brain.bin`,
      then: () => "It learns the same ten lines on your computer and then it answers \u201cround\u201d.",
    },
    teach: {
      file: "teach/look.frugl",
      title: (n) => `You taught an AI that is only ${n} lines long.`,
      small: "The gold lines learned your words.",
      marks: () => [
        ["param meaning:", "Here every word gets 32 numbers. The words that you typed got theirs too."],
        ["let share = softmax(", "Here each word looks back at the words before it. That is how it hears what you ask."],
        ["p = p - ", "This line moves every number a little toward a better guess. It runs 1,600 times to learn your words."],
        ["loss ", "This line measures how wrong each guess was. The line above learns from that."],
      ],
      note: "",
      run: (dog) => `curl -fO ${SITE}teach/look.frugl\ncurl -f ${SITE}teach/dog.txt | sed "s/DOG/${dog}/" > talk.txt\nfrugl train look.frugl --save my.bin\necho "My dog?" | frugl chat look.frugl --load my.bin`,
      then: (dog) => `It learns a dog called ${dog} on your computer and then it answers \u201c${dog}\u201d. There it reads letter by letter.`,
    },
  };
  const make = (tag, more = {}, ...inside) => { const x = Object.assign(document.createElement(tag), more); x.append(...inside); return x; };
  const link = (href, text, className = "") => make("a", { href, className, target: "_blank", rel: "noopener" }, text);

  // Each line of the program, the marked ones with their sentence.
  function show(text, marks) {
    return text.trimEnd().split("\n").flatMap((x) => {
      const said = marks.find(([start]) => x.trim().startsWith(start))?.[1], kind = said ? "did" : !x.trim() ? "gap" : x.trim().startsWith("//") ? "aside" : "";
      const line = make("code", { className: kind }, x.trim().replace(/ {2,}/g, " "));
      line.style.setProperty("--in", (x.length - x.trimStart().length) / 2);
      return said ? [line, make("p", { className: "why" }, said)] : [line];
    });
  }
  return async function seeCode(name, facts = {}) {
    const game = GAMES[name], text = await fetch(game.file).then((r) => r.ok ? r.text() : "", () => "");
    if (document.querySelector("#code")) return;
    // Only plain letters go into a line for a terminal. The program reads 32 letters at a time, so a long name does not fit.
    const dog = typeof facts.dog === "string" && /^[A-Za-z]{1,12}$/.test(facts.dog) ? facts.dog : "Biscuit";
    // Empty lines and notes do not count.
    const count = text.split("\n").filter((x) => x.trim() && !x.trim().startsWith("//")).length;
    const run = make("pre", { tabIndex: 0 }, INSTALL + game.run(dog)), copy = make("button", { type: "button", className: "go" }, "Copy the lines"), all = make("button", { type: "button", className: "go second" }, `Show all ${count} lines`), close = make("button", { type: "button", className: "close", ariaLabel: "Close" }, "\u00d7");
    const title = make("h2", { id: "code-title" }, text ? game.title(count, facts) : "The program did not load.");
    const box = make("dialog", { id: "code" }, close, title, make("p", {}, text ? game.small : "Please try again or read it on GitHub."), make("div", { className: "program short" }, ...show(text, game.marks(facts))), all, make("p", { className: "tiny" }, game.note),
      make("h3", {}, "Run it on your own computer"), make("p", {}, "Paste these lines into a terminal."), run, copy, make("p", {}, game.then(dog)),
      make("p", { className: "tiny" }, "This works on a Mac with Apple silicon and on Linux with Homebrew and a C compiler. ", link(REPO + "/blob/main/docs/guide.md#install", "Other ways to install"), "."),
      make("p", {}, link(REPO, "See frugl on GitHub", "repo"), " It is free."));
    // First only the marked lines, so that the way home is near. One press shows the rest.
    all.onclick = () => { box.querySelector(".program").classList.remove("short"); all.remove(); };
    all.hidden = !text;
    box.setAttribute("aria-labelledby", "code-title");
    copy.onclick = async () => {
      let done = await Promise.resolve(navigator.clipboard?.writeText(run.textContent)).then(() => !!navigator.clipboard, () => false);
      if (!done) { getSelection().selectAllChildren(run); done = document.execCommand("copy"); }
      copy.textContent = done ? "Copied" : "Please copy the lines by hand";
    };
    close.onclick = () => box.close();
    box.onclose = () => box.remove();
    document.body.append(box);
    box.showModal();
    box.scrollTop = 0;
  };
})();
