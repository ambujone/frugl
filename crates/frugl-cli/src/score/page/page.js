const at = (id) => document.getElementById(id);
const typed = (id) => (at(id) && at(id).value !== "" && at(id).value >= 0 ? Number(at(id).value) : null);
const show = (n) => n.toLocaleString("en", { maximumFractionDigits: n < 100 ? 2 : 0 });
function count() {
  const hour = typed("hour"), person = typed("person"), out = [];
  const computer = hour === null ? 0 : hour * Number(at("cost").dataset.hours);
  if (hour !== null) out.push(`The computer costs ${show(computer)} for a million texts.`);
  if (person !== null) {
    const [people, wrong] = at("line").value.split(" ").map(Number);
    const today = person * 1e6, then = person * people + computer;
    out.push(`A person who does all of them costs ${show(today)}.`);
    out.push(`With the AI a person still does ${show(people)}. That costs ${show(then)}${hour === null ? " without the computer" : " with the computer"}.`);
    out.push(then > today ? `That is ${show(then - today)} more.` : `You save ${show(today - then)}.`);
    out.push(`Up to ${show(wrong)} wrong answers may go out that nobody saw.`);
  }
  at("cost")?.replaceChildren(...out.map((text) => Object.assign(document.createElement("p"), { textContent: text })));
}
// A page that is saved or printed keeps what was typed.
for (const id of ["hour", "person", "line"]) {
  at(id)?.addEventListener("input", (e) => {
    if (id === "line") for (const o of e.target.options) o.toggleAttribute("selected", o.selected);
    else e.target.setAttribute("value", e.target.value);
    count();
  });
}
addEventListener("beforeprint", () => document.querySelectorAll("details").forEach((d) => (d.open = true)));
count();
