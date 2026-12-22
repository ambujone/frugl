//! `frugl skill`: the page for coding agents and the line that points to it.

/// The page for coding agents, for `frugl skill`.
const SKILL: &str = include_str!("../../../docs/skills/frugl/SKILL.md");

/// The line for the AGENTS.md or CLAUDE.md of a project.
pub const AGENTS_LINE: &str = "To make a small AI model that sorts texts, pulls out fields or \
                           answers questions use frugl. Run `frugl skill` first and follow it.";

/// `frugl skill`: prints the page.
pub fn command(args: &[String]) -> Result<(), String> {
    match args {
        [] => {
            print!("{SKILL}");
            Ok(())
        }
        _ => Err("skill takes no options. It prints the page for coding agents".into()),
    }
}
