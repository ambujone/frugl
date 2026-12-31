//! `frugl skill`: the page for coding agents and the line that points to it.

/// The page for coding agents, for `frugl skill`.
const SKILL: &str = include_str!("../../../docs/skills/frugl/SKILL.md");

/// The page on programs of your own, for `frugl skill model`. Few agents need
/// it, so the others do not pay for reading it.
const MODEL: &str = include_str!("../../../docs/skills/frugl/model.md");

/// The line for the AGENTS.md or CLAUDE.md of a project.
pub const AGENTS_LINE: &str = "To make a small AI model that sorts texts, pulls out fields or \
                           answers questions use frugl. Run `frugl skill` first and follow it.";

/// `frugl skill [model]`: prints a page.
pub fn command(args: &[String]) -> Result<(), String> {
    match args.iter().map(String::as_str).collect::<Vec<_>>()[..] {
        [] => print!("{SKILL}"),
        ["model"] => print!("{MODEL}"),
        _ => {
            return Err(
                "run `frugl skill` for the page for coding agents, or `frugl skill model` for \
                 the one on programs of your own"
                    .into(),
            );
        }
    }
    Ok(())
}
