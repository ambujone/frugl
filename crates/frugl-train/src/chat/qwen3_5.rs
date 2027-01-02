//! What the chat templates of Qwen 3.5, 3.6 and 3.8 write in another way
//! than Qwen3's: the tools, and tool calls as tags with a parameter each
//! instead of JSON.

use super::{ToolCall, strip};
use crate::json::Json;
use crate::schema::argument;

/// What the template writes in its system message before the tools, which
/// follow `<tools>` one a line, and after them, before the content of the
/// conversation's own system message.
pub(super) const TOOLS_HEAD: &str =
    "# Tools\n\nYou have access to the following functions:\n\n<tools>";
pub(super) const TOOLS_END: &str = "\n</tools>";
pub(super) const TOOLS_TAIL: &str = "\n\nIf you choose to call a function ONLY reply in the \
    following format with NO suffix:\n\n<tool_call>\n<function=example_function_name>\n\
    <parameter=example_parameter_1>\nvalue_1\n</parameter>\n<parameter=example_parameter_2>\n\
    This is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n\
    </function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n\
    - Function calls MUST follow the specified format: an inner <function=...></function> block \
    must be nested within <tool_call></tool_call> XML tags\n\
    - Required parameters MUST be specified\n\
    - You may provide optional reasoning for your function call in natural language BEFORE the \
    function call, but NOT after\n\
    - If there is no function call available, answer the question like normal with your current \
    knowledge and do not tell the user about function calls\n</IMPORTANT>";

/// Why a conversation is refused that the template raises an exception for.
pub(super) const NO_QUERY: &str = "the chat template needs a message from the user";

/// The text of the tool calls `calls` after the content `content` of a
/// reply, with `json` as Qwen 3.6 and 3.8 write it. Fails for arguments
/// that are not a JSON object.
pub(super) fn calls(content: &str, calls: &[ToolCall], json: bool) -> Result<String, String> {
    let mut text = String::new();
    for (i, c) in calls.iter().enumerate() {
        text += match i {
            0 if strip(content).is_empty() => "",
            0 => "\n\n",
            _ => "\n",
        };
        text += &call(c, json)?;
    }
    Ok(text)
}

/// The text of the tool call `c`, as [`calls`] writes each.
pub(super) fn call(c: &ToolCall, json: bool) -> Result<String, String> {
    let Ok(Json::Obj(arguments)) = Json::parse(c.arguments.as_bytes()) else {
        return Err(format!(
            "the arguments of the call of {} are not a JSON object, which the chat template needs",
            c.name
        ));
    };
    let mut text = format!("<tool_call>\n<function={}>\n", c.name);
    for (name, value) in &arguments {
        text += &format!(
            "<parameter={name}>\n{}\n</parameter>\n",
            written(value, json)
        );
    }
    Ok(text + "</function>\n</tool_call>")
}

/// `v` as the template writes the value of a parameter: text as it is and
/// lists and objects as JSON. The rest is JSON too with `json`, or else
/// what Python's `str` writes.
pub(crate) fn written(v: &Json, json: bool) -> String {
    match v {
        Json::Str(s) => s.clone(),
        v if json => v.tojson(),
        Json::Bool(true) => "True".into(),
        Json::Bool(false) => "False".into(),
        Json::Null => "None".into(),
        v => v.tojson(),
    }
}

/// The call in `text`, what a reply holds between `<tool_call>` and
/// `</tool_call>`. A value is text unless `tools` give its parameter
/// another type and it is a value of JSON or Python.
pub(super) fn read_call(text: &str, tools: &[String]) -> Result<ToolCall, String> {
    let body = text.trim().strip_prefix("<function=");
    let (name, body) = body
        .and_then(|b| b.split_once('>'))
        .ok_or("no <function=NAME>")?;
    let body = body.strip_suffix("</function>").ok_or("no </function>")?;
    let mut arguments: Vec<(String, Json)> = Vec::new();
    let mut rest = body.trim_start();
    while !rest.is_empty() {
        let (key, after) = (rest.strip_prefix("<parameter="))
            .and_then(|r| r.split_once('>'))
            .ok_or_else(|| format!("expected <parameter=NAME>, found {rest:?}"))?;
        let (value, after) = after
            .split_once("</parameter>")
            .ok_or_else(|| format!("the parameter {key} has no </parameter>"))?;
        let value = value.strip_prefix('\n').unwrap_or(value);
        let value = value.strip_suffix('\n').unwrap_or(value);
        // Of a parameter that comes twice the last one counts.
        arguments.retain(|(k, _)| k != key);
        let read = match parameters(tools, name) {
            Some(p) => argument(&p, key, value).unwrap_or_else(|| read_value(value)),
            None => Json::Str(value.into()),
        };
        arguments.push((key.to_string(), read));
        rest = after.trim_start();
    }
    Ok(ToolCall {
        name: name.to_string(),
        arguments: Json::Obj(arguments).tojson(),
    })
}

/// The schema that `tools` give the arguments of the function `name`.
fn parameters(tools: &[String], name: &str) -> Option<Json> {
    tools.iter().find_map(|t| {
        let tool = Json::parse(t.as_bytes()).ok()?;
        let f = tool.get("function").unwrap_or(&tool);
        (f.get("name")?.as_str()? == name).then(|| f.get("parameters").cloned())?
    })
}

/// A value that is not text, as JSON or Python writes it, or the text if it
/// is none.
fn read_value(value: &str) -> Json {
    let json = match value.trim() {
        "True" => Some(Json::Bool(true)),
        "False" => Some(Json::Bool(false)),
        "None" => Some(Json::Null),
        v => Json::parse_reply(v.as_bytes()).ok(),
    };
    json.unwrap_or_else(|| Json::Str(value.to_string()))
}

#[cfg(test)]
mod tests {
    use super::super::{Message, Role, Template};
    use super::*;

    const TOOL: &str = r#"{"type": "function", "function": {"name": "f", "parameters": {"properties":
        {"s": {"type": "string"}, "n": {"type": "integer"}, "b": {"type": "boolean"}, "l": {"type": "array"}}}}}"#;

    /// Only what the model could write as a call is one: a line that starts as
    /// one, and not the text right after a call.
    #[test]
    fn a_call_right_after_a_call_is_text() {
        let template = Template::Qwen3_5 { json: true };
        let call =
            "<tool_call>\n<function=f>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call>";
        for (more, calls) in [
            ("<function=g>\n</function>\n</tool_call>", 1),
            ("<function= is how I call", 1),
            ("\n<function=f>\n</function>\n</tool_call>", 2),
        ] {
            let read = template.read_reply(&format!("{call}{more}"), &[TOOL.into()]);
            assert_eq!(read.unwrap().tool_calls.len(), calls, "{more}");
        }
        for (text, want) in [
            (&call[..60], true),
            (call, false),
            ("Hi.\n<function=f>", true),
        ] {
            assert_eq!(template.in_call(text, &[]), want, "{text}");
        }
    }

    /// What stays of a reply that was cut in a call starts with what a stream
    /// has shown, which keeps back only what a call starts with.
    #[test]
    fn leaves_a_cut_call_out() {
        let template = Template::Qwen3_5 { json: true };
        for (text, want) in [
            ("Hm.\n<tool_ca", Some("Hm.\n")),
            ("Hm.\n<tool_call>\n<function=f>\n<para", Some("Hm.\n")),
            ("Hm.\n\n<tool_call>\n<function=f>\n<para", Some("Hm.")),
            ("Hm.\n<function=f>\n<para", Some("Hm.")),
            ("Hm.\n\n<function=f>", Some("Hm.")),
            ("<function=f>\n", Some("")),
            ("if a <", None),
        ] {
            assert_eq!(template.before_cut(text, &[TOOL.into()]), want, "{text}");
        }
    }

    /// A value has the type that the tool gives its parameter, and is text
    /// without one or when it does not read as that type. What the
    /// template writes for the calls reads back as them.
    #[test]
    fn reads_the_values_of_a_call() {
        let arguments =
            r#"{"s": "5", "n": 5, "b": true, "l": [1, {"a": null}], "t": "two\n\nlines\n"}"#;
        let one = |name: &str, arguments: &str| ToolCall {
            name: name.into(),
            arguments: arguments.into(),
        };
        let both = [one("f", arguments), one("g", "{}")];
        let mut want = Message::new(Role::Assistant, "Sure.");
        want.tool_calls = both.to_vec();
        for (template, gap, yes) in [
            (Template::Qwen3_5 { json: false }, "\n\n", "True"),
            (Template::Qwen3_5 { json: true }, "\n\n", "true"),
            (Template::Qwen3_8, "\n\n", "true"),
            (Template::Qwen4 { identity: None }, "", "true"),
        ] {
            let reply = template.message(&want).swap_remove(1).0;
            let written = reply.strip_prefix("Sure.").unwrap();
            let written = written.strip_suffix("<|im_end|>").unwrap();
            assert!(written.starts_with(&format!(
                "{gap}<tool_call>\n<function=f>\n<parameter=s>\n5\n</parameter>\n"
            )));
            assert!(written.contains(&format!("<parameter=b>\n{yes}\n</parameter>\n")));
            let read = template.read_reply(&format!("Sure.{written}"), &[TOOL.into()]);
            assert_eq!(read, Ok(want.clone()));
        }
        let call = |s: &str| read_call(s, &[TOOL.into()]).map(|c| c.arguments);
        assert_eq!(
            call("<function=f><parameter=n>many</parameter></function>"),
            Ok(r#"{"n": "many"}"#.into())
        );
        assert_eq!(
            call("<function=g>\n<parameter=n>\n5\n</parameter>\n</function>"),
            Ok(r#"{"n": "5"}"#.into())
        );
        // A value of an `enum` has the type that it has there.
        let level =
            r#"{"name": "h", "parameters": {"properties": {"level": {"enum": [1, "2", null]}}}}"#;
        for (value, want) in [("1", "1"), ("2", "\"2\""), ("None", "null"), ("3", "3")] {
            let text = format!("<function=h><parameter=level>\n{value}\n</parameter></function>");
            let got = read_call(&text, &[level.into()]).map(|c| c.arguments);
            assert_eq!(got, Ok(format!("{{\"level\": {want}}}")));
        }
        for (text, err) in [
            ("{\"name\": \"f\"}", "no <function=NAME>"),
            ("<function=f>\n", "no </function>"),
            (
                "<function=f>x</function>",
                "expected <parameter=NAME>, found \"x\"",
            ),
            (
                "<function=f><parameter=n>5</function>",
                "the parameter n has no </parameter>",
            ),
        ] {
            assert_eq!(call(text), Err(err.to_string()), "{text}");
        }
        // The last of two values of one parameter counts.
        let twice = "<function=f><parameter=n>5</parameter><parameter=n>6</parameter></function>";
        assert_eq!(call(twice), Ok(r#"{"n": 6}"#.into()));
        assert!(
            calls("", &[one("f", "[1]")], false)
                .unwrap_err()
                .contains("not a JSON object")
        );
    }
}
