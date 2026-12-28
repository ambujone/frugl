//! Templates give what transformers gives, as `jinja_reference.py` wrote it.

use frugl_train::jinja::Jinja;
use frugl_train::json::Json;

fn golden() -> Json {
    Json::parse(include_bytes!("jinja_golden.json")).unwrap()
}

fn items(j: &Json) -> &[Json] {
    let Json::Arr(items) = j else {
        panic!("not a list")
    };
    items
}

fn members(j: &Json) -> &[(String, Json)] {
    let Json::Obj(members) = j else {
        panic!("not an object")
    };
    members
}

/// Runs `src` with `given` and compares with a text and its ranges.
fn check(src: &str, given: &Json, text: &Json, marks: &Json) {
    let mut vars = vec![
        ("tools", Json::Null),
        ("documents", Json::Null),
        ("add_generation_prompt", Json::Bool(false)),
    ];
    for (name, v) in members(given) {
        vars.retain(|(n, _)| n != name);
        vars.push((name, v.clone()));
    }
    let got = Jinja::parse(src).and_then(|t| t.render(&vars));
    let Some(text) = text.as_str() else {
        let e = got.expect_err(src);
        assert!(e.starts_with("line "), "{src}: {e}");
        return;
    };
    let got = got.unwrap_or_else(|e| panic!("{src}: {e}"));
    assert_eq!(got.text, text, "{src}");
    let marks: Vec<_> = (items(marks).iter())
        .map(|m| {
            let at = |i: usize| items(m)[i].as_u64().unwrap() as usize;
            at(0)..at(1)
        })
        .collect();
    assert_eq!(got.marked, marks, "{src}");
}

fn fails(src: &str) -> String {
    let e = Jinja::parse(src).and_then(|t| t.render(&[]));
    e.expect_err(src)
}

#[test]
fn small_templates_match_the_reference() {
    let golden = golden();
    let vars = golden.get("vars").unwrap();
    for case in items(golden.get("cases").unwrap()) {
        let case = items(case);
        check(case[0].as_str().unwrap(), vars, &case[1], &case[2]);
    }
}

#[test]
fn chat_templates_match_the_reference() {
    let golden = golden();
    let chats = items(golden.get("chats").unwrap());
    for (file, results) in members(golden.get("templates").unwrap()) {
        let path = format!("{}/tests/chat_templates/{file}", env!("CARGO_MANIFEST_DIR"));
        let src = std::fs::read_to_string(path).unwrap();
        let src = src.replace("strftime_now(", "'Monday'.format(");
        for (chat, result) in chats.iter().zip(items(results)) {
            let result = items(result);
            check(&src, chat, &result[0], &result[1]);
        }
    }
}

#[test]
fn a_template_knows_its_marks() {
    let marks = |src| Jinja::parse(src).unwrap().marks();
    assert!(marks(
        "{% if a %}{% generation %}x{% endgeneration %}{% endif %}"
    ));
    assert!(!marks("{# {% generation %} #}generation"));
}

#[test]
fn errors_name_the_line() {
    assert_eq!(
        fails("a\n{{ raise_exception('Roles must alternate') }}"),
        "line 2: Roles must alternate"
    );
    for (src, line, name) in [
        ("\n\n{{ 1|shout }}", 3, "shout"),
        ("\n{% if 1 is loud %}{% endif %}", 2, "loud"),
        ("\n{% include 'a' %}", 2, "include"),
        ("{{\nnobody.name }}", 2, "nobody"),
        ("\n{{ 'a'.shout() }}", 2, "shout"),
    ] {
        let e = fails(src);
        assert!(e.starts_with(&format!("line {line}: ")), "{e}");
        assert!(e.contains(name), "{e}");
    }
}

#[test]
fn endless_and_deep_templates_are_errors() {
    let nested = |a: &str, b: &str| format!("{{{{ {}1{} }}}}", a.repeat(5000), b.repeat(5000));
    for src in [
        nested("(", ")"),
        nested("[", "]"),
        nested("-", ""),
        nested("not ", ""),
        nested("1 if 0 else ", ""),
        "{% if 1 %}".repeat(5000),
        "{% macro f() %}{{ [f()] }}{% endmacro %}{{ f() }}".into(),
        "{% macro f() %}{% call f() %}{{ caller() }}{% endcall %}{% endmacro %}{{ f() }}".into(),
        "{% for i in range(10 ** 9) %}{% endfor %}".into(),
        "{{ 'a' * 10 ** 15 }}".into(),
        "{{ '%1000000000d' % 1 }}".into(),
        "{{ 10 ** 100 }}".into(),
        "{{ 'a' * 2 ** 25 }}".into(),
        "{{ [1] | batch(10 ** 8, 0) | list }}".into(),
        "{{ ('a' * 10 ** 6).strip('b' * 10 ** 6 ~ 'a') }}".into(),
        "{% for i in range(-(2 ** 126) * 2) %}{% endfor %}".into(),
        "{% set n = namespace(a='ab') %}{% for i in range(99) %}{% set n.a = n.a ~ n.a %}{% endfor %}"
            .into(),
    ] {
        fails(&src);
    }
}
