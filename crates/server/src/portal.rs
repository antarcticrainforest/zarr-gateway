//! The built-in portal page: a single static file, compiled into the binary.
//! It turns a path into Zarr URLs; the gateway never lists directories.

use crate::Root;

const PAGE: &str = include_str!("portal.html");

/// The portal page, showing which directories are served (public prefixes
/// marked) and, as JSON for its script, the link settings.
pub fn page(roots: &[Root], public: &[Root], links: &serde_json::Value) -> String {
    let item = |r: &Root, note: &str| {
        format!(
            "<li><code>{}</code>{note}</li>",
            escape(&r.given.to_string_lossy())
        )
    };
    let tag = " <span class=\"tag\">public</span>";
    let is_public = |r: &Root| public.iter().any(|p| p.canonical == r.canonical);
    let items: String = roots
        .iter()
        .map(|r| item(r, if is_public(r) { tag } else { "" }))
        .chain(
            public
                .iter()
                .filter(|p| !roots.iter().any(|r| r.canonical == p.canonical))
                .map(|p| item(p, tag)),
        )
        .collect();
    // JSON of numbers and booleans only, so it cannot close the script tag.
    PAGE.replace("__ZG_ROOTS__", &items)
        .replace("__ZG_LINKS__", &links.to_string())
}

fn escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roots_are_listed_and_escaped() {
        let dir = tempfile::tempdir().unwrap();
        let odd = dir.path().join("<a & b>");
        std::fs::create_dir(&odd).unwrap();
        let links = serde_json::json!({"enabled": true, "default": 7.0, "max": -1.0});
        let html = page(
            &[Root::new(dir.path()).unwrap(), Root::new(&odd).unwrap()],
            &[Root::new(&odd).unwrap()],
            &links,
        );
        // A served directory that is public itself is listed once, marked.
        assert_eq!(html.matches("<li><code>").count(), 2);
        assert!(html.contains("&lt;a &amp; b&gt;</code> <span class=\"tag\">public</span></li>"));
        assert!(html.contains(r#"{"enabled":true,"default":7.0,"max":-1.0}"#));
        assert!(!html.contains("__ZG_"));
    }
}
