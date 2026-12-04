//! Shell-style patterns for choosing files: braces, and a hint for
//! patterns written as regular expressions.

/// Most patterns one pattern's braces may expand to.
pub const MOST_EXPANSIONS: usize = 1000;

/// What a pattern can do, for messages.
pub const SYNTAX: &str = "patterns are shell-style, not regular expressions: \
    `*` and `?` within a name, `[abc]` or `[!abc]` for one character, \
    `{a,b}` for alternatives, and `!` in front of a pattern to exclude what it matches";

/// Expand braces as a shell does: `/d/{tas,pr}/*.nc` is `/d/tas/*.nc` and
/// `/d/pr/*.nc`. Groups may be nested and repeated; a group without a comma,
/// like `{x}`, stays as it is.
pub fn expand_braces(pattern: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    expand_into(pattern, &mut out)?;
    Ok(out)
}

fn expand_into(s: &str, out: &mut Vec<String>) -> Result<(), String> {
    let mut search = 0;
    while let Some(found) = s[search..].find('{') {
        let open = search + found;
        // The matching `}` and the commas between, at the group's own level.
        let mut depth = 0usize;
        let mut commas = Vec::new();
        let mut close = None;
        for (i, c) in s[open..].char_indices() {
            match c {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        close = Some(open + i);
                        break;
                    }
                }
                ',' if depth == 1 => commas.push(open + i),
                _ => {}
            }
        }
        let close =
            close.ok_or_else(|| format!("`{{` at position {} is never closed", open + 1))?;
        if commas.is_empty() {
            // `{x}`: no alternatives, taken as it is.
            search = open + 1;
            continue;
        }
        let (prefix, suffix) = (&s[..open], &s[close + 1..]);
        let mut start = open + 1;
        for end in commas.into_iter().chain(std::iter::once(close)) {
            expand_into(&format!("{prefix}{}{suffix}", &s[start..end]), out)?;
            if out.len() > MOST_EXPANSIONS {
                return Err(format!(
                    "its braces expand to more than {MOST_EXPANSIONS} patterns"
                ));
            }
            start = end + 1;
        }
        return Ok(());
    }
    out.push(s.to_string());
    Ok(())
}

/// Whether a pattern that matched nothing was probably meant as a regular
/// expression (`^tas`, `(tas|pr)`, `.nc$`). Only asked about patterns that
/// matched nothing, so paths that really contain these characters still work.
pub fn looks_like_regex(pattern: &str) -> bool {
    pattern.contains(['^', '(', ')', '|', '$', '\\', '+'])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expanded(pattern: &str) -> Vec<String> {
        expand_braces(pattern).unwrap()
    }

    #[test]
    fn braces() {
        assert_eq!(expanded("/d/*.nc"), ["/d/*.nc"]);
        assert_eq!(expanded("/d/{tas,pr}/*.nc"), ["/d/tas/*.nc", "/d/pr/*.nc"]);
        assert_eq!(
            expanded("/d/{a,b}/{1,2}.nc"),
            ["/d/a/1.nc", "/d/a/2.nc", "/d/b/1.nc", "/d/b/2.nc"]
        );
        assert_eq!(
            expanded("/d/{a,b{c,d}}.nc"),
            ["/d/a.nc", "/d/bc.nc", "/d/bd.nc"]
        );
        assert_eq!(expanded("/d/tas{,_new}.nc"), ["/d/tas.nc", "/d/tas_new.nc"]);
        assert_eq!(expanded("/d/{x}/{a,b}.nc"), ["/d/{x}/a.nc", "/d/{x}/b.nc"]);
        assert!(
            expand_braces("/d/{tas,pr/*.nc")
                .unwrap_err()
                .contains("never closed")
        );
        let many = "/d/{0,1,2,3,4,5,6,7,8,9}{0,1,2,3,4,5,6,7,8,9}{0,1,2,3,4,5,6,7,8,9}{0,1}";
        assert!(expand_braces(many).unwrap_err().contains("more than 1000"));
    }

    #[test]
    fn regex_like() {
        assert!(looks_like_regex("/d/day/^clh/v1/*.nc"));
        assert!(looks_like_regex("/d/^(tasmin|tasmax)/x"));
        assert!(!looks_like_regex("/d/day/[!c]*/v1/*.nc"));
        assert!(!looks_like_regex("/d/{tas,pr}/*.nc"));
    }
}
